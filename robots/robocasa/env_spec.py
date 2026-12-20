"""RoboCasa365 environment specification, CLI flags, and server lifecycle hooks."""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from robots.robocasa.grounding import GroundingSamClient
from robots.robocasa.prompt_bundle import system_prompt, user_prompt
from robots.robocasa.starvla_client import StarVLAClient, parse_starvla_endpoint
from rpent.dashboard.events import DashboardEventSink
from rpent.envs.env_spec import EnvSpec, RunConfig
from rpent.envs.prompt_bundle import PromptBundle
from rpent.envs.runtime import try_spawn_server, try_wait_server
from rpent.utils.config import get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.http_rpc import HttpRpcClient, _NO_PROXY_OPENER
from rpent.utils.rpc import RpcClient, parse_endpoint
from rpent.utils.socket_rpc import SocketRpcClient

ROBOCASA_DASHBOARD_SPEC = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <env> <split> <seed>",
        "fields": (
            {"name": "task_name"},
            {"name": "split", "suggestions": ("target", "pretrain", "all")},
            {"name": "seed", "kind": "integer", "minimum": 0},
        ),
        "display": "{task_name} / {split} / seed {seed}",
        "output_slug": "{task_name}_{split}_s{seed}",
    },
    "runtime_components": (
        {"name": "env", "label": "ENV", "scope": "task"},
        {"name": "vla", "label": "VLA"},
    ),
    "frame_channels": (
        {"name": "camera", "label": "agentview_left", "legacy_path_key": "image_cam_path"},
        {"name": "wrist", "label": "eye_in_hand", "legacy_path_key": "image_wrist_path"},
    ),
}


def get_env_spec() -> EnvSpec:
    return EnvSpec(
        name="robocasa",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_shared_runtime=init_shared_runtime,
        init_task_runtime=init_task_runtime,
        init_runtime=_init_runtime,
        dashboard=ROBOCASA_DASHBOARD_SPEC,
    )


def get_toolkit(
    *,
    primitives_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
):
    from robots.robocasa.toolkit import RoboCasaToolkit

    return RoboCasaToolkit(
        primitives_kwargs=primitives_kwargs,
        dashboard_events=dashboard_events,
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    required = not use_dashboard
    parser.add_argument("--task-name", default=None, required=required,
                        help="RoboCasa365 composite task name, e.g. DeliverStraw")
    parser.add_argument("--split", default="target", choices=["target", "pretrain", "all"],
                        help="RoboCasa365 split (default: target)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hi-res", type=int, default=0,
                        help="Optional high-resolution render override (0=default 256)")
    parser.add_argument("--env-endpoint", default=None,
                        help="[http://|socket://]host:port of an existing env_server")
    parser.add_argument("--vla-endpoint",
                        default=os.environ.get("RPENT_VLA_ENDPOINT") or os.environ.get("STARVLA_URL"),
                        help="http://host:port of a running starvla_robocasa_http_server")
    parser.add_argument("--vla-model-path", default=None,
                        help="Subtask VLA checkpoint (*.pt) when spawning a local StarVLA server")
    parser.add_argument("--vla-backend",
                        default=os.environ.get("RPENT_VLA_BACKEND", "starvla"),
                        choices=["starvla"],
                        help="Subtask VLA backend (default: starvla)")
    parser.add_argument("--grounding-url",
                        default=os.environ.get("RPENT_GROUNDING_URL"),
                        help="http://host:port of robots/robocasa/grounding_server.py")
    parser.add_argument("--memory-base-url",
                        default=os.environ.get("RPENT_MEMORY_BASE_URL"),
                        help="OpenAI-compatible /v1 base URL serving Qwen3.8-27B for recall_memory")
    parser.add_argument("--memory-model",
                        default=os.environ.get("RPENT_MEMORY_MODEL", "Qwen3.8-27B"),
                        help="Model name for Adaptive Visual Memory (default: Qwen3.8-27B)")
    parser.add_argument("--cuda-device", type=int, default=None,
                        help="GPU device for VLA inference when spawning locally")
    parser.add_argument("--env-cuda-device", type=int,
                        default=os.environ.get("RPENT_ROBOCASA_CUDA_DEVICE"),
                        help="Disjoint GPU device for headless EGL simulator rendering")
    parser.add_argument("--env-python",
                        default=os.environ.get("RPENT_ROBOCASA_PYTHON") or os.environ.get("ROBOCASA_PYTHON"),
                        help="Python interpreter of the isolated RoboCasa365 simulator environment")
    parser.add_argument("--starvla-python",
                        default=os.environ.get("RPENT_STARVLA_PYTHON") or os.environ.get("STARVLA_PYTHON"),
                        help="Python interpreter of the StarVLA environment when spawning locally")
    parser.add_argument("--starvla-root",
                        default=os.environ.get("RPENT_STARVLA_ROOT") or os.environ.get("STARVLA_ROOT"),
                        help="Checkout path of the training_subtask_vla branch (for local server spawn)")


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if not args.task_name:
        raise ValueError("--task-name is required")
    recipe_tag = f"{args.task_name}_{args.split}_s{args.seed}"
    prompt_vars = {
        "task_name": args.task_name,
        "split": args.split,
        "seed": args.seed,
        "recipe_tag": recipe_tag,
    }
    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_{recipe_tag}"
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars=prompt_vars,
        task_desc={"task_name": args.task_name, "split": args.split, "seed": args.seed},
    )


def _subprocess_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env.update(extra)
    return env


def _spawn_env_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, RpcClient]:
    if args.env_endpoint is None:
        host, port = "127.0.0.1", pick_free_port()
        env_python = getattr(args, "env_python", None) or sys.executable
        repo_root = str(get_repo_root())
        pythonpath = repo_root + (
            os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
        )
        cmd = [
            env_python,
            str(get_repo_root() / "robots" / "robocasa" / "env_server.py"),
            "--task-name", args.task_name,
            "--split", args.split,
            "--seed", str(args.seed),
            "--transport", "http",
            "--host", host,
            "--port", str(port),
            "--parent-watch",
        ]
        env_gpu = getattr(args, "env_cuda_device", None)
        if env_gpu is not None:
            cmd.extend(["--cuda-device", str(env_gpu)])
        env_vars = {
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "OPENCV_OPENCL_RUNTIME": "disabled",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "PYTHONPATH": pythonpath,
        }
        nv_egl_json = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
        if not os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES") and nv_egl_json.is_file():
            env_vars["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nv_egl_json)
        daemon = ProcessDaemon(
            name="env_server",
            cmd=cmd,
            env=_subprocess_env(**env_vars),
            log_path=str(Path(output_dir) / "env_server.log"),
        )
        daemon.start()
        return daemon, HttpRpcClient(f"http://{host}:{port}")

    protocol, host, port = parse_endpoint(args.env_endpoint)
    if protocol == "socket":
        return None, SocketRpcClient(host, port)
    if protocol == "http":
        return None, HttpRpcClient(f"http://{host}:{port}")
    raise ValueError(f"--env-endpoint protocol must be http or socket, got {protocol!r}")


class _HttpHealthzProbe:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port

    def call(self, method: str, args: Any = (), kwargs: Any = None, timeout_s: float = 30.0) -> dict[str, Any]:
        if method != "healthz":
            raise RuntimeError(f"Unsupported probe method: {method!r}")
        with _NO_PROXY_OPENER.open(
            f"http://{self.host}:{self.port}/healthz", timeout=timeout_s
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"/healthz returned HTTP {resp.status}")
        return {"ok": True}


def _spawn_starvla_server(
    args: argparse.Namespace, output_dir: Path
) -> tuple[ProcessDaemon | None, _HttpHealthzProbe]:
    if args.vla_endpoint:
        host, port = parse_starvla_endpoint(args.vla_endpoint)
        return None, _HttpHealthzProbe(host, port)

    if not args.starvla_python or not args.starvla_root or not args.vla_model_path:
        raise ValueError(
            "Provide either --vla-endpoint (e.g. http://127.0.0.1:18500) OR "
            "all of --starvla-python, --starvla-root, and --vla-model-path."
        )
    host, port = "127.0.0.1", pick_free_port()
    server_script = (
        Path(args.starvla_root)
        / "deployment"
        / "model_server"
        / "starvla_robocasa_http_server.py"
    )
    extra_env = {"PYTHONPATH": str(args.starvla_root)}
    if args.cuda_device is not None:
        extra_env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    daemon = ProcessDaemon(
        name="starvla_server",
        cmd=[
            str(args.starvla_python),
            "-u",
            str(server_script),
            "--ckpt_path", str(args.vla_model_path),
            "--host", host,
            "--port", str(port),
            "--use_bf16",
        ],
        env=_subprocess_env(**extra_env),
        log_path=str(Path(output_dir) / "starvla_server.log"),
    )
    daemon.start()
    return daemon, _HttpHealthzProbe(host, port)


def _apply_memory_env(args: argparse.Namespace) -> None:
    if getattr(args, "memory_base_url", None):
        os.environ["RPENT_MEMORY_BASE_URL"] = str(args.memory_base_url)
    if getattr(args, "memory_model", None):
        os.environ["RPENT_MEMORY_MODEL"] = str(args.memory_model)
    if getattr(args, "grounding_url", None):
        os.environ["RPENT_GROUNDING_URL"] = str(args.grounding_url)


def init_shared_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    _apply_memory_env(args)
    daemons: dict[str, ProcessDaemon] = {}
    vla_daemon, vla_probe = try_spawn_server(
        daemons,
        dashboard_events,
        "vla",
        lambda: _spawn_starvla_server(args, output_dir),
    )
    try_wait_server(
        daemons,
        dashboard_events,
        "vla",
        vla_probe,
        vla_daemon,
        timeout_s=300.0,
    )
    vla_client = StarVLAClient(vla_probe.host, vla_probe.port)
    g_url = getattr(args, "grounding_url", None) or os.environ.get("RPENT_GROUNDING_URL")
    grounding_client = GroundingSamClient(g_url) if g_url else None
    return list(daemons.values()), {
        "vla_client": vla_client,
        "grounding_client": grounding_client,
        "vla_backend": "starvla",
    }


def init_task_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    shared: dict[str, Any] | None = None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    from robots.robocasa.env_client import RoboCasaEnvClient

    daemons: dict[str, ProcessDaemon] = {}
    env_daemon, env_rpc = try_spawn_server(
        daemons,
        dashboard_events,
        "env",
        lambda: _spawn_env_server(args, output_dir),
    )
    try_wait_server(
        daemons,
        dashboard_events,
        "env",
        env_rpc,
        env_daemon,
        timeout_s=600.0,
    )
    env_client = RoboCasaEnvClient(
        env_rpc,
        expected_meta={
            "task_name": args.task_name,
            "split": args.split,
            "seed": args.seed,
        },
    )
    prim_kwargs: dict[str, Any] = {
        "env_client": env_client,
        "workdir": str(output_dir),
        "hi_res": int(getattr(args, "hi_res", 0) or 0),
        "vla_backend": "starvla",
    }
    if shared is not None:
        prim_kwargs["vla_client"] = shared.get("vla_client")
        prim_kwargs["grounding_client"] = shared.get("grounding_client")
    return list(daemons.values()), prim_kwargs


def _init_runtime(
    args: argparse.Namespace, output_dir: Path, dashboard_events: DashboardEventSink
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    shared_daemons, shared = init_shared_runtime(args, output_dir, dashboard_events)
    task_daemons, prim_kwargs = init_task_runtime(args, output_dir, dashboard_events, shared=shared)
    return [*shared_daemons, *task_daemons], prim_kwargs
