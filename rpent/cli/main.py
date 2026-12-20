"""Physical agent main CLI entrypoint."""
# `rpent/cli/`
#
# CLI entrypoints for RPent (currently just `main.py`).
#
# ## Run
#
# `main()` is exposed as the `rpent` console script (see `[project.scripts]`
# in `pyproject.toml`):
#
# ```bash
# rpent --env libero --suite libero_object_task --task 0 --seed 0 [...]
# ```
#
# ## Note
#
# Do not import `rpent.cli` from other `rpent` modules. `main.py` pulls in
# `rpent.planner`, `rpent.envs`, `rpent.utils`, `rpent.dashboard`, and
# `rpent.tools`, so importing the CLI back into any of them would create an
# import cycle. Nothing else should depend on this package.
from __future__ import annotations

import argparse
import json
import queue
import shlex
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

from rpent.cli.tui import (
    start_first_prompt_resolver,
    start_interactive_reader,
)
from rpent.dashboard.events import (
    NullDashboardEventSink,
    RunStartedEvent,
)
from rpent.envs import enumerate_envs, get_env_spec, get_toolkit
from rpent.planner.base import build_planner
from rpent.utils.daemon import cgroup_oom_snapshot
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.resources import ensure_resources
from rpent.utils.run_result import build_result, exit_code

logger = get_logger("agent")


# ---------------------------------------------------------------------------
# API agent transcript serialization
# ---------------------------------------------------------------------------


def _strip_images(value):
    """Return a copy of ``value`` with inline image payloads omitted.

    SDK objects are left untouched; ``json.dump(..., default=str)`` handles
    them at write time. Only the bulky base64 image blocks are replaced.
    """
    if isinstance(value, list):
        return [_strip_images(v) for v in value]
    if isinstance(value, dict):
        if value.get("type") == "image":
            return {"type": "image", "source": {"_omitted_for_transcript": True}}
        if value.get("type") == "image_url":
            return {"type": "image_url", "image_url": {"_omitted_for_transcript": True}}
        return {k: _strip_images(v) for k, v in value.items()}
    return value


def _serialize_messages(messages: list[dict]) -> list[dict]:
    """Strip inline image payloads from messages before writing the transcript."""
    return [
        {**{k: v for k, v in m.items() if k != "content"},
         "content": _strip_images(m.get("content"))}
        for m in messages
    ]


# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------


def _install_termination_handler() -> None:
    """Turn SIGTERM/SIGINT into ``SystemExit`` so ``main()``'s ``finally`` runs.

    Batch drivers wrap each run in ``timeout <N> rpent ...``, which sends
    SIGTERM. Python's default SIGTERM disposition kills the interpreter outright:
    the teardown block never executes, so the run loses ``result_*.json``,
    ``transcript_*.json``, the recipe and ``episode.mp4``, leaving only the
    incrementally-written ``states.json``. Raising instead lets the whole
    teardown path run and the verdict land on disk.

    The handler disarms itself first, so a second SIGTERM cannot interrupt the
    teardown it just triggered. That does mean SIGTERM stops working once
    teardown has begun -- deliberate; use SIGKILL (``timeout -k``) if the
    teardown itself wedges.
    """
    def _handler(signum, _frame):
        try:
            signal.signal(signum, signal.SIG_IGN)
        except Exception:
            pass
        name = signal.Signals(signum).name
        logger.error("received %s; unwinding so the verdict is written", name)
        raise SystemExit(f"terminated by signal {name}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            # Not the main thread, or the platform disallows it.
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    known_envs = enumerate_envs()
    known_envs_text = ", ".join(known_envs) if known_envs else "none"
    ap = argparse.ArgumentParser(
        description="RPent: Agentic Infrastructure for the Physical World",
    )

    ap.add_argument(
        "--env",
        dest="env_name",
        required=True,
        choices=known_envs,
        help=f"Environment backend. Known environments: {known_envs_text}.",
    )

    # models
    ap.add_argument("--planner", default="api",
                    choices=["api", "claude_code", "codex"],
                    help="LLM backend: api | claude_code | codex.")
    ap.add_argument("--model", default=None,
                    help="Model id. For the 'api' planner, prefix the provider "
                         "(e.g. google-gla:gemini-2.5-pro, openai:gpt-5, "
                         "anthropic:claude-sonnet-4-5). For claude_code/codex this "
                         "overrides the backend default model.")
    ap.add_argument("--base-url", default=None,
                    help="API base URL. Defaults to the selected backend's base URL env var.")
    ap.add_argument("--max-turns", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--no-images", action="store_true",
                    help="Never send image bytes to the model (api planner only). "
                         "Use for text-only models that reject image input "
                         "(e.g. 400 \"message type 'image_url' is not supported\"); "
                        "read_image then returns the image name instead, with a notice.")
    ap.add_argument("--planner-timeout-s", type=int, default=None,
                    help="Wall-clock cap for api/claude_code/codex planner "
                         "runs. Terminal interactive API/Claude sessions are "
                         "exempt. Defaults to CODEX_TIMEOUT_S (codex only), "
                         "CELL_TIMEOUT_S, or 1200.")
    ap.add_argument("--claude-code-max-budget-usd", type=float, default=None,
                    help="Budget passed to claude -p --max-budget-usd. "
                         "Defaults to MAX_BUDGET_USD env or 10.")

    # other config
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--dashboard", action="store_true",
                    help="Start a local dashboard server for this single run.")
    ap.add_argument("--dashboard-host", default="127.0.0.1",
                    help="Dashboard bind host. Defaults to 127.0.0.1.")
    ap.add_argument("--dashboard-port", type=int, default=0,
                    help="Dashboard port. 0 asks the OS for a free port.")
    ap.add_argument("--dashboard-language", choices=["en", "zh-cn"], default="en",
                    help="Dashboard UI language. 'zh-cn' serves the Chinese "
                         "translation; defaults to English.")
    ap.add_argument("--verbose", action="store_true",
                    help="Enable DEBUG-level logging for stdout and the run.log "
                         "file. Defaults to INFO when not set.")
    ap.add_argument("--interactive", "-i", action="store_true",
                    help="Interactive mode: opens an interactive cli session.")

    return ap


def main() -> int:
    parser = _build_argparser()
    # Two-phase argparse: first grab --env / --dashboard so we know which
    # env's flags to add and whether to make its required flags optional.
    early, _ = parser.parse_known_args()

    env_spec = get_env_spec(early.env_name)
    env_spec.add_cli_args(parser, use_dashboard=early.dashboard)
    args = parser.parse_args()
    if args.dashboard and args.interactive:
        parser.error("--dashboard and --interactive cannot be used together")
    if args.dashboard:
        from rpent.cli.dashboard import run_dashboard_session

        return run_dashboard_session(args, env_spec, parser=parser)

    run_config = env_spec.parse_config(args)
    recipe_tag = run_config.recipe_tag
    output_dir = run_config.output_dir
    prompt_vars = run_config.prompt_vars
    task_desc = run_config.task_desc

    env_name = args.env_name

    # mkdir + logging wiring (env-side already picked the path).
    output_dir = init_output_dir(output_dir, verbose=args.verbose)
    logger.info("physical agent cmd: %s", shlex.join([sys.executable, *sys.argv]))
    _install_termination_handler()

    ensure_resources(env_name)

    dashboard_events = NullDashboardEventSink()

    planner = build_planner(
        args.planner,
        output_dir=output_dir,
        recipe_tag=recipe_tag,
        env_name=env_name,
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        planner_timeout_s=args.planner_timeout_s,
        claude_code_max_budget_usd=args.claude_code_max_budget_usd,
        dashboard_events=dashboard_events,
        no_images=args.no_images,
    )
    prompt_bundle = env_spec.prompts
    prompt_vars = {**prompt_vars, "output_dir": output_dir}
    system_prompt = prompt_bundle.render(
        "system",
        variables=prompt_vars,
    )
    user_msg = prompt_bundle.render(
        "user",
        variables=prompt_vars,
    )

    input_queue: "queue.Queue[str | None] | None" = None
    await_first_prompt: "Callable[[], str | None] | None" = None
    if args.interactive:
        input_queue = queue.Queue()
        # Pre-fill the first prompt with the rendered default task (editable
        # preset);
        start_interactive_reader(input_queue, first_prompt_default=user_msg)
        logger.info(
            "interactive mode on: the built-in task is pre-filled — "
            "edit it and press Enter, submit it as-is, or clear it to "
            "type your own. Once running, type to steer the agent. "
            "/help for commands."
        )
        # Resolve the opening prompt on a background thread so the user can type
        # it while the (slow) env/VLA servers boot below.
        await_first_prompt = start_first_prompt_resolver(input_queue)

    # --- agent loop --------------------------------------------------------
    t0 = time.time()
    finish_result, messages, agent_error = None, [], None
    stats: dict = {}
    records: list = []
    # Defaults to error: if the verdict could never be built, the run must not
    # exit as though it produced a measurement.
    outcome = "error"
    # Bound before the try so the teardown can always run: env/VLA spawn and
    # toolkit construction used to sit outside it, so a failure there leaked the
    # daemons it had already started and produced no result record at all.
    daemons: list = []
    toolkit = None
    first_user_msg: str | None = user_msg
    if await_first_prompt is not None:
        # Block until the opening prompt typed during startup is ready.
        first_user_msg = await_first_prompt()
        if first_user_msg is None:
            logger.info("no task entered; ending session before start.")
    try:
        # --- initialise environment ----------------------------------------
        daemons, primitives_kwargs = env_spec.init_runtime(
            args,
            output_dir,
            dashboard_events,
        )

        # --- toolkit -------------------------------------------------------
        toolkit = get_toolkit(
            env_name,
            primitives_kwargs=primitives_kwargs,
            dashboard_events=dashboard_events,
        )
        toolkit.set_action_budget(args.max_turns)

        if first_user_msg is not None:
            if hasattr(toolkit, "format_initial_user_message"):
                first_user_msg = toolkit.format_initial_user_message(first_user_msg)
            dashboard_events.emit(RunStartedEvent())
            result = planner.solve(
                system_prompt=system_prompt,
                user_message=first_user_msg,
                toolkit=toolkit,
                max_turns=args.max_turns,
                input_queue=input_queue,
            )
            finish_result = result.finish_result
            messages = result.messages
            stats = result.stats
            agent_error = result.error
    except SystemExit as exc:
        # Raised by the SIGTERM/SIGINT handler. Recorded like any other reason
        # the run ended so it reaches derive_outcome() as a wall-clock kill.
        agent_error = str(exc) or "terminated by signal"
        logger.error("%s", agent_error)
    except Exception as exc:
        logger.error("EXCEPTION in agent loop: %s", exc)
        agent_error = str(exc)
    finally:
        # The agent's own wall clock, taken before teardown: encoding
        # episode.mp4 and stopping daemons adds tens of seconds that would
        # otherwise be charged to planner time.
        elapsed = time.time() - t0

        # Stop any tool still executing BEFORE reading the trace. On the timeout
        # path the planner's worker thread is a daemon thread that keeps running
        # inside execute_tool, so teardown would otherwise race a live rollout:
        # records() deep-copies the step list while it is being appended to,
        # stop_recording() reassigns the frame buffer under record_frame(), and
        # the tool's own post-call dump_state rewrites states.json after the
        # verdict was already derived from it.
        if toolkit is not None:
            try:
                toolkit.cancel_active_and_wait(timeout_s=30.0)
            except Exception as exc:
                logger.warning("could not cancel in-flight tool: %s", exc)

        # Snapshot the step records while the env state is still attached; the
        # verdict is derived from these, not from the planner's audit.
        try:
            records = toolkit.state.records() if toolkit is not None else []
        except Exception as exc:
            logger.warning("could not read step records: %s", exc)
            records = []

        # ORDER MATTERS. The measurement is written first and the expensive
        # artifacts last, because this block can itself be cut short: the outer
        # `timeout -k` escalates to SIGKILL, which no handler can defer. Encoding
        # episode.mp4 walks a buffer of tens of thousands of frames and takes
        # minutes, so anything sequenced behind it is what gets lost.
        #
        # Each step is guarded on its own: a run that crashed is the run whose
        # verdict matters most, and no single failure may take the rest with it.
        # Why the run ended, as the OS saw it. Captured HERE, before the
        # `d.stop()` below: stop() signals the group, after which poll() reports
        # -SIGTERM and the real cause of death is unrecoverable. A dead
        # env_server is the single most common way a run produces no measurement
        # (35 of 37 in the custom20_20260824 sweep), and until now the only trace
        # was "Remote end closed connection" on the client side.
        daemon_status: list = []
        try:
            daemon_status = [d.status() for d in daemons]
            oom = cgroup_oom_snapshot()
            for st in daemon_status:
                if st.get("returncode") is not None:
                    logger.error(
                        "%s DIED before teardown: returncode=%s%s  oom=%s",
                        st.get("name"),
                        st.get("returncode"),
                        f" (killed by {st['signal']})" if st.get("signal") else "",
                        oom or "<unavailable>",
                    )
                    for line in st.get("log_tail") or []:
                        logger.error("  %s| %s", st.get("name"), line)
            if oom:
                daemon_status.append({"name": "_cgroup", **oom})
        except Exception as exc:
            logger.warning("could not snapshot daemon status: %s", exc)

        result_record: dict | None = None
        try:
            result_record = build_result(
                task_desc=task_desc,
                recipe_tag=recipe_tag,
                model=args.model,
                records=records,
                elapsed_s=elapsed,
                finish_result=finish_result,
                agent_error=agent_error,
                stats=stats,
            )
            outcome = result_record["outcome"]
            # Forensics ride along with the verdict rather than in a sidecar file:
            # the verdict is the one artifact every batch driver already reads, and
            # a separate file is exactly what gets lost when teardown is cut short.
            if daemon_status:
                result_record["daemon_status"] = daemon_status
            result_path = Path(output_dir) / f"result_{recipe_tag}.json"
            with open(result_path, "w") as f:
                json.dump(result_record, f, indent=2, default=str)
            logger.info("result: %s", result_path)
            logger.info(
                "outcome: %s (env_success=%s, is_measurement=%s)",
                outcome,
                result_record["env_success"],
                result_record["is_measurement"],
            )
        except Exception as exc:
            logger.error("could not write result: %s", exc)

        # `<recipe_tag>.json` is the audit path the prompt asks the *model* to
        # write, and the path batch drivers glob for. Relying on the model to
        # produce it loses the file exactly when a run went worst: in the
        # custom20_cluster_repro sweep 17/100 runs had none, 13 because the
        # planner was killed mid-turn, and one of those had actually SUCCEEDED.
        # So the framework now always writes it, and folds the model's own audit
        # in under `agent_audit` when it exists rather than being replaced by it.
        if result_record is not None:
            try:
                audit_path = Path(output_dir) / f"{recipe_tag}.json"
                agent_audit = None
                if audit_path.exists():
                    try:
                        agent_audit = json.loads(audit_path.read_text())
                    except Exception as exc:
                        agent_audit = {"_unparseable": str(exc)}
                merged = {
                    **result_record,
                    "status": result_record["outcome"],
                    "success": result_record["env_success"],
                    "written_by": "framework",
                    "agent_audit": agent_audit,
                }
                with open(audit_path, "w") as f:
                    json.dump(merged, f, indent=2, default=str)
                logger.info("audit: %s", audit_path)
            except Exception as exc:
                logger.warning("could not write audit json: %s", exc)

        transcript_path = Path(output_dir) / f"transcript_{recipe_tag}.json"
        try:
            with open(transcript_path, "w") as f:
                json.dump(
                    {
                        **task_desc,
                        "model": args.model,
                        "elapsed_s": round(elapsed, 1),
                        "finish": finish_result,
                        "stats": stats,
                        "messages": _serialize_messages(messages),
                    },
                    f,
                    indent=2,
                    default=str,
                )
            logger.info("transcript: %s", transcript_path)
        except Exception as exc:
            logger.warning("could not write transcript: %s", exc)

        if toolkit is not None:
            try:
                recipe_path = toolkit.write_recipe(recipe_tag)
                logger.info("recipe: %s", recipe_path)
            except Exception as exc:
                logger.warning("could not write recipe: %s", exc)

        for d in daemons:
            try:
                d.stop()
            except Exception as exc:
                logger.warning("daemon stop failed: %s", exc)

        # Last: minutes of video encoding, nothing depends on it.
        if toolkit is not None:
            try:
                toolkit.close()
            except Exception as exc:
                logger.warning("toolkit close failed: %s", exc)

        logger.info("elapsed: %.1fs", elapsed)
        logger.info("usage: in=%s out=%s tool_calls=%s",
                     stats.get('total_input_tokens', '?'),
                     stats.get('total_output_tokens', '?'),
                     stats.get('tool_calls', '?'))
        if agent_error:
            logger.error("error: %s", agent_error)

    return exit_code(outcome)


if __name__ == "__main__":
    sys.exit(main())
