"""Common physical agent tools."""
from __future__ import annotations

import os
from pathlib import Path

from rpent.tools.toolkit import readonly
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_output_dir

TOOLS_SPEC: list[dict] = [
    {
        "name": "read_text_file",
        "description": (
            "Read a UTF-8 text file. Use for past recipe JSONLs, audit JSONs, "
            "and memory files. Large files are truncated."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or repo-relative path"},
                "max_chars": {"type": "integer", "description": "Max chars (default 40000)"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_text_file",
        "description": (
            "Write a UTF-8 text file (creates parent dirs). Use this to save "
            "the working recipe JSONL and the final audit JSON at the end of "
            "a successful run."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_dir",
        "description": (
            "List files in a directory (non-recursive). Default = {{output_dir}}. "
            "Use to inspect the working directory or to discover existing "
            "recipes in resources/libero/results_*_pert/."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Default: {{output_dir}}"},
            },
        },
    },
    {
        "name": "finish",
        "description": (
            "Call when the task is complete or unrecoverable. Halts the agent "
            "loop. Save any artifacts (recipe, audit) BEFORE calling finish."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Outcome, e.g. 'success', 'failure', or 'stuck'.",
                },
                "summary": {
                    "type": "string",
                    "description": "Short natural-language summary of the run.",
                },
            },
            "required": ["status", "summary"],
        },
    },
]


def _resolve(path: str, *, base: Path | None = None) -> Path:
    """Resolve a model-supplied path.

    Relative paths land in the RUN's output dir, not the repo root. Resolving
    against the repo root meant a model writing the bare audit filename the
    prompt names ("<recipe_tag>.json") dropped it next to pyproject.toml: the
    repo currently holds two such strays, BreadSelection_target_s0.json and
    DeliverStraw_target_s0.json. Under 8-way parallelism those silently overwrite
    each other, and no analysis scanning run directories ever sees them.
    ``list_dir`` already defaulted to the output dir; reads and writes did not.
    """
    p = Path(path)
    if not p.is_absolute():
        p = (base or get_output_dir()) / p
    return p


def _reject_escape(p: Path) -> str | None:
    """Return an error message if ``p`` is outside the run's output dir."""
    try:
        out = get_output_dir().resolve()
        target = p.resolve()
    except Exception:
        return None
    if target == out or out in target.parents:
        return None
    return (
        f"refusing to write outside the run output dir: {target} "
        f"(output_dir={out}). Use a path under output_dir."
    )


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return (
        text[:max_chars]
        + f"\n\n[TRUNCATED — file is {len(text)} chars, showed first {max_chars}]"
    )


@readonly
def read_text_file(path: str, max_chars: int = 40000) -> dict:
    # Reads legitimately reach repo-relative corpora (past recipes, memory,
    # resources/), so try the output dir first and fall back to the repo root.
    p = _resolve(path)
    if not p.exists():
        fallback = _resolve(path, base=get_repo_root())
        if fallback.exists():
            p = fallback
    if not p.exists():
        return {"error": f"file not found: {p}"}
    if p.is_dir():
        return {"error": f"is a directory: {p}"}
    try:
        text = p.read_text(errors="replace")
    except Exception as e:
        return {"error": str(e)}
    return {"path": str(p), "size": len(text), "content": _truncate(text, max_chars)}


@readonly
def write_text_file(path: str, content: str) -> dict:
    p = _resolve(path)
    if (err := _reject_escape(p)) is not None:
        return {"error": err}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return {"path": str(p), "bytes_written": len(content.encode("utf-8"))}


@readonly
def list_dir(path: str = "") -> dict:
    # Default to the current output dir (so parallel agents see their own).
    p = _resolve(path) if path else get_output_dir()
    if not p.exists():
        return {"error": f"directory not found: {p}"}
    files = sorted(os.listdir(p))
    return {"path": str(p), "count": len(files), "files": files}


@readonly
def finish(status: str, summary: str) -> dict:
    """Signal that the run is complete. Halts the agent loop.

    The ``_finish`` sentinel is what each planner detects to stop the
    tool-calling loop — see ``event.part.tool_name == "finish"`` in
    :meth:`rpent.planner.api_loop.ApiAgentLoop._solve` and the
    ``pending_finish`` bookkeeping in
    :class:`rpent.planner.claude_code._Recorder`.
    """
    return {"_finish": True, "status": status, "summary": summary}


TOOL_HANDLERS: dict = {
    "read_text_file": read_text_file,
    "write_text_file": write_text_file,
    "list_dir": list_dir,
    "finish": finish,
}
