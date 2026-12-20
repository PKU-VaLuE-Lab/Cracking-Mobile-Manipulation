"""Automated OSS sanitization & credential-leak regression suite."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("company_or_internal_infra", re.compile(
        r"\b(alibaba|alibaba-inc|alipay|antgroup|antfin|antsys|tbsite|aliyun|idealab|qoder|infini|yuque|nebula|aistudio|lingjun|ssctl)\b",
        re.IGNORECASE,
    )),
    ("internal_paths_or_ips", re.compile(
        r"(oss_bucket|/robby/|/checkpoint/binary|30\.66\.115|wangzhixuan)",
        re.IGNORECASE,
    )),
    ("live_tokens", re.compile(r"(ghp_[A-Za-z0-9]{10,}|pt-[A-Za-z0-9_-]{12,})")),
    ("internal_model_codenames", re.compile(r"gpt-5\.6-(luna|terra|sol)", re.IGNORECASE)),
    ("personal_username_non_email", re.compile(r"wangzixuan(?!2024@ia\.ac\.cn)", re.IGNORECASE)),
)

SKIP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".mp4", ".pt", ".safetensors", ".pyc"})


def _iter_repo_text_files() -> list[Path]:
    files: list[Path] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "runs", "logs", "results"} for part in p.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIXES:
            continue
        if p == Path(__file__).resolve():
            continue
        files.append(p)
    return sorted(files)


def test_no_company_server_or_credential_leaks() -> None:
    violations: list[str] = []
    for path in _iter_repo_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT)
        for label, pat in FORBIDDEN_PATTERNS:
            for match in pat.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:{line_no} [{label}] matched {match.group(0)!r}")
    assert not violations, "Sanitization violations found:\n" + "\n".join(violations[:30])


def test_no_simulator_cheat_modules_present() -> None:
    forbidden_files = [
        "rpent/planner/qoder.py",
        "scripts/submit_qoder_custom20.sh",
        "robots/robocasa/grasp_weld.py",
        "robots/robocasa/carry_guard.py",
        "robots/robocasa/leftovers_guard.py",
        "robots/robocasa/stir_guard.py",
        "robots/robocasa/straw_nav.py",
        "robots/robocasa/tupperware_nav.py",
    ]
    present = [f for f in forbidden_files if (REPO_ROOT / f).exists()]
    assert not present, f"Forbidden internal/cheat files still exist: {present}"
