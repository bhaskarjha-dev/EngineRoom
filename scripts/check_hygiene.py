"""Repository hygiene and policy verification for EngineRoom."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_STRINGS = [
    "litellm",
    "langfuse",
    "locust",
    "modal-starter",
    "kramak",
    "qwen3.5",
    "autoawq",
    "benchmark_serving.py",
]

FORBIDDEN_FILES = [
    "CONTRACT.md",
    "CLAUDE.md",
    "GEMINI.md",
]

MAX_BINARY_BYTES = 5 * 1024 * 1024  # 5 MiB guard against accidentally committed weights/dumps
CHECK_EXTENSIONS = {".py", ".go", ".md", ".yaml", ".yml", ".toml", ".tf", ".hcl"}
SKIP_DIRS = {".git", ".spec", ".venv", ".ruff_cache", ".pytest_cache", "mlruns", "node_modules"}


def _git_tracked_or_unignored(root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [
            p
            for p in root.rglob("*")
            if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
        ]
    files: list[Path] = []
    for line in proc.stdout.splitlines():
        rel = line.strip()
        if rel:
            p = root / rel
            if p.is_file():
                files.append(p)
    return files


def main() -> int:
    root = Path(".").resolve()
    errors: list[str] = []

    # 1. Verify .spec/ and CONTRACT.md are git-ignored and absent from git index
    for secret_path in (".spec", "CONTRACT.md"):
        proc = subprocess.run(
            ["git", "ls-files", "--cached", secret_path],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.stdout.strip():
            errors.append(f"Private path tracked in git index: {secret_path}")

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    exclude_file = root / ".git" / "info" / "exclude"
    exclude_text = exclude_file.read_text(encoding="utf-8") if exclude_file.exists() else ""
    has_private_docs = (root / ".spec").exists() or (root / "CONTRACT.md").exists()
    for req in (".spec/", "CONTRACT.md"):
        if req not in gitignore:
            errors.append(f"Missing exclusion '{req}' in .gitignore")
        if has_private_docs and req not in exclude_text:
            errors.append(f"Missing exclusion '{req}' in .git/info/exclude")

    # 2. Scan candidate files for forbidden tokens, large files, and prose hygiene
    for path in _git_tracked_or_unignored(root):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(".spec/") or path.name in FORBIDDEN_FILES:
            errors.append(f"Forbidden file present or unignored: {rel}")
            continue
        if path.stat().st_size > MAX_BINARY_BYTES:
            errors.append(f"Oversized file (>5 MiB) unignored: {rel}")
        if path.suffix.lower() not in CHECK_EXTENSIONS or rel == "scripts/check_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        lower = text.lower()
        for bad in FORBIDDEN_STRINGS:
            if re.search(rf"\b{re.escape(bad)}\b", lower):
                errors.append(f"Forbidden dependency/pattern '{bad}' found in {rel}")
        if (rel in {"README.md", "docs/PROCESS.md"} or rel.startswith("docs/writeups/")) and (
            "\u2014" in text or " -> " in text
        ):
            errors.append(f"Em-dash or prose arrow found in outward prose file: {rel}")

    if errors:
        for err in errors:
            print(f"[HYGIENE FAIL] {err}", file=sys.stderr)
        return 1

    print("[HYGIENE OK] Clean repo exclusions, zero forbidden tokens, and zero oversized blobs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
