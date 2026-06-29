"""Sanitization gate — zero hits on sensitive patterns before publish."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCAN_DIRS = ["bev", "tests", "scripts", "figures"]
SCAN_FILES = [
    "run_pipeline.py",
    "requirements.txt",
    "README.md",
    "SCOPE.md",
    "LEARNING.md",
    "EXTENSIONS.md",
    ".gitignore",
]

SKIP_REL = {
    "scripts/sanitize.py",
    "LICENSE",
}

SKIP_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git"}

PATTERNS = {
    "client/tool names": re.compile(r"\b(Pave|Augrade|NavVis|Brannan)\b", re.I),
    "point-cloud exts": re.compile(r"\.(e57|ply|las)\b", re.I),
    "secrets": re.compile(r"\b(api_key|secret_key|password|access_token|private_key)\b", re.I),
    "machine username": re.compile(r"\bsudha\b", re.I),
}

ALLOWLIST = {
    ".gitignore": {"point-cloud exts"},
}


def iter_files() -> list[Path]:
    files: list[Path] = []
    for d in SCAN_DIRS:
        p = ROOT / d
        if p.is_dir():
            for f in p.rglob("*"):
                if any(part in SKIP_DIR_NAMES for part in f.parts):
                    continue
                if f.suffix == ".pyc":
                    continue
                files.append(f)
    for name in SCAN_FILES:
        p = ROOT / name
        if p.is_file():
            files.append(p)
    return sorted(f for f in files if f.is_file())


def main() -> int:
    print("=== SANITIZATION GATE ===\n")
    failures = 0
    for label, pattern in PATTERNS.items():
        hits: list[str] = []
        for path in iter_files():
            rel = path.relative_to(ROOT).as_posix()
            if rel in SKIP_REL:
                continue
            if label in ALLOWLIST.get(path.name, set()):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"  {rel}:{i}: {line.strip()[:100]}")
        if hits:
            failures += 1
            print(f"FAIL [{label}]")
            print("\n".join(hits[:20]))
            if len(hits) > 20:
                print(f"  ... and {len(hits) - 20} more")
        else:
            print(f"OK   [{label}]")
        print()
    if failures:
        print(f"GATE FAILED ({failures} pattern groups matched)")
        return 1
    print("GATE PASSED — zero sensitive hits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
