"""Pre-publication check: secrets, personal paths, files that should not be public, mock records, missing screenshots.

    python scripts/prepublish_check.py          # run from the repository root; exit code 1 if any FAIL

Checks what git would publish (tracked + untracked-not-ignored files) when this is a git repo, otherwise the working tree.
Pattern checks are heuristic: a clean run is not a guarantee, but every hit is real text in a file you are about to publish.
"""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}
BAD_NAME = [r"(^|/)\.env$", r"(^|/)\.venv/", r"__pycache__", r"\.egg-info/", r"\.pyc$", r"\.whl$", r"\.zip$", r"(^|/)data/raw/", r"(^|/)runs_ui/",
            r"(^|/)runs/_(mock|scratch)", r"(^|/)reports/_mock", r"\.log$", r"\.DS_Store$", r"Thumbs\.db$", r"\.ipynb_checkpoints", r"\.pytest_cache"]
SECRETS = {
    "Groq key": r"gsk_[A-Za-z0-9]{20,}", "OpenAI-style key": r"\bsk-[A-Za-z0-9_-]{20,}", "GitHub token": r"\b(ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}", "AWS key id": r"\bAKIA[0-9A-Z]{16}", "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "non-empty API key assignment": r"(?im)^[ \t]*[A-Z_]*API_KEY[ \t]*=[ \t]*['\"]?[A-Za-z0-9_\-]{8,}",
}
PERSONAL = {
    "Windows user path": r"[A-Za-z]:\\Users\\[^\\\s\"']+", "macOS user path": r"/Users/[A-Za-z0-9._-]+/", "Linux home path": r"/home/(?!runner\b)[A-Za-z0-9._-]+/",
    "email address": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
}
TEXT_EXT = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".ps1", ".cfg", ".csv", ".tex", ".ini", ".example", ""}
SCREENSHOTS = ["playground", "evaluation", "guardrails", "experiment_runner"]
fails: list[str] = []
warns: list[str] = []
infos: list[str] = []


def gitignored(s: str) -> bool:
    """Crude .gitignore match for the not-a-repo-yet case (directory prefixes and simple globs only)."""
    gi = Path(".gitignore")
    if not gi.exists():
        return False
    for line in gi.read_text(encoding="utf-8").splitlines():
        pat = line.strip()
        if not pat or pat.startswith("#"):
            continue
        if pat.endswith("/") and (s.startswith(pat) or f"/{pat}" in f"/{s}"):
            return True
        if fnmatch.fnmatch(s, pat) or fnmatch.fnmatch(Path(s).name, pat):
            return True
    return False


def files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")
        infos.append("file list: git (tracked + untracked, ignoring .gitignore matches)")
        return [Path(p) for p in out if p and Path(p).exists()]
    except Exception:
        infos.append("file list: working tree walk with a simple .gitignore match (not a git repo; run again after `git add .` for the exact list)")
        return [p.relative_to(ROOT) for p in ROOT.rglob("*") if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS)
                and not gitignored(p.relative_to(ROOT).as_posix())]


def main() -> int:
    fs = files()
    for f in fs:
        s = f.as_posix()
        for pat in BAD_NAME:
            if re.search(pat, s):
                fails.append(f"should not be published: {s}")
                break
        if f.name in {"pilot_output.txt", "attachment.txt"} or f.name.startswith("promptlab_update"):
            warns.append(f"working file, probably not meant for the repo: {s}")
        if f.stat().st_size > 5_000_000:
            warns.append(f"large file ({f.stat().st_size / 1e6:.1f} MB): {s}")
        if f.suffix.lower() in TEXT_EXT or f.name in {"LICENSE", ".gitignore", ".gitattributes"}:
            try:
                text = f.read_text(encoding="utf-8")
            except Exception:
                continue
            if s.endswith("scripts/prepublish_check.py"):
                continue
            for name, pat in SECRETS.items():
                if re.search(pat, text):
                    fails.append(f"possible secret ({name}): {s}")
            for name, pat in PERSONAL.items():
                m = re.search(pat, text)
                if m:
                    (warns if name != "email address" else infos).append(f"{name} in {s}: {m.group(0)}")
    for rec in (p for p in fs if p.as_posix().startswith("runs/") and p.name == "records.jsonl"):
        n_mock = sum('"is_mock": true' in line for line in rec.read_text(encoding="utf-8").splitlines())
        if n_mock:
            fails.append(f"{n_mock} MOCK records in {rec.as_posix()}")
    names = {f.as_posix() for f in fs}
    for req in ("LICENSE", "README.md", "frozen.json", "TEST_ACCESS_LOG.md", "reports/RESULTS.md", "reports/results.json", "data/splits/MANIFEST.json", "requirements.txt", "streamlit_app.py"):
        if req not in names:
            warns.append(f"expected file missing: {req}")
    if not any(n.startswith("runs/") and n.endswith("records.jsonl") for n in names):
        warns.append("no runs/*/records.jsonl in the publish set: the public demo will fall back to reports/results.json (numbers not recomputed)")
    for s in SCREENSHOTS:
        if f"screenshots/{s}.png" not in names:
            warns.append(f"README screenshot missing: screenshots/{s}.png")
    if "frozen.json" in names:
        try:
            json.loads(Path("frozen.json").read_text(encoding="utf-8"))
        except Exception as e:
            fails.append(f"frozen.json unreadable: {e!r}")
    for tag, items in (("FAIL", fails), ("WARN", warns), ("INFO", infos)):
        for i in items:
            print(f"[{tag}] {i}")
    print(f"\n{len(fs)} files checked: {len(fails)} FAIL, {len(warns)} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
