"""Pre-commit safety check for this repository (standard library only).

    python check_repo_safety.py

Checks what would be committed (tracked files plus untracked files that .gitignore does not hide; the whole working
tree when git is not initialised): no credentials, keys, real data, manifests, holdout reports, outputs or weights, no
credential-like text, LF endings and valid syntax for shell scripts, and that .gitignore / .gitattributes keep the rules.
Exit code 1 on any FAIL.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent
FORBIDDEN_DIRS = {".env", "secrets", "sentinel_data", "supabase_db_kit", "data", "output", "checkpoints", "adapter",
                  ".venv", "__pycache__", ".pytest_cache", ".claude"}
FORBIDDEN_NAMES = {".env", "manifest.json", "metrics_holdout.json", "holdout_lock.json"}
FORBIDDEN_SUFFIXES = (".ppk", ".pem", ".key", ".jsonl", ".gz", ".parquet", ".csv", ".safetensors", ".bin", ".pt", ".pth",
                      ".ckpt", ".npz")
FORBIDDEN_PREFIXES = ("id_rsa", "id_ed25519", "id_ecdsa", ".env.")
ALLOWED = {".env.example"}
HOLDOUT_NAME_ALLOWED = {"tests/test_holdout_isolation.py", "xgboost_benchmark/tests/test_holdout_isolation.py",
                        "ui/tests/test_dashboard_holdout.py"}      # tests that prove the holdout cannot be read
MAX_BYTES = 8 * 1024 * 1024
SECRET_PATTERNS = [
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key block"),
    (r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}", "JWT-like token"),
    (r"\bhf_[A-Za-z0-9]{30,}", "Hugging Face token"),
    (r"\bgh[pousr]_[A-Za-z0-9]{30,}", "GitHub token"),
    (r"\bsk-[A-Za-z0-9]{20,}", "API key"),
    (r"\bAKIA[0-9A-Z]{16}\b", "AWS access key"),
    (r"https://[a-z0-9]{15,}\.supabase\.co", "Supabase project URL"),
    (r"(?im)^\s*(SUPABASE_KEY|SUPABASE_URL|HF_TOKEN|SENTINEL_API_KEY)\s*=\s*(?!(https?://)?YOUR[-_])[A-Za-z0-9][^\s$\"']{11,}", "credential assignment"),   # YOUR-... placeholders are fine
    (r"[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+\\", "local Windows user path"),
    (r"[A-Za-z0-9._%+-]+@gmail\.com", "personal e-mail address"),
]
REQUIRED_IGNORE = [".env", "secrets/", "*.ppk", "*.pem", "sentinel_data/", "output/", "supabase_db_kit/", "*.jsonl.gz",
                   "metrics_holdout.json", "manifest.json", ".venv/"]
REQUIRED_ATTR = ["*.sh text eol=lf", "*.py text eol=lf"]
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".ini", ".yml", ".yaml", ".json", ".toml", ".ps1", ".example", ".cfg"}
Result = Tuple[str, str, str]


def candidates() -> List[str]:
    git = shutil.which("git")
    if git and (ROOT / ".git").exists():
        out = subprocess.run([git, "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        return sorted(set(p for p in out.splitlines() if p and (ROOT / p).is_file()))
    skip = {".git"}
    return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                  if p.is_file() and not (set(p.relative_to(ROOT).parts) & skip))


def add(r: List[Result], name: str, bad: List[str], level: str = "FAIL") -> None:
    r.append(("PASS" if not bad else level, name, "; ".join(bad[:6])))


def check() -> List[Result]:
    r: List[Result] = []
    files = candidates()
    bad_names = []
    for p in files:
        parts, name = Path(p).parts, Path(p).name
        if name in ALLOWED:
            continue
        if (set(parts[:-1]) & FORBIDDEN_DIRS or name in FORBIDDEN_NAMES or name.endswith(FORBIDDEN_SUFFIXES)
                or name.startswith(FORBIDDEN_PREFIXES) or ("holdout" in p.lower() and p not in HOLDOUT_NAME_ALLOWED)):
            bad_names.append(p)
    add(r, "no credentials, keys, data, manifests, holdout reports, outputs, weights or caches", bad_names)
    add(r, f"no file over {MAX_BYTES // (1024 * 1024)} MB", [p for p in files if (ROOT / p).stat().st_size > MAX_BYTES])

    hits = []
    for p in files:
        f = ROOT / p
        if f.suffix in TEXT_SUFFIXES and f.name != Path(__file__).name:
            text = f.read_text(encoding="utf-8", errors="ignore")
            hits += [f"{p}: {label}" for pattern, label in SECRET_PATTERNS if re.search(pattern, text)]
    add(r, "no credential-like or personal text", hits)

    shells = [p for p in files if p.endswith(".sh")]
    add(r, "shell scripts use LF endings", [p for p in shells if b"\r" in (ROOT / p).read_bytes()])
    bash = shutil.which("bash")
    if bash:
        add(r, "shell scripts pass bash -n",
            [p for p in shells if subprocess.run([bash, "-n", p], cwd=ROOT, capture_output=True).returncode != 0])
    else:
        r.append(("WARN", "shell scripts pass bash -n", "bash not available"))

    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").is_file() else ""
    add(r, ".gitignore keeps the required entries", [e for e in REQUIRED_IGNORE if e not in ignore])
    attr = (ROOT / ".gitattributes").read_text(encoding="utf-8") if (ROOT / ".gitattributes").is_file() else ""
    add(r, ".gitattributes keeps LF rules", [e for e in REQUIRED_ATTR if e not in attr])
    r.append(("PASS" if files else "FAIL", f"{len(files)} files would be committed", ""))
    return r


def main() -> int:
    results = check()
    for status, name, detail in results:
        print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    fails = sum(1 for s, _, _ in results if s == "FAIL")
    print(f"\n{'SAFE TO COMMIT' if not fails else 'NOT SAFE'}: {len(results)} checks, {fails} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
