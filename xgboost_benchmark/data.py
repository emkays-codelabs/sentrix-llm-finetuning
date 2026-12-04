"""Load the same SFT splits the LLM uses (downloads from Supabase if missing)."""

from __future__ import annotations

import gzip
import json
import logging
import os
import random
from pathlib import Path
from typing import List, Optional

import requests

logger = logging.getLogger(__name__)
# Local copy of sentinel/protocol.py: this folder ships in its own Docker image. tests/test_protocol.py keeps them equal.
SPLITS = ("train", "validation", "holdout")
ORDINARY_SPLITS = ("train", "validation")
HOLDOUT = "holdout"


class HoldoutAccessError(PermissionError):
    """Ordinary code (training, the API, the dashboard) asked for the holdout."""


def guard_split(split: str, allow_holdout: bool = False) -> str:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == HOLDOUT and not allow_holdout:
        raise HoldoutAccessError("the holdout is opened once, by the explicit final evaluation "
                                 "(train.py --final --confirm-final-holdout); ordinary code never reads it")
    return split


def default_data_dir() -> Path:
    env = os.getenv("DATA_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent
    shared = here.parent / "data" / "sft"          # repo layout: reuse the LLM's download
    return shared if shared.exists() else here / "data" / "sft"


def download_split(split: str, data_dir: Path, allow_holdout: bool = False) -> None:
    guard_split(split, allow_holdout)
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_KEY", "")
    bucket = os.getenv("SUPABASE_BUCKET", "sentinel-data")
    if not url or not key:
        raise RuntimeError(f"No data in {data_dir}/{split} and SUPABASE_URL/SUPABASE_KEY not set")
    h = {"apikey": key, "Authorization": f"Bearer {key}"}
    prefix = f"training/sft/{split}/"
    r = requests.post(f"{url}/storage/v1/object/list/{bucket}", headers={**h, "Content-Type": "application/json"},
                      json={"prefix": prefix, "limit": 1000}, timeout=60)
    r.raise_for_status()
    out = data_dir / split
    out.mkdir(parents=True, exist_ok=True)
    for o in r.json():
        if not o["name"].endswith(".jsonl.gz"):
            continue
        dest = out / o["name"]
        if dest.exists() and dest.stat().st_size:
            continue
        logger.info("Downloading %s%s", prefix, o["name"])
        with requests.get(f"{url}/storage/v1/object/authenticated/{bucket}/{prefix}{o['name']}",
                          headers=h, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)


def load_split(split: str, data_dir: Optional[Path] = None, limit: Optional[int] = None,
               allow_holdout: bool = False) -> List[dict]:
    guard_split(split, allow_holdout)
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    if not any((data_dir / split).glob("*.jsonl.gz")):
        download_split(split, data_dir, allow_holdout)
    rows: List[dict] = []
    for fp in sorted((data_dir / split).glob("*.jsonl.gz")):
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows.append({"transaction_id": r.get("transaction_id") or r.get("example_id"),
                                 "prompt": r["prompt"], "fraud_label": int(r["fraud_label"]),
                                 "reasons": list(r.get("reason_targets") or []),
                                 "label_available_at": r.get("label_available_at")})
                    if limit and len(rows) >= limit:
                        return rows
    logger.info("Loaded %s: %d rows, %d fraud", split, len(rows), sum(r["fraud_label"] for r in rows))
    return rows


def stratified_sample(rows: List[dict], n: int, seed: int = 42) -> List[dict]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    fraud = [r for r in rows if r["fraud_label"] == 1]
    genuine = [r for r in rows if r["fraud_label"] == 0]
    return fraud + rng.sample(genuine, max(0, min(len(genuine), n - len(fraud))))
