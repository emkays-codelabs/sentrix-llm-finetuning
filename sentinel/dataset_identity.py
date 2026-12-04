"""Dataset identity check: the files on disk must be exactly the approved dataset (stdlib only).

    python -m sentinel.dataset_identity verify [--data-dir supabase_db_kit/data/training/sft]

Checks, for train and validation only: dataset id and version in the manifest, the exact file set per split,
byte size and SHA-256 per file, and the row count per split. The holdout is never opened: asking for it raises
HoldoutAccessError, and its manifest entries are ignored.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

from sentinel.protocol import (DATASET_ID, DATASET_VERSION, EXPECTED_ROWS, MANIFEST_PATH, MANIFEST_PREFIX,
                               ORDINARY_SPLITS, guard_split)


class DatasetIdentityError(RuntimeError):
    """The dataset on disk is not the approved one (wrong id, version, file set, hash or row count)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_rows(path: Path) -> int:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def verify_dataset(data_dir: Path, manifest_path: Path = Path(MANIFEST_PATH), dataset_id: str = DATASET_ID,
                   version: str = DATASET_VERSION, splits: Iterable[str] = ORDINARY_SPLITS,
                   expected_rows: Optional[Dict[str, int]] = EXPECTED_ROWS, prefix: str = MANIFEST_PREFIX) -> Dict:
    """Return an identity record, or raise DatasetIdentityError listing every problem found."""
    splits = tuple(splits)
    for s in splits:
        guard_split(s)                                      # the holdout is refused before any file is touched
    manifest_path, data_dir = Path(manifest_path), Path(data_dir)
    if not manifest_path.exists():
        raise DatasetIdentityError(f"manifest not found: {manifest_path} (the approved manifest is required)")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    problems = []
    if manifest.get("dataset_id") != dataset_id:
        problems.append(f"dataset id is {manifest.get('dataset_id')!r}, expected {dataset_id!r}")
    if manifest.get("version") != version:
        problems.append(f"dataset version is {manifest.get('version')!r}, expected {version!r}")

    record_splits = {}
    for split in splits:
        want = {Path(f["path"]).name: f for f in manifest.get("files", []) if f["path"].startswith(f"{prefix}/{split}/")}
        folder = data_dir / split
        have = {p.name: p for p in sorted(folder.glob("*.jsonl.gz"))} if folder.exists() else {}
        if not want:
            problems.append(f"{split}: no files listed in the manifest under {prefix}/{split}/")
        if set(want) - set(have):
            problems.append(f"{split}: missing files {sorted(set(want) - set(have))}")
        if set(have) - set(want):
            problems.append(f"{split}: unexpected files {sorted(set(have) - set(want))}")
        rows, size, digests = 0, 0, []
        for name in sorted(set(want) & set(have)):
            path = have[name]
            if path.stat().st_size != want[name]["bytes"]:
                problems.append(f"{split}/{name}: size {path.stat().st_size} != manifest {want[name]['bytes']}")
                continue
            digest = sha256_file(path)
            if digest != want[name]["sha256"]:
                problems.append(f"{split}/{name}: SHA-256 differs from the manifest")
                continue
            digests.append(digest)
            size += path.stat().st_size
            rows += _count_rows(path)
        if expected_rows and split in expected_rows and rows != expected_rows[split] and not problems:
            problems.append(f"{split}: {rows} rows, expected {expected_rows[split]}")
        record_splits[split] = {"files": len(want), "rows": rows, "bytes": size,
                                "files_sha256": hashlib.sha256("".join(digests).encode()).hexdigest()}
    if problems:
        raise DatasetIdentityError("dataset identity check failed:\n  " + "\n  ".join(problems))
    return {"dataset_id": dataset_id, "dataset_version": version, "manifest_path": str(manifest_path),
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "splits": record_splits,
            "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Verify train + validation against the approved manifest (never the holdout)")
    p.add_argument("command", choices=["verify"])
    p.add_argument("--data-dir", default="supabase_db_kit/data/training/sft")
    p.add_argument("--manifest", default=MANIFEST_PATH)
    a = p.parse_args(argv)
    try:
        rec = verify_dataset(Path(a.data_dir), Path(a.manifest))
    except DatasetIdentityError as exc:
        print(exc)
        return 1
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
