"""Check a finished smoke run against the pass criteria in docs/deployment/HYPERSTACK.md.

    python hyperstack/verify_smoke.py --run output/<run> [--smi-peak-mib N --total-mib N]

Exit code 0 only if there is no FAIL. Artifact and config checks run anywhere; the GPU part (reload the adapter,
score through the scorer, reject an over-long prompt, time scoring) runs when CUDA is available.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REQUIRED = ("adapter", "sentinel_config.json", "calibration.json", "metrics_validation.json",
            "interval_validation.json", "train_log.json", "train.log")
FROZEN = {"lora_r": 64, "lora_alpha": 128, "max_length": 1024, "batch_size": 16, "lr": 2e-4, "reason_weight": 0.0,
          "genuine_per_fraud": 20}
VALIDATION_ROWS_REAL = 14061


def _check(results: List[Tuple[str, str, str]], level: str, name: str, ok: bool, detail: str = "") -> None:
    results.append(("PASS" if ok else level, name, detail))


def verify_run(run: Path, expect_method: str = "qlora", smi_peak_mib: Optional[float] = None,
               total_mib: Optional[float] = None) -> List[Tuple[str, str, str]]:
    """Artifact, config, interval-validation and memory checks. Returns (status, name, detail) tuples."""
    r: List[Tuple[str, str, str]] = []
    run = Path(run)
    for name in REQUIRED:
        _check(r, "FAIL", f"artifact {name}", (run / name).exists())
    _check(r, "FAIL", "no holdout files", not (run / "metrics_holdout.json").exists()
           and not (run / "holdout_lock.json").exists())
    if not (run / "sentinel_config.json").exists():
        return r
    meta = json.loads((run / "sentinel_config.json").read_text())
    args = meta.get("args", {})
    _check(r, "FAIL", f"method is {expect_method}", meta.get("method") == expect_method, str(meta.get("method")))
    _check(r, "FAIL", "reason head untrained", meta.get("reason_head_trained") is False)
    _check(r, "FAIL", "smoke run is on synthetic data, not verified-real data",
           meta.get("dataset_verified") is False and "synthetic" in str(args.get("data_dir", "")),
           str(args.get("data_dir")))
    for key, want in FROZEN.items():
        _check(r, "FAIL", f"frozen setting {key}={want}", args.get(key) == want, f"got {args.get(key)}")
    s = meta.get("sampling", {})
    _check(r, "FAIL", "exact 20:1 sampling", s.get("selection") == "exact_hash_rank"
           and s.get("genuine_kept") == 20 * s.get("fraud_kept", -1), str(s.get("genuine_kept")))
    steps, secs = args.get("max_steps", 0), meta.get("train_runtime_s")
    _check(r, "WARN", "training step time recorded", bool(steps and secs), f"{secs}s / {steps} steps = "
           f"{(secs / steps):.2f} s/step (includes the interval validations)" if steps and secs else "")
    lengths = meta.get("token_lengths", {}).get("train", {})
    _check(r, "FAIL", "longest training prompt within 1,024 tokens", 0 < lengths.get("max_tokens", 0) <= 1024,
           str(lengths))

    iv_path = run / "interval_validation.json"
    if iv_path.exists():
        iv = json.loads(iv_path.read_text())
        _check(r, "FAIL", "several validation checks ran", len(iv.get("history", [])) >= 2, str(len(iv.get("history", []))))
        _check(r, "FAIL", "best step recorded and restored", iv.get("best_step") is not None
               and iv.get("restored_step") == iv.get("best_step"), f"{iv.get('best_step')}/{iv.get('restored_step')}")
        _check(r, "FAIL", "validation metrics are finite", all(math.isfinite(h["pr_auc"]) for h in iv.get("history", [])))
    log_path = run / "train_log.json"
    if log_path.exists():
        losses = [e["loss"] for e in json.loads(log_path.read_text()) if "loss" in e]
        _check(r, "FAIL", "loss values logged and finite", bool(losses) and all(math.isfinite(x) for x in losses))
        _check(r, "WARN", "loss fell (first logged value > last)", len(losses) >= 2 and losses[-1] < losses[0],
               f"{losses[:1]} -> {losses[-1:]}")
    if (run / "train.log").exists():
        m = re.search(r"peak GPU memory ([0-9.]+) GiB", (run / "train.log").read_text(errors="ignore"))
        _check(r, "FAIL", "peak GPU memory logged", m is not None, m.group(0) if m else "")
    if smi_peak_mib and total_mib:
        _check(r, "FAIL", "VRAM margin: nvidia-smi peak within 90% of the card", smi_peak_mib <= 0.9 * total_mib,
               f"{smi_peak_mib:.0f} of {total_mib:.0f} MiB")
    return r


def verify_gpu(run: Path, expect_cuda: bool = True, n_time: int = 256) -> List[Tuple[str, str, str]]:
    """Reload the adapter, score, reject an over-long prompt, time scoring (rows per second at the run's length)."""
    import torch

    from sentinel.encoding import PromptTooLongError
    from sentinel.infer import SentinelScorer, validate_response
    from sentinel.data import load_split

    r: List[Tuple[str, str, str]] = []
    if expect_cuda:
        _check(r, "FAIL", "CUDA is available", torch.cuda.is_available())
    scorer = SentinelScorer(str(run))
    dev = next(scorer.model.parameters()).device.type
    _check(r, "FAIL" if expect_cuda else "WARN", "scorer runs on the GPU", dev == "cuda", dev)
    data_dir = Path(scorer.meta["args"]["data_dir"])
    rows = load_split("validation", data_dir, download=False, limit=n_time)
    out = scorer.score([x["prompt"] for x in rows[:2]])
    _check(r, "FAIL", "/score-style responses valid (six keys)", all(validate_response(o) for o in out))
    _check(r, "FAIL", "no reason codes (reason head untrained)", all(o["reason_codes"] == [] for o in out))
    try:
        scorer.score(["word " * 3000])
        _check(r, "FAIL", "over-long prompt rejected", False, "scored instead")
    except PromptTooLongError:
        _check(r, "FAIL", "over-long prompt rejected", True)
    t0 = time.perf_counter()
    scorer.score([x["prompt"] for x in rows])
    rps = len(rows) / (time.perf_counter() - t0)
    est = VALIDATION_ROWS_REAL / rps
    _check(r, "WARN", "scoring speed recorded", rps > 0,
           f"{rps:.1f} rows/s -> one 14,061-row validation check ~ {est/60:.1f} min; 9 checks ~ {9*est/60:.0f} min")
    return r


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--method", default="qlora")
    p.add_argument("--smi-peak-mib", type=float)
    p.add_argument("--total-mib", type=float)
    p.add_argument("--no-gpu", action="store_true", help="skip the GPU reload/scoring part")
    a = p.parse_args(argv)
    results = verify_run(Path(a.run), a.method, a.smi_peak_mib, a.total_mib)
    if not a.no_gpu:
        results += verify_gpu(Path(a.run))
    for status, name, detail in results:
        print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    fails = sum(1 for s, _, _ in results if s == "FAIL")
    print(f"\n{'SMOKE PASSED' if not fails else 'SMOKE FAILED'}: {len(results)} checks, {fails} FAIL, "
          f"{sum(1 for s, _, _ in results if s == 'WARN')} WARN")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
