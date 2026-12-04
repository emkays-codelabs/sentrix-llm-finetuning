"""Synthetic fmt-v1 splits for the GPU smoke test. NOT real data: no Supabase, no real transactions, no holdout.

    python hyperstack/make_synthetic_data.py --out data/synthetic [--target-tokens 1000]

Writes train/ and validation/ only (rows `SYN_*`, 4% fraud, so 20 genuine per fraud is reachable). Prompts are padded with a long [HIST] section to about
--target-tokens tokens (hard cap --max-tokens, 1,024) so the smoke run stresses GPU memory at the frozen sequence
length; real prompts are much shorter (a 4,000-row sample peaked at 534 tokens). Refuses to write into data/sft.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentinel.infer import build_prompt  # noqa: E402
from sentinel.protocol import MAX_LENGTH  # noqa: E402

SPLITS = ("train", "validation")          # the holdout is never generated
CITIES = ("Pune", "Delhi", "Mumbai", "Chennai", "Kolkata", "Jaipur")
MCCS = ("grocery", "electronics", "food", "fuel", "travel", "gaming")
STAMP = "2025-06-01T00:00:00+00:00"


def _history(rng: random.Random, n: int) -> str:
    return " | ".join(f"-{rng.randint(1, 60)}d:{rng.choice(('UPI', 'card', 'wallet'))} {rng.uniform(20, 3000):.1f} "
                      f"{rng.choice(MCCS)} {rng.choice(CITIES)}" for _ in range(n))


def _txn(split: str, i: int, fraud: int, rng: random.Random) -> Dict:
    return {"transaction_id": f"SYN_{split}_{i:07d}", "amount": rng.uniform(20000, 90000) if fraud else rng.uniform(50, 3000),
            "mcc": "electronics" if fraud else rng.choice(MCCS), "hour": 3 if fraud else rng.randint(9, 20),
            "new_device": bool(fraud), "fails_24h": 4 if fraud else 0, "city": "Pune",
            "merchant_city": "Delhi" if fraud else "Pune"}


def _prompt(txn: Dict, entries: int, rng: random.Random) -> str:
    return build_prompt(txn).replace("[HIST] none observed", f"[HIST] {_history(rng, entries)}")


def _fit(tok, txn: Dict, seed: int, target: int, cap: int) -> str:
    """Add history entries until the prompt reaches `target` tokens without passing `cap`."""
    n = lambda e: len(tok(_prompt(txn, e, random.Random(seed)), truncation=False)["input_ids"])  # noqa: E731
    entries, step = 10, 32
    while n(entries) < target:
        entries += step
    while n(entries) > cap:
        entries -= 1
    return _prompt(txn, entries, random.Random(seed))


def generate(out: Path, tok, train_rows: int = 3000, validation_rows: int = 1000, seed: int = 42,
             target_tokens: int = 1000, max_tokens: int = MAX_LENGTH, fraud_every: int = 25) -> Dict:
    out = Path(out)
    if "sft" in {p.lower() for p in out.parts}:
        raise ValueError(f"refusing to write synthetic data into {out}: real SFT data lives in data/sft")
    if target_tokens > max_tokens:
        raise ValueError("target_tokens must not exceed max_tokens")
    summary: Dict = {}
    for split, n in zip(SPLITS, (train_rows, validation_rows)):
        rng = random.Random(f"{seed}:{split}")
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        lengths = []
        with gzip.open(d / "part-00001.jsonl.gz", "wt", encoding="utf-8") as fh:
            for i in range(n):
                fraud = int(i % fraud_every == 0)
                txn = _txn(split, i, fraud, rng)
                prompt = _fit(tok, txn, rng.randint(0, 10**9), target_tokens, max_tokens) if target_tokens else build_prompt(txn)
                lengths.append(len(tok(prompt, truncation=False)["input_ids"]))
                fh.write(json.dumps({
                    "transaction_id": txn["transaction_id"], "example_id": txn["transaction_id"], "prompt": prompt,
                    "fraud_label": fraud, "reason_targets": ["R01_NEW_DEVICE", "R03_ODD_HOUR"] if fraud else [],
                    "eligible_at_next_split_start": True, "label_available_at": STAMP}) + "\n")
        summary[split] = {"rows": n, "fraud": sum(1 for i in range(n) if i % fraud_every == 0),
                          "tokens_min": min(lengths, default=0), "tokens_median": int(statistics.median(lengths or [0])),
                          "tokens_max": max(lengths, default=0)}
    (out / "SYNTHETIC_DATA.txt").write_text("Synthetic smoke-test data (generated). Not real transactions.\n")
    return summary


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description="Generate synthetic train/validation splits for the GPU smoke test")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--train-rows", type=int, default=3000)
    p.add_argument("--validation-rows", type=int, default=1000)
    p.add_argument("--target-tokens", type=int, default=1000)
    p.add_argument("--max-tokens", type=int, default=MAX_LENGTH)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    from sentinel.model import load_tokenizer

    print(json.dumps(generate(Path(a.out), load_tokenizer(a.tokenizer), a.train_rows, a.validation_rows, a.seed,
                              a.target_tokens, a.max_tokens), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
