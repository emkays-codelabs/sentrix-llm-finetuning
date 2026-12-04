"""Label maturity and exact 20:1 hash-ranked sampling with inverse weights (stdlib only; shared by both models).

Every mature fraud row is kept. Genuine rows are ranked by SHA-256 of "seed:transaction_id" and the
genuine_per_fraud * n_fraud rows with the LOWEST hash are kept, so the ratio is exactly 20:1 and the choice does not
depend on input order. Fraud rows weigh 1.0 and each kept genuine row weighs (all eligible genuine) / (kept genuine),
so weighted totals recover the natural class balance and no second class weight is needed (XGBoost
scale_pos_weight stays 1.0). If there are fewer genuine rows than requested, all are kept with weight 1.0.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from sentinel.protocol import GENUINE_PER_FRAUD, SAMPLING_SEED, WEIGHTING


def _parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def mature_rows(rows: List[dict], cutoff: Optional[str]) -> Tuple[List[dict], Dict]:
    """Keep rows whose label was available by `cutoff` (a date or ISO time, UTC). cutoff None disables the filter.

    A row without `label_available_at` is an error, never silently kept: its label maturity is unknown.
    """
    if cutoff is None:
        return list(rows), {"cutoff": None, "rows_before": len(rows), "rows_mature": len(rows)}
    limit = _parse_time(cutoff)
    kept = []
    for r in rows:
        stamp = r.get("label_available_at")
        if not stamp:
            raise ValueError(f"row {r.get('transaction_id')} has no label_available_at; label maturity is unknown")
        if _parse_time(stamp) <= limit:
            kept.append(r)
    return kept, {"cutoff": cutoff, "rows_before": len(rows), "rows_mature": len(kept)}


def _rank_key(seed: int, transaction_id: str) -> Tuple[int, str]:
    """Sort key: the 256-bit SHA-256 of 'seed:transaction_id' as an integer (ties broken by the id itself)."""
    return int(hashlib.sha256(f"{seed}:{transaction_id}".encode()).hexdigest(), 16), transaction_id


def sample_training_rows(rows: List[dict], genuine_per_fraud: int = GENUINE_PER_FRAUD,
                         seed: int = SAMPLING_SEED) -> Tuple[List[dict], Dict]:
    """Return (kept rows, each with a `weight`, and a sampling record). The input rows are not modified.

    Kept rows come back in the input order. genuine_per_fraud <= 0 keeps every row with weight 1.0.
    """
    fraud = [r for r in rows if r["fraud_label"] == 1]
    genuine = [r for r in rows if r["fraud_label"] == 0]
    if not fraud:
        raise ValueError("no fraud rows in the mature training population; cannot sample")
    ids = [str(r["transaction_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate transaction_id in the training rows; the hash ranking needs unique ids")
    want = len(genuine) if genuine_per_fraud <= 0 else min(len(genuine), genuine_per_fraud * len(fraud))
    ranked = sorted(genuine, key=lambda r: _rank_key(seed, str(r["transaction_id"])))
    chosen = {str(r["transaction_id"]) for r in ranked[:want]}
    genuine_weight = len(genuine) / want if want else 1.0
    kept = [{**r, "weight": 1.0 if r["fraud_label"] == 1 else genuine_weight}
            for r in rows if r["fraud_label"] == 1 or str(r["transaction_id"]) in chosen]
    info = {"weighting": WEIGHTING, "selection": "exact_hash_rank", "genuine_per_fraud_target": genuine_per_fraud,
            "seed": seed, "rows_before": len(rows), "fraud_before": len(fraud), "genuine_before": len(genuine),
            "rows_kept": len(kept), "fraud_kept": len(fraud), "genuine_kept": want,
            "genuine_keep_fraction": want / len(genuine) if genuine else 1.0, "genuine_weight": genuine_weight,
            "fraud_weight": 1.0, "weight_sum": float(sum(r["weight"] for r in kept))}
    return kept, info
