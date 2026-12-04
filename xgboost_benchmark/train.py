"""Train the XGBoost benchmark on the same splits / rules as the LLM.

    python train.py                       # from inside xgboost_benchmark/
    python train.py --device cuda         # GPU (Hyperstack)

Same protocol as sentinel.train (sentinel/protocol.py): dataset identity verified, labels mature at the cutoff,
  genuine rows hash-sampled to 20 per fraud with inverse sampling weights (scale_pos_weight fixed at 1.0, so the
  sampling correction is applied once), same seed. Validation is unweighted.
  train on `train`, early-stop + Platt-calibrate + pick thresholds on `validation`
  (REVIEW: recall >= 0.85, BLOCK: precision >= 0.70). The holdout is NOT read unless the explicit final
  evaluation is requested (--final --confirm-final-holdout), and then only once per output folder.
Writes a NEW folder: model.json, meta.json, metrics_validation.json (never overwrites an existing model).
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root: stdlib-only sentinel modules (dev machine)

from data import load_split  # noqa: E402
from features import FEATURES, parse_prompt, to_frame  # noqa: E402
from metrics import apply_platt, calibrate_and_pick_thresholds, classification_metrics  # noqa: E402
from sentinel.dataset_identity import verify_dataset  # noqa: E402
from sentinel.protocol import (GENUINE_PER_FRAUD, LABEL_CUTOFF, MANIFEST_PATH, SAMPLING_SEED,  # noqa: E402
                               SCALE_POS_WEIGHT)
from sentinel.sampling import mature_rows, sample_training_rows  # noqa: E402

logger = logging.getLogger("xgb.train")
ART = Path(__file__).resolve().parent / "artifacts"


def frame(rows):
    return to_frame([parse_prompt(r["prompt"]) for r in rows]), np.array([r["fraud_label"] for r in rows])


def main(argv=None):
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Train the SENTINEL XGBoost benchmark")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out", default=str(ART))
    p.add_argument("--device", default="cpu", help="cpu | cuda")
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--eta", type=float, default=0.03)
    p.add_argument("--rounds", type=int, default=3000)
    p.add_argument("--early-stop", type=int, default=200)
    p.add_argument("--scale-pos-weight", type=float, default=SCALE_POS_WEIGHT,
                   help="must stay 1.0: the inverse sampling weights already correct the class balance")
    p.add_argument("--genuine-per-fraud", type=int, default=GENUINE_PER_FRAUD)
    p.add_argument("--label-cutoff", default=LABEL_CUTOFF, help="UTC date; 'none' disables the maturity filter")
    p.add_argument("--manifest", default=MANIFEST_PATH)
    p.add_argument("--skip-dataset-verification", action="store_true", help="synthetic tests only")
    p.add_argument("--target-recall", type=float, default=0.85)
    p.add_argument("--target-precision", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=SAMPLING_SEED)
    p.add_argument("--final", action="store_true", help="also score the holdout, once (needs --confirm-final-holdout)")
    p.add_argument("--confirm-final-holdout", action="store_true")
    a = p.parse_args(argv)

    import xgboost as xgb

    if a.final and not a.confirm_final_holdout:
        raise PermissionError("the final holdout evaluation needs --confirm-final-holdout (it can be run only once)")
    if a.scale_pos_weight != SCALE_POS_WEIGHT:
        raise ValueError("scale_pos_weight must be 1.0 under inverse sampling weights (a second weight double-counts)")
    out = Path(a.out)
    if (out / "model.json").exists():
        raise FileExistsError(f"{out} already holds a model: baseline artifacts are never overwritten; use a new --out")
    out.mkdir(parents=True, exist_ok=True)
    dd = Path(a.data_dir) if a.data_dir else None
    from data import default_data_dir

    for split in ("train", "validation"):                  # downloads train + validation if missing (never the holdout)
        load_split(split, dd, limit=1)
    identity = ({"verified": False} if a.skip_dataset_verification
                else {"verified": True, **verify_dataset(dd or default_data_dir(), Path(a.manifest))})
    cutoff = None if str(a.label_cutoff).lower() == "none" else a.label_cutoff
    mature, maturity = mature_rows(load_split("train", dd), cutoff)
    train_rows, sampling = sample_training_rows(mature, a.genuine_per_fraud, a.seed)
    Xtr, ytr = frame(train_rows)
    wtr = np.array([r["weight"] for r in train_rows])
    Xva, yva = frame(load_split("validation", dd))
    logger.info("Maturity: %s | sampling: %s", maturity, sampling)

    spw = SCALE_POS_WEIGHT
    params = {"objective": "binary:logistic", "eval_metric": ["aucpr", "logloss"],
              "tree_method": "hist", "device": a.device, "max_depth": a.max_depth, "eta": a.eta,
              "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "lambda": 1.0,
              "scale_pos_weight": spw, "max_cat_to_onehot": 16, "seed": a.seed}
    dtr = xgb.DMatrix(Xtr, ytr, weight=wtr, enable_categorical=True)
    dva = xgb.DMatrix(Xva, yva, enable_categorical=True)
    t0 = time.time()
    booster = xgb.train(params, dtr, a.rounds, evals=[(dtr, "train"), (dva, "validation")],
                        early_stopping_rounds=a.early_stop, verbose_eval=200)
    train_s = time.time() - t0
    best = booster.best_iteration
    logger.info("Trained in %.1fs, best_iteration=%d", train_s, best)

    def margins(X):
        return booster.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True,
                               iteration_range=(0, best + 1))

    cal = calibrate_and_pick_thresholds(margins(Xva), yva, a.target_recall, a.target_precision)

    def report(split, X, y):
        probs = apply_platt(margins(X), cal)
        res = {"split": split, "calibrated": classification_metrics(
            probs, y, cal["review_threshold"], cal["block_threshold"])}
        (out / f"metrics_{split}.json").write_text(json.dumps(res, indent=2))
        m = res["calibrated"]
        logger.info("%s: PR-AUC=%.4f ROC-AUC=%.4f review=%s block=%s", split, m["pr_auc"], m["roc_auc"],
                    {k: round(v, 3) for k, v in m["at_review"].items()}, {k: round(v, 3) for k, v in m["at_block"].items()})

    report("validation", Xva, yva)
    if a.final:
        # The one path that reads the holdout: thresholds are already frozen from validation, the lock is written first.
        lock = out / "holdout_lock.json"
        lock.write_text(json.dumps({"status": "started", "calibration": cal}, indent=2))
        Xho, yho = frame(load_split("holdout", dd, allow_holdout=True))
        report("holdout", Xho, yho)
        lock.write_text(json.dumps({"status": "finished", "calibration": cal, "rows": int(len(yho))}, indent=2))

    gain = booster.get_score(importance_type="total_gain")
    tot = sum(gain.values()) or 1.0
    booster.save_model(out / "model.json")
    meta = {"kind": "xgboost", "features": FEATURES, "best_iteration": best, "params": params,
            "calibration": cal, "train_rows": int(len(ytr)), "train_fraud": int(ytr.sum()),
            "dataset_verified": identity["verified"], "dataset_identity": identity, "label_maturity": maturity,
            "sampling": sampling, "weighting": "inverse_sampling", "seed": a.seed,
            "train_runtime_s": round(train_s, 1), "host": socket.gethostname(), "xgboost": xgb.__version__,
            "feature_importance": dict(sorted(((k, v / tot) for k, v in gain.items()), key=lambda kv: -kv[1]))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    logger.info("Artifacts in %s", out)


if __name__ == "__main__":
    main()
