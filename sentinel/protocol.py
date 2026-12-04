"""Single source of truth for the SENTRIX training protocol (stdlib only, safe to import anywhere).

Both models (SENTRIX-LM and the XGBoost baseline) must train and be compared under these values.
`xgboost_benchmark/` ships in its own Docker image and cannot import this package, so it keeps local copies of
the shared constants; tests/test_protocol.py fails if the two ever differ.

Approved decisions (2026-12-04): 20:1 deterministic genuine-to-fraud sampling with inverse sampling weights,
no second class weight, label-maturity cutoff 2025-11-01, holdout only through an explicit final evaluation.
"""

from __future__ import annotations

# ---- dataset (the first experiment uses the 100K dataset; the 1M dataset is a separate experiment)
DATASET_ID = "sentinel-4f2d39e4323dd482"
DATASET_VERSION = "1.0.0"

# Expected SFT rows per split (the manifest lists files and hashes but not row counts); verified for train and validation only.
EXPECTED_ROWS = {"train": 72050, "validation": 14061, "holdout": 13889}
MANIFEST_PATH = "supabase_db_kit/data/manifest.json"
MANIFEST_PREFIX = "training/sft"     # where the SFT splits sit inside the manifest's file list

# ---- splits: ordinary code may read these two; the holdout needs the explicit final-evaluation pathway
SPLITS = ("train", "validation", "holdout")
ORDINARY_SPLITS = ("train", "validation")
HOLDOUT = "holdout"

# ---- label maturity: a label counts only if label_available_at <= cutoff (60-day maturation)
LABEL_CUTOFF = "2025-11-01"          # tuning runs
FINAL_LABEL_CUTOFF = "2026-01-01"    # the final run

# ---- sampling and weighting (shared by both models)
GENUINE_PER_FRAUD = 20               # keep every fraud row, keep exactly 20 genuine per fraud (lowest SHA-256 hash)
SAMPLING_SEED = 42
WEIGHTING = "inverse_sampling"       # genuine weight = eligible genuine / kept genuine; fraud weight 1.0
SCALE_POS_WEIGHT = 1.0               # no second class weight on top of the inverse sampling weights

# ---- SENTRIX-LM frozen configuration (the defaults of sentinel/train.py)
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
BASE_REVISION = None                 # PENDING APPROVAL: the immutable commit SHA has not been looked up
QUANTIZATION = "nf4"                 # QLoRA: 4-bit NF4 with double quantization
LORA_R = 64
LORA_ALPHA = 128
MAX_LENGTH = 1024
EPOCHS = 2
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
REASON_WEIGHT = 0.0                  # reason codes are not trained in the first experiment
VALIDATION_EVERY_STEPS = 100
EARLY_STOP_PATIENCE = 3
EARLY_STOP_MIN_DELTA = 0.001


class HoldoutAccessError(PermissionError):
    """Raised when ordinary code (training, validation, serving, the dashboard) asks for the holdout."""


def guard_split(split: str, allow_holdout: bool = False) -> str:
    """Return `split` if ordinary code may read it, else raise. Only the final evaluation passes allow_holdout=True."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == HOLDOUT and not allow_holdout:
        raise HoldoutAccessError(
            "the holdout is opened once, by the explicit final evaluation "
            "(python -m sentinel.evaluate --final --confirm-final-holdout); ordinary code never reads it")
    return split
