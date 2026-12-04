"""XGBoost trainer follows the shared protocol (same sampling, maturity, weights); synthetic data only."""

import json
import sys
from pathlib import Path

import pytest
from test_xgb import _write_split, trained  # noqa: F401  (trained is a fixture)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

import data as xdata  # noqa: E402
import train  # noqa: E402
from sentinel.dataset_identity import DatasetIdentityError  # noqa: E402
from sentinel.sampling import mature_rows, sample_training_rows  # noqa: E402


def _data(tmp_path):
    for s, n, seed in (("train", 400, 1), ("validation", 200, 2)):
        _write_split(tmp_path / "sft" / s, n, seed)
    return tmp_path / "sft"


def _argv(sft, out, *extra):
    return ["--data-dir", str(sft), "--out", str(out), "--rounds", "20", "--early-stop", "5", *extra]


def test_meta_records_the_shared_protocol(trained):  # noqa: F811
    meta = json.loads((trained / "art" / "meta.json").read_text())
    assert meta["params"]["scale_pos_weight"] == 1.0 and meta["weighting"] == "inverse_sampling"
    assert meta["sampling"]["genuine_per_fraud_target"] == 3 and meta["seed"] == 42
    assert meta["dataset_verified"] is False                       # synthetic run: identity check skipped on purpose
    assert meta["label_maturity"]["cutoff"] == "2025-11-01"


def test_same_rows_and_weights_as_the_llm_trainer(trained):  # noqa: F811
    rows = xdata.load_split("train", trained / "sft")
    mature, _ = mature_rows(rows, "2025-11-01")
    kept, info = sample_training_rows(mature, 3, 42)
    meta = json.loads((trained / "art" / "meta.json").read_text())
    assert meta["train_rows"] == len(kept) and meta["sampling"]["weight_sum"] == pytest.approx(info["weight_sum"])
    assert meta["sampling"]["genuine_kept"] == info["genuine_kept"] == 3 * info["fraud_kept"]   # exact 3:1 in this test


def test_a_second_class_weight_is_rejected_before_anything_is_written(tmp_path):
    out = tmp_path / "art"
    with pytest.raises(ValueError, match="scale_pos_weight must be 1.0"):
        train.main(_argv(_data(tmp_path), out, "--skip-dataset-verification", "--scale-pos-weight", "4.0"))
    assert not out.exists()


def test_dataset_identity_is_checked_unless_explicitly_skipped(tmp_path):
    with pytest.raises(DatasetIdentityError, match="manifest not found"):
        train.main(_argv(_data(tmp_path), tmp_path / "art", "--manifest", str(tmp_path / "missing.json")))


def test_labels_that_are_not_mature_are_dropped(tmp_path):
    sft = _data(tmp_path)
    with pytest.raises(ValueError, match="no fraud"):               # a cutoff before every label leaves nothing
        train.main(_argv(sft, tmp_path / "art", "--skip-dataset-verification", "--label-cutoff", "2025-01-01"))
