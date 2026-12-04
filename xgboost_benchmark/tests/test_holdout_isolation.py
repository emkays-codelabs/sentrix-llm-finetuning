"""XGBoost baseline: ordinary training and the API can never read the holdout; artifacts are never overwritten.

Synthetic data only. The historical xgboost_benchmark/artifacts/ folder is only checked for existence, never opened.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest
from test_xgb import _write_split, trained  # noqa: F401  (trained is a fixture)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

import data as xdata  # noqa: E402
import train  # noqa: E402

MARKER = 424242.4242


def _splits(root: Path, with_holdout: bool):
    names = (("train", 400, 1), ("validation", 200, 2)) + ((("holdout", 200, 3),) if with_holdout else ())
    for s, n, seed in names:
        _write_split(root / s, n, seed)
    return root


def _args(sft, out, *extra):
    return ["--data-dir", str(sft), "--out", str(out), "--rounds", "30", "--early-stop", "5",
            "--genuine-per-fraud", "3", "--skip-dataset-verification", *extra]


def test_training_never_needs_the_holdout(tmp_path):
    sft = _splits(tmp_path / "sft", with_holdout=False)               # no holdout folder at all
    out = tmp_path / "art"
    train.main(_args(sft, out))
    assert (out / "model.json").exists() and not (out / "metrics_holdout.json").exists()
    assert not (out / "holdout_lock.json").exists()


def test_final_evaluation_needs_explicit_confirmation(tmp_path):
    sft = _splits(tmp_path / "sft", with_holdout=True)
    with pytest.raises(PermissionError, match="confirm-final-holdout"):
        train.main(_args(sft, tmp_path / "art", "--final"))
    assert not (tmp_path / "art").exists()                             # refused before anything was written


def test_final_evaluation_scores_the_holdout_once_with_a_lock(tmp_path):
    sft = _splits(tmp_path / "sft", with_holdout=True)
    out = tmp_path / "art"
    train.main(_args(sft, out, "--final", "--confirm-final-holdout"))
    assert json.loads((out / "metrics_holdout.json").read_text())["calibrated"]["rows"] == 200
    assert json.loads((out / "holdout_lock.json").read_text())["status"] == "finished"
    with pytest.raises(FileExistsError):                               # a second final run into the same folder
        train.main(_args(sft, out, "--final", "--confirm-final-holdout"))


def test_an_existing_model_folder_is_never_overwritten(tmp_path):
    sft = _splits(tmp_path / "sft", with_holdout=False)
    out = tmp_path / "art"
    train.main(_args(sft, out))
    before = (out / "model.json").read_bytes()
    with pytest.raises(FileExistsError, match="never overwritten"):
        train.main(_args(sft, out))
    assert (out / "model.json").read_bytes() == before


def test_the_historical_baseline_folder_is_protected():
    assert (ROOT / "artifacts" / "model.json").exists()                # present, and training refuses to touch it
    with pytest.raises(FileExistsError):
        train.main(["--data-dir", "does-not-matter", "--out", str(ROOT / "artifacts")])


def test_the_data_layer_refuses_the_holdout(tmp_path):
    sft = _splits(tmp_path / "sft", with_holdout=True)
    with pytest.raises(xdata.HoldoutAccessError):
        xdata.load_split("holdout", sft)
    assert len(xdata.load_split("holdout", sft, allow_holdout=True)) == 200


def _client(trained, monkeypatch, tmp_path, poison=True):
    art = tmp_path / "art"
    shutil.copytree(trained / "art", art)
    if poison:                                                         # a holdout metrics file the API must never read
        (art / "metrics_holdout.json").write_text(json.dumps({"calibrated": {"pr_auc": MARKER}}))
    monkeypatch.setenv("XGB_ARTIFACTS", str(art))
    monkeypatch.setenv("XGB_API_KEY", "k")
    monkeypatch.setenv("DATA_DIR", str(trained / "sft"))
    from fastapi.testclient import TestClient

    import server
    server._state.clear()
    return TestClient(server.app), {"X-API-Key": "k"}, server


def test_samples_default_to_validation(trained, monkeypatch, tmp_path):
    c, H, _ = _client(trained, monkeypatch, tmp_path)
    s = c.get("/samples?n=20", headers=H).json()
    assert s["split"] == "validation" and all(r["transaction_id"].startswith("TX_2_") for r in s["rows"])
    t = c.get("/samples?split=train&n=10", headers=H).json()
    assert all(r["transaction_id"].startswith("TX_1_") for r in t["rows"])


def test_samples_refuse_the_holdout_and_unknown_splits(trained, monkeypatch, tmp_path):
    c, H, _ = _client(trained, monkeypatch, tmp_path)
    r = c.get("/samples?split=holdout", headers=H)
    assert r.status_code == 403 and "TX_3_" not in r.text
    assert c.get("/samples?split=test", headers=H).status_code == 422


def test_server_row_loader_refuses_the_holdout(trained, monkeypatch, tmp_path):
    _, _, server = _client(trained, monkeypatch, tmp_path)
    with pytest.raises(xdata.HoldoutAccessError):
        server._split_rows("holdout")


def test_stats_never_serves_the_poisoned_holdout_metrics(trained, monkeypatch, tmp_path):
    c, H, _ = _client(trained, monkeypatch, tmp_path)
    st = c.get("/stats", headers=H).json()
    assert set(st["metrics"]) == {"validation"} and str(MARKER) not in json.dumps(st)
    assert "validation only" in st["metrics_scope"]


def test_local_protocol_copy_matches_sentinel_protocol():
    from sentinel import protocol
    assert xdata.SPLITS == protocol.SPLITS and xdata.ORDINARY_SPLITS == protocol.ORDINARY_SPLITS
    assert xdata.HOLDOUT == protocol.HOLDOUT
