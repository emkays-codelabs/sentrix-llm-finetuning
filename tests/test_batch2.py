"""Batch 2: dataset identity, label maturity, deterministic sampling and weights, frozen config, over-length
rejection, interval validation (early stopping, best-weight restore). Synthetic data only; no holdout, no network."""

import gzip
import hashlib
import json
import re
from pathlib import Path

import pytest
import torch

from sentinel import protocol
from sentinel.dataset_identity import DatasetIdentityError, verify_dataset
from sentinel.encoding import PromptTooLongError, reject_overlength
from sentinel.interval_validation import BestWeights, EarlyStopper, InvalidMetricError, make_callback
from sentinel.protocol import HoldoutAccessError
from sentinel.sampling import mature_rows, sample_training_rows

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- dataset identity
def _dataset(tmp_path, with_holdout_entry=True):
    data, entries = tmp_path / "sft", []
    for split, n in (("train", 30), ("validation", 10)):
        d = data / split
        d.mkdir(parents=True)
        f = d / "part-00001.jsonl.gz"
        with gzip.open(f, "wt", encoding="utf-8") as fh:
            for i in range(n):
                fh.write(json.dumps({"transaction_id": f"{split}{i}"}) + "\n")
        entries.append({"path": f"training/sft/{split}/part-00001.jsonl.gz", "bytes": f.stat().st_size,
                        "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    if with_holdout_entry:                       # listed in the manifest but absent on disk: must never be touched
        entries.append({"path": "training/sft/holdout/part-00001.jsonl.gz", "bytes": 1, "sha256": "0" * 64})
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"dataset_id": protocol.DATASET_ID, "version": protocol.DATASET_VERSION, "files": entries}))
    return data, man


ROWS = {"train": 30, "validation": 10}


def test_identity_passes_and_never_touches_the_holdout(tmp_path):
    data, man = _dataset(tmp_path)
    rec = verify_dataset(data, man, expected_rows=ROWS)
    assert set(rec["splits"]) == {"train", "validation"} and rec["splits"]["train"]["rows"] == 30
    assert rec["dataset_id"] == protocol.DATASET_ID


def test_identity_refuses_the_holdout(tmp_path):
    data, man = _dataset(tmp_path)
    with pytest.raises(HoldoutAccessError):
        verify_dataset(data, man, splits=("train", "holdout"), expected_rows=ROWS)


@pytest.mark.parametrize("tamper", ["bytes", "id", "version", "extra_file", "missing_file", "rows"])
def test_identity_detects_a_different_dataset(tmp_path, tamper):
    data, man = _dataset(tmp_path)
    expected = dict(ROWS)
    if tamper == "bytes":
        with gzip.open(data / "train" / "part-00001.jsonl.gz", "wt") as fh:
            fh.write('{"transaction_id": "other"}\n')
    elif tamper in ("id", "version"):
        m = json.loads(man.read_text())
        m["dataset_id" if tamper == "id" else "version"] = "x"
        man.write_text(json.dumps(m))
    elif tamper == "extra_file":
        (data / "train" / "part-00002.jsonl.gz").write_bytes(b"x")
    elif tamper == "missing_file":
        (data / "validation" / "part-00001.jsonl.gz").unlink()
    else:
        expected["train"] = 31
    with pytest.raises(DatasetIdentityError):
        verify_dataset(data, man, expected_rows=expected)


def test_identity_needs_the_manifest(tmp_path):
    data, _ = _dataset(tmp_path)
    with pytest.raises(DatasetIdentityError, match="manifest not found"):
        verify_dataset(data, tmp_path / "nope.json", expected_rows=ROWS)


def test_approved_manifest_matches_protocol_if_present():
    man = ROOT / protocol.MANIFEST_PATH
    if not man.exists():
        pytest.skip("local manifest not present")
    m = json.loads(man.read_text())
    assert m["dataset_id"] == protocol.DATASET_ID and m["version"] == protocol.DATASET_VERSION


# ---------------------------------------------------------------- label maturity
def _rows(n_fraud=10, n_genuine=400, stamp="2025-06-01T00:00:00+00:00"):
    return ([{"transaction_id": f"F{i}", "fraud_label": 1, "label_available_at": stamp} for i in range(n_fraud)]
            + [{"transaction_id": f"G{i}", "fraud_label": 0, "label_available_at": stamp} for i in range(n_genuine)])


def test_maturity_cutoff_is_inclusive_and_drops_later_labels():
    rows = _rows(1, 2)
    rows[1]["label_available_at"] = "2025-11-01T00:00:00+00:00"      # exactly at the cutoff: kept
    rows[2]["label_available_at"] = "2025-11-01T00:00:01+00:00"      # one second later: dropped
    kept, info = mature_rows(rows, "2025-11-01")
    assert [r["transaction_id"] for r in kept] == ["F0", "G0"] and info["rows_mature"] == 2


def test_maturity_rejects_rows_without_a_timestamp_and_can_be_disabled():
    rows = _rows(1, 1)
    rows[0]["label_available_at"] = None
    with pytest.raises(ValueError, match="label_available_at"):
        mature_rows(rows, "2025-11-01")
    assert len(mature_rows(rows, None)[0]) == 2


# ---------------------------------------------------------------- sampling and weights
def _ids(kept):
    return {r["transaction_id"] for r in kept}


def test_sampling_is_exactly_20_to_1_with_every_fraud_row_kept():
    kept, info = sample_training_rows(_rows(10, 4000), 20, 42)
    fraud = [r for r in kept if r["fraud_label"] == 1]
    genuine = [r for r in kept if r["fraud_label"] == 0]
    assert len(fraud) == 10 and len(genuine) == 200 and len(kept) == 210
    assert (info["fraud_kept"], info["genuine_kept"], info["rows_kept"]) == (10, 200, 210)


def test_the_genuine_rows_with_the_lowest_hash_are_chosen():
    from sentinel.sampling import _rank_key

    rows = _rows(5, 1000)
    kept, _ = sample_training_rows(rows, 20, 42)
    chosen = {r["transaction_id"] for r in kept if r["fraud_label"] == 0}
    ranked = sorted((r for r in rows if r["fraud_label"] == 0), key=lambda r: _rank_key(42, r["transaction_id"]))
    assert chosen == {r["transaction_id"] for r in ranked[:100]}


def test_selection_is_deterministic_and_independent_of_row_order():
    import random

    rows = _rows()
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    a, _ = sample_training_rows(rows, 20, 42)
    b, _ = sample_training_rows(shuffled, 20, 42)
    assert _ids(a) == _ids(b) == _ids(sample_training_rows(rows, 20, 42)[0])
    assert _ids(a) != _ids(sample_training_rows(rows, 20, 7)[0])           # the seed changes the choice


def test_inverse_weights_are_exact():
    rows = _rows(10, 4000)
    kept, info = sample_training_rows(rows, 20, 42)
    assert all(r["weight"] == 1.0 for r in kept if r["fraud_label"] == 1)
    assert all(r["weight"] == pytest.approx(4000 / 200) for r in kept if r["fraud_label"] == 0)
    assert info["genuine_weight"] == pytest.approx(20.0) and info["fraud_weight"] == 1.0
    assert info["weight_sum"] == pytest.approx(len(rows))                 # weighted size equals the natural population
    assert sum(r["weight"] for r in kept if r["fraud_label"] == 0) == pytest.approx(4000)
    assert "weight" not in rows[0]                                        # input rows are not modified


def test_reported_dataset_arithmetic():
    kept, info = sample_training_rows(_rows(344, 57467), 20, 42)
    assert (info["fraud_kept"], info["genuine_kept"], len(kept)) == (344, 6880, 7224)
    assert info["genuine_weight"] == pytest.approx(57467 / 6880) and info["weight_sum"] == pytest.approx(57811)


def test_scarce_genuine_rows_are_all_kept_with_weight_one():
    kept, info = sample_training_rows(_rows(10, 50), 20, 42)
    assert len(kept) == 60 and {r["weight"] for r in kept} == {1.0} and info["genuine_weight"] == 1.0


def test_exact_boundary_keeps_all_genuine_rows():
    kept, info = sample_training_rows(_rows(10, 200), 20, 42)
    assert info["genuine_kept"] == 200 and {r["weight"] for r in kept} == {1.0}


def test_sampling_edge_cases():
    with pytest.raises(ValueError, match="no fraud"):
        sample_training_rows(_rows(0, 10), 20, 42)
    kept, info = sample_training_rows(_rows(3, 0), 20, 42)                  # fraud only
    assert len(kept) == 3 and info["genuine_kept"] == 0 and info["genuine_weight"] == 1.0
    kept, _ = sample_training_rows(_rows(3, 100), 0, 42)                    # 0 = keep everything
    assert len(kept) == 103 and {r["weight"] for r in kept} == {1.0}
    dup = _rows(1, 3)
    dup[2]["transaction_id"] = dup[1]["transaction_id"]
    with pytest.raises(ValueError, match="duplicate"):
        sample_training_rows(dup, 20, 42)


def test_sampling_respects_the_maturity_cutoff_before_counting():
    rows = _rows(10, 400)
    for r in rows[200:]:                                                    # later labels: not mature
        r["label_available_at"] = "2025-12-01T00:00:00+00:00"
    mature, _ = mature_rows(rows, "2025-11-01")
    kept, info = sample_training_rows(mature, 20, 42)
    assert info["rows_before"] == len(mature) == 200 and info["fraud_kept"] == 10 and info["genuine_kept"] == 190


needs_xgb_folder = pytest.mark.skipif(not (ROOT / "xgboost_benchmark" / "train.py").exists(),
                                      reason="xgboost_benchmark/ is not copied to the GPU VM by remote.sh push")


@needs_xgb_folder
def test_both_models_use_the_same_sampling_code():
    xgb = (ROOT / "xgboost_benchmark" / "train.py").read_text(encoding="utf-8")
    llm = (ROOT / "sentinel" / "train.py").read_text(encoding="utf-8")
    for src in (xgb, llm):
        assert "sample_training_rows" in src and "mature_rows" in src and "verify_dataset" in src
    assert "SCALE_POS_WEIGHT" in xgb and not re.search(r"pos_weight\s*=", llm)


# ---------------------------------------------------------------- frozen configuration
def test_train_defaults_are_the_frozen_configuration():
    from sentinel.train import parse_args

    a = parse_args([])
    assert (a.lora_r, a.lora_alpha, a.max_length, a.epochs, a.batch_size, a.lr) == (64, 128, 1024, 2.0, 16, 2e-4)
    assert (a.genuine_per_fraud, a.label_cutoff, a.seed, a.reason_weight) == (20, "2025-11-01", 42, 0.0)
    assert (a.validate_every, a.patience, a.min_delta) == (100, 3, 0.001)
    assert a.base_model == "Qwen/Qwen2.5-0.5B" and a.revision is None and a.skip_dataset_verification is False
    assert not hasattr(a, "pos_weight")


def test_qlora_config_is_nf4_with_double_quant():
    src = (ROOT / "sentinel" / "model.py").read_text(encoding="utf-8")
    assert 'bnb_4bit_quant_type="nf4"' in src and "bnb_4bit_use_double_quant=True" in src and "load_in_4bit=True" in src


def test_qlora_without_cuda_fails_clearly(monkeypatch):
    from sentinel.model import load_base

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        load_base("x", "qlora", 0)


# ---------------------------------------------------------------- weighted loss
def test_weighted_loss_uses_weights_and_skips_reasons_at_zero():
    from sentinel.train import weighted_loss

    logits = torch.tensor([[2.0] + [5.0] * 8, [-1.0] + [-5.0] * 8])
    targets = torch.tensor([[1.0] + [0.0] * 8, [0.0] + [1.0] * 8])
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    per = bce(logits[:, 0], targets[:, 0], reduction="none")
    w = torch.tensor([1.0, 9.0])
    assert weighted_loss(logits, targets, w, 0.0) == pytest.approx(float((per * w).sum() / w.sum()))
    assert weighted_loss(logits, targets, torch.ones(2), 0.0) == pytest.approx(float(per.mean()))
    assert weighted_loss(logits, targets, w, 0.5) > weighted_loss(logits, targets, w, 0.0)   # reasons only when > 0


# ---------------------------------------------------------------- over-length rejection
@pytest.fixture(scope="module")
def tok():
    from sentinel.model import load_tokenizer

    return load_tokenizer("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")


def test_overlength_prompts_are_rejected_not_truncated(tok):
    ok = [{"transaction_id": "a", "prompt": "word " * 10}]
    assert reject_overlength(ok, tok, 64)["max_tokens"] <= 64
    with pytest.raises(PromptTooLongError, match="never truncated"):
        reject_overlength(ok + [{"transaction_id": "long", "prompt": "word " * 200}], tok, 64)
    assert issubclass(PromptTooLongError, ValueError)                    # the HTTP server maps ValueError to 400


def test_predict_logits_rejects_an_overlong_prompt(tok):
    from sentinel.model import predict_logits

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, **kw):                                         # never reached for an over-long prompt
            raise AssertionError("must reject before scoring")

    with pytest.raises(PromptTooLongError):
        predict_logits(Dummy(), tok, ["word " * 200], max_length=64)


# ---------------------------------------------------------------- early stopping and best-weight restore
def test_early_stopper_patience_and_min_delta():
    s = EarlyStopper(patience=3, min_delta=0.001)
    assert s.update(100, 0.50) and s.update(200, 0.60)
    assert not s.update(300, 0.6005) and not s.update(400, 0.55) and not s.should_stop   # below min_delta / worse
    assert not s.update(500, 0.60) and s.should_stop and (s.best_step, s.best_value) == (200, 0.60)


def test_an_improvement_resets_the_patience_counter():
    s = EarlyStopper(patience=2, min_delta=0.001)
    s.update(1, 0.5); s.update(2, 0.4)
    assert s.update(3, 0.7) and s.bad_checks == 0 and not s.should_stop


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_invalid_metric_aborts(bad):
    with pytest.raises(InvalidMetricError):
        EarlyStopper().update(1, bad)


def test_best_weights_restore_and_shape_check():
    m = torch.nn.Linear(2, 2)
    m.weight.data.fill_(1.0)
    bw = BestWeights()
    bw.capture(m, 5)
    m.weight.data.fill_(9.0)
    bw.restore(m)
    assert torch.all(m.weight == 1.0) and bw.step == 5
    with pytest.raises(RuntimeError, match="cannot restore"):
        bw.restore(torch.nn.Linear(3, 3))


class _State:
    def __init__(self, step):
        self.global_step = step


class _Control:
    should_training_stop = False


def test_callback_stops_early_and_leaves_the_model_on_its_best_weights():
    model = torch.nn.Linear(1, 1, bias=False)
    scores = iter([0.30, 0.50, 0.49, 0.48, 0.47, 0.10])                  # best at the 2nd check, then 3 bad checks
    cb = make_callback(model, None, [], 1024, 1, every=10, patience=3, min_delta=0.001,
                       metric_fn=lambda m: next(scores))
    control = _Control()
    for step in range(1, 100):
        model.weight.data.fill_(float(step))                              # weights differ at every step
        cb.on_step_end(None, _State(step), control, model=model)
        if control.should_training_stop:
            break
    assert step == 50 and cb.summary()["stopped_early"] and cb.summary()["stopping_step"] == 50
    cb.on_train_end(None, _State(step + 5), control, model=model)         # final weights score 0.10: worse than best
    assert cb.summary()["best_step"] == 20 and float(model.weight.detach()) == 20.0 and model.training


def test_callback_restores_best_when_final_is_worse():
    model = torch.nn.Linear(1, 1, bias=False)
    scores = iter([0.5, 0.4, 0.3])
    cb = make_callback(model, None, [], 1024, 1, every=10, patience=5, min_delta=0.001,
                       metric_fn=lambda m: next(scores))
    for step in (10, 20):
        model.weight.data.fill_(float(step))
        cb.on_step_end(None, _State(step), _Control(), model=model)
    model.weight.data.fill_(25.0)
    cb.on_train_end(None, _State(25), _Control(), model=model)            # final check (0.3) is worse than step 10
    assert float(model.weight.detach()) == 10.0 and cb.summary()["restored_step"] == 10


# ---------------------------------------------------------------- /score contract parity
@needs_xgb_folder
def test_both_servers_return_the_same_score_contract():
    from sentinel.infer import RESPONSE_SCHEMA_KEYS

    xgb_src = (ROOT / "xgboost_benchmark" / "server.py").read_text(encoding="utf-8")
    for key in RESPONSE_SCHEMA_KEYS:
        assert f'"{key}"' in xgb_src
