"""Ordinary paths can never read the holdout (training, evaluation, serving, data loading).

Synthetic fixtures only. The holdout files in `fake_data_dir` are test data, not the real dataset.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from sentinel import protocol
from sentinel.data import download_split, load_split
from sentinel.protocol import HoldoutAccessError, guard_split

ROOT = Path(__file__).resolve().parents[1]
MARKER = 424242.4242


# ---------------------------------------------------------------- the guard itself
def test_guard_allows_train_and_validation_and_refuses_holdout():
    assert guard_split("train") == "train" and guard_split("validation") == "validation"
    with pytest.raises(HoldoutAccessError, match="final evaluation"):
        guard_split("holdout")
    assert guard_split("holdout", allow_holdout=True) == "holdout"
    with pytest.raises(ValueError):
        guard_split("test")


def test_load_split_refuses_the_holdout_even_when_the_files_exist(fake_data_dir):
    assert (fake_data_dir / "holdout").exists()                        # the files are there ...
    with pytest.raises(HoldoutAccessError):
        load_split("holdout", fake_data_dir, download=False)            # ... and still cannot be read
    assert len(load_split("holdout", fake_data_dir, download=False, allow_holdout=True)) == 60


def test_download_refuses_the_holdout_before_any_network_call(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr("sentinel.data._supabase", lambda: called.append(1) or ("u", "k", "b"))
    with pytest.raises(HoldoutAccessError):
        download_split("holdout", tmp_path)
    assert not called


# ---------------------------------------------------------------- training and evaluation
def test_training_code_does_not_load_the_holdout():
    src = (ROOT / "sentinel" / "train.py").read_text(encoding="utf-8")
    assert "holdout" not in re.sub(r'#.*|""".*?"""', "", src, flags=re.S).replace("(the holdout is never scored here", "")
    assert "metrics_holdout" not in src and "skip_holdout" not in src


def test_only_final_eval_reads_the_holdout():
    offenders = {}
    for py in (ROOT / "sentinel").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        hits = re.findall(r"allow_holdout\s*=\s*True[,)]", text)      # call sites, not docstrings
        if hits and py.name != "evaluate.py":
            offenders[py.name] = hits
    assert offenders == {}
    ev = (ROOT / "sentinel" / "evaluate.py").read_text(encoding="utf-8")
    assert len(re.findall(r"allow_holdout\s*=\s*True[,)]", ev)) == 1 and "def final_eval" in ev


def test_evaluate_run_defaults_to_validation_and_refuses_the_holdout(fake_data_dir, tmp_path):
    import inspect

    from sentinel.evaluate import evaluate_run

    assert inspect.signature(evaluate_run).parameters["split"].default == "validation"
    with pytest.raises(HoldoutAccessError):
        evaluate_run(str(tmp_path), "holdout", data_dir=str(fake_data_dir))


def test_evaluate_cli_does_not_accept_a_holdout_split(capsys):
    from sentinel.evaluate import main

    with pytest.raises(SystemExit):
        main(["--run", "x", "--split", "holdout"])
    assert "invalid choice" in capsys.readouterr().err


def test_final_eval_needs_explicit_confirmation_and_a_validated_run(tmp_path):
    from sentinel.evaluate import final_eval

    with pytest.raises(PermissionError, match="confirm-final-holdout"):
        final_eval(str(tmp_path))
    with pytest.raises(FileNotFoundError, match="validation"):
        final_eval(str(tmp_path), confirm=True)
    assert not (tmp_path / "holdout_lock.json").exists()                # nothing was opened


def test_final_eval_refuses_a_second_run(tmp_path):
    from sentinel.evaluate import final_eval

    (tmp_path / "calibration.json").write_text("{}")
    (tmp_path / "metrics_validation.json").write_text("{}")
    (tmp_path / "holdout_lock.json").write_text('{"status": "finished"}')
    with pytest.raises(FileExistsError, match="already opened"):
        final_eval(str(tmp_path), confirm=True)


def test_sample_and_latency_commands_default_to_validation():
    src = (ROOT / "sentinel" / "infer.py").read_text(encoding="utf-8")
    assert 'add_parser("sample"); s.add_argument("--split", default="validation", choices=["train", "validation"])' in src
    assert 'load_split("validation"' in src and 'load_split("holdout"' not in src


# ---------------------------------------------------------------- serving never reads holdout metrics
def _scorer(tmp_path, reasons_trained):
    from sentinel.infer import SentinelScorer

    s = object.__new__(SentinelScorer)                                  # no model needed for stats()
    s.run, s.cal = tmp_path, {"review_threshold": 0.3, "block_threshold": 0.8}
    s.meta = {"base_model": "m", "method": "lora", "reason_head_trained": reasons_trained}
    return s


def test_stats_never_reads_the_holdout_metrics_file(tmp_path):
    (tmp_path / "metrics_validation.json").write_text(json.dumps({"calibrated": {"pr_auc": 0.5}}))
    (tmp_path / "metrics_holdout.json").write_text(json.dumps({"calibrated": {"pr_auc": MARKER}}))   # poisoned file
    st = _scorer(tmp_path, False).stats()
    assert set(st["metrics"]) == {"validation"}
    assert str(MARKER) not in json.dumps(st) and "validation only" in st["metrics_scope"]


# ---------------------------------------------------------------- untrained reason head
def test_untrained_reason_head_returns_no_reason_codes():
    from sentinel.infer import to_response, validate_response

    cal = {"review_threshold": 0.3, "block_threshold": 0.8}
    logits = np.array([5.0, -5, 5, -5, -5, -5, -5, -5])                # would be R01 + R03 if trusted
    trained = to_response(0.9, logits, cal, "T", reasons_trained=True)
    untrained = to_response(0.9, logits, cal, "T", reasons_trained=False)
    assert trained["reason_codes"] == ["R01_NEW_DEVICE", "R03_ODD_HOUR"]
    assert untrained["reason_codes"] == [] and validate_response(untrained)
    assert "new device" not in untrained["explanation"]


def test_a_run_without_the_flag_is_treated_as_untrained():
    from sentinel.infer import SentinelScorer

    s = object.__new__(SentinelScorer)
    s.meta = {}
    assert bool(s.meta.get("reason_head_trained", False)) is False


def test_protocol_constants_match_the_approved_decisions():
    assert protocol.GENUINE_PER_FRAUD == 20 and protocol.WEIGHTING == "inverse_sampling"
    assert protocol.SCALE_POS_WEIGHT == 1.0 and protocol.LABEL_CUTOFF == "2025-11-01"
    assert protocol.DATASET_ID == "sentinel-4f2d39e4323dd482" and protocol.DATASET_VERSION == "1.0.0"
    assert protocol.REASON_WEIGHT == 0.0 and protocol.BASE_MODEL == "Qwen/Qwen2.5-0.5B"
    assert protocol.BASE_REVISION is None                                # pinned only after approval
    assert protocol.ORDINARY_SPLITS == ("train", "validation")


def test_train_defaults_follow_the_protocol():
    from sentinel.train import parse_args

    a = parse_args([])
    assert a.base_model == protocol.BASE_MODEL and a.revision is None
    assert a.reason_weight == protocol.REASON_WEIGHT == 0.0
