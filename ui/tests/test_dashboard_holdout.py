"""The dashboard never requests, selects or displays the holdout (static checks plus an offline render)."""

import re
import sys
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UI))

from client import Endpoint  # noqa: E402


def test_app_source_has_no_holdout_choice():
    src = (UI / "app.py").read_text(encoding="utf-8")
    assert not re.findall(r"""["']holdout["']""", src)                 # no widget option, key or split argument
    assert 'def m_of(name, split="validation")' in src and "never displayed" in src


def test_client_refuses_to_request_holdout_samples():
    ep = Endpoint("X", "http://127.0.0.1:9", "")
    with pytest.raises(ValueError, match="never the holdout"):
        ep.samples("holdout", 10, 0.3, 1)


def test_client_allows_validation_and_train(monkeypatch):
    seen = {}
    monkeypatch.setattr(Endpoint, "_call", lambda self, m, p, **kw: seen.update(kw) or (True, {}, 0.0))
    for split in ("validation", "train"):
        Endpoint("X", "http://x", "").samples(split, 10, 0.3, 1)
        assert seen["params"]["split"] == split


def test_rendered_widgets_offer_no_holdout():
    from streamlit.testing.v1 import AppTest

    import os
    os.environ.update({"LLM_URL": "http://127.0.0.1:9", "XGB_URL": "http://127.0.0.1:9", "LLM_API_KEY": "", "XGB_API_KEY": ""})
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    options = [o for w in list(at.selectbox) + list(at.radio) for o in w.options]
    assert "holdout" not in options and "validation" in options
    assert not any("holdout" in m.value.lower() for m in at.markdown if "never" not in m.value.lower())
