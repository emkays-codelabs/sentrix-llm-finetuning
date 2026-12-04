"""GPU smoke-test preparation: data-free setup, safe push, synthetic generator, smoke script and verifier.

Offline and CPU only. Nothing here provisions a GPU, touches real data or runs the QLoRA path (that needs CUDA).
"""

import gzip
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HS = ROOT / "hyperstack"
sys.path.insert(0, str(HS))

import make_synthetic_data as gen  # noqa: E402
import verify_smoke as vs  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def read(name: str) -> str:
    return (HS / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------- shell scripts
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize("script", sorted(p.name for p in HS.glob("*.sh")))
def test_shell_scripts_parse(script):
    done = subprocess.run(["bash", "-n", script], cwd=HS, capture_output=True)     # relative name: no Windows path
    assert done.returncode == 0, done.stderr


def test_setup_can_skip_credentials_and_data():
    s = read("setup_vm.sh")
    guard = s.index('if [ "${SKIP_DATA:-0}" = "1" ]')
    assert guard < s.index("YOUR-PROJECT") < s.index("-m sentinel.data")       # both inside the else branch
    assert s.index("else", guard) < s.index("YOUR-PROJECT")
    c = read("check.sh")
    assert 'SKIP_DATA:-0' in c and "manifest.json" in c and "Linear4bit" in c  # data-free mode, manifest and bnb checks


def test_push_never_sends_env_secrets_or_data_by_default():
    r = read("remote.sh")
    push = r[r.index("push() {"):r.index('cmd="${1:-help}"')]
    assert 'PUSH_ENV:-0' in push and push.count("echo .env") == 1
    assert re.search(r'\$\( \[ "\$\{PUSH_ENV:-0\}" = "1" \] && \[ -f \.env \] && echo \.env \)', push)
    for pattern in ("--exclude=secrets", "--exclude='*.ppk'", "--exclude=sentinel_data", "--exclude=supabase_db_kit",
                    "--exclude='*.jsonl.gz'", "--exclude=data"):
        assert pattern in push
    assert "smoke)" in r and "SKIP_DATA" in r


def test_smoke_script_uses_the_frozen_qlora_setup_and_only_synthetic_data():
    s = read("smoke_qlora.sh")
    assert "--method qlora" in s and "--max-steps 30" in s and "--validate-every 10" in s
    assert "--skip-dataset-verification" in s                                # synthetic data has no manifest
    assert "--base-model" not in s                                           # the frozen default Qwen/Qwen2.5-0.5B
    code = "\n".join(ln for ln in s.splitlines() if not ln.lstrip().startswith("#"))   # comments may say "no holdout"
    assert "holdout" not in code.lower() and "sentinel.data" not in code and "SUPABASE" not in code and ".env" not in code
    assert '*sft*) fail' in s                                                # refuses real-data folders
    assert "test_train_eval_infer[qlora] PASSED" in s                        # the QLoRA test must run, not skip
    assert "verify_smoke.py" in s and "nvidia-smi --query-gpu=memory.used" in s


# ---------------------------------------------------------------- synthetic generator
@pytest.fixture(scope="module")
def tok():
    from sentinel.model import load_tokenizer

    return load_tokenizer(TINY)


def _read(out: Path, split: str):
    with gzip.open(out / split / "part-00001.jsonl.gz", "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def test_generator_writes_only_train_and_validation_with_padded_prompts(tmp_path, tok):
    summary = gen.generate(tmp_path / "syn", tok, train_rows=60, validation_rows=30, target_tokens=600, max_tokens=1024)
    assert sorted(p.name for p in (tmp_path / "syn").iterdir() if p.is_dir()) == ["train", "validation"]
    assert not (tmp_path / "syn" / "holdout").exists()
    rows = _read(tmp_path / "syn", "train")
    assert len(rows) == 60 and all(r["transaction_id"].startswith("SYN_train_") for r in rows)
    assert all(r["prompt"].startswith("[TXN]") and r["label_available_at"] for r in rows)
    assert summary["train"]["tokens_min"] >= 600 and summary["train"]["tokens_max"] <= 1024
    assert sum(r["fraud_label"] for r in rows) == summary["train"]["fraud"] == 3          # 4%: every 25th row
    assert (tmp_path / "syn" / "SYNTHETIC_DATA.txt").exists()


def test_generator_is_deterministic(tmp_path, tok):
    gen.generate(tmp_path / "a", tok, 30, 10, target_tokens=300)
    gen.generate(tmp_path / "b", tok, 30, 10, target_tokens=300)
    assert _read(tmp_path / "a", "train") == _read(tmp_path / "b", "train")
    gen.generate(tmp_path / "c", tok, 30, 10, seed=7, target_tokens=300)
    assert _read(tmp_path / "c", "train") != _read(tmp_path / "a", "train")


def test_generator_refuses_real_data_folders_and_oversized_targets(tmp_path, tok):
    with pytest.raises(ValueError, match="real SFT data"):
        gen.generate(tmp_path / "data" / "sft", tok, 10, 10)
    with pytest.raises(ValueError, match="must not exceed"):
        gen.generate(tmp_path / "syn", tok, 10, 10, target_tokens=2000, max_tokens=1024)


def test_generated_data_supports_exact_20_to_1_sampling_and_passes_the_length_gate(tmp_path, tok):
    from sentinel.data import load_split
    from sentinel.encoding import reject_overlength
    from sentinel.sampling import mature_rows, sample_training_rows

    gen.generate(tmp_path / "syn", tok, train_rows=500, validation_rows=50, target_tokens=400)
    rows, _ = mature_rows(load_split("train", tmp_path / "syn", download=False), "2025-11-01")
    kept, info = sample_training_rows(rows, 20, 42)
    assert (info["fraud_kept"], info["genuine_kept"]) == (20, 400)             # 4% fraud leaves enough genuine rows
    assert reject_overlength(kept, tok, 1024)["max_tokens"] <= 1024


# ---------------------------------------------------------------- verifier (CPU LoRA stand-in for the QLoRA run)
@pytest.fixture(scope="module")
def cpu_run(tmp_path_factory, tok):
    from sentinel.train import parse_args, run

    root = tmp_path_factory.mktemp("smoke")
    syn = root / "synthetic"
    gen.generate(syn, tok, train_rows=500, validation_rows=100, target_tokens=200)
    import logging

    logger, before = logging.getLogger(), logging.getLogger().level
    logger.setLevel(logging.INFO)                    # main() does this; without it train.log misses the INFO lines
    try:
        return run(parse_args(["--base-model", TINY, "--data-dir", str(syn), "--output-root", str(root),
                               "--run-name", "smoke-lora", "--method", "lora", "--max-steps", "12",
                               "--validate-every", "4", "--max-eval-rows", "100", "--eval-batch-size", "16",
                               "--skip-dataset-verification", "--tag", "smoke"]))
    finally:
        logger.setLevel(before)


def _fails(results):
    return [(n, d) for s, n, d in results if s == "FAIL"]


def test_verifier_passes_a_healthy_run(cpu_run):
    results = vs.verify_run(cpu_run, expect_method="lora", smi_peak_mib=2000, total_mib=16000)
    assert _fails(results) == []
    assert any(n == "training step time recorded" and s == "PASS" for s, n, _ in results)
    gpu = vs.verify_gpu(cpu_run, expect_cuda=False, n_time=32)              # reload, score, reject long prompt, timing
    assert _fails(gpu) == [] and any("rows/s" in d for _, _, d in gpu)


def test_verifier_catches_a_wrong_method_and_a_missing_interval_file(cpu_run, tmp_path):
    assert ("method is qlora", "lora") in _fails(vs.verify_run(cpu_run, expect_method="qlora"))
    broken = tmp_path / "run"
    shutil.copytree(cpu_run, broken, ignore=shutil.ignore_patterns("checkpoints"))
    (broken / "interval_validation.json").unlink()
    assert "artifact interval_validation.json" in [n for n, _ in _fails(vs.verify_run(broken, "lora"))]


def test_verifier_flags_holdout_files_and_vram_without_margin(cpu_run, tmp_path):
    broken = tmp_path / "run2"
    shutil.copytree(cpu_run, broken, ignore=shutil.ignore_patterns("checkpoints"))
    (broken / "metrics_holdout.json").write_text("{}")
    names = [n for n, _ in _fails(vs.verify_run(broken, "lora", smi_peak_mib=15000, total_mib=16000))]
    assert "no holdout files" in names and any(n.startswith("VRAM margin") for n in names)


# ---------------------------------------------------------------- environment record and runbook boundaries
def _env_block() -> str:
    s = read("smoke_qlora.sh")
    return s[s.index('echo "[0/5]'):s.index('echo "[1/5]')]


def test_smoke_script_records_versions_and_hardware_but_no_secrets():
    s, block = read("smoke_qlora.sh"), _env_block()
    assert s.index("mkdir -p output") < s.index("> output/smoke_env.txt")           # directory exists first
    for needle in ("pip freeze", "sys.version", "torch.__version__", "torch.version.cuda", "torch.cuda.is_available()",
                   "name,driver_version,memory.total", "total VRAM", "transformers", "bitsandbytes", "peft"):
        assert needle in block, needle
    for forbidden in ("os.environ", "printenv", "env |", "export ", "token", "secret", "password", "supabase", ".env"):
        assert forbidden not in block.lower(), forbidden
    assert "grep -v '://'" in block                                                  # URLs (possible credentials) dropped


def test_environment_snippet_runs_and_prints_only_versions():
    snippet = read("smoke_qlora.sh").split("<<'PYEOF'\n", 1)[1].split("\nPYEOF", 1)[0]
    done = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    for key in ("python ", "torch ", "transformers ", "peft ", "bitsandbytes "):
        assert any(ln.startswith(key) for ln in lines), key
    assert "SUPABASE" not in done.stdout.upper()


def test_runbook_records_the_synthetic_only_boundaries():
    doc = (ROOT / "docs" / "deployment" / "HYPERSTACK.md").read_text(encoding="utf-8")
    section = doc[doc.index("**Boundaries of the synthetic-only mechanics test**"):doc.index("**Hardware and software**")]
    for needle in ("unpinned", "synthetic data only", "without `.env`", "public Hugging Face model weights", "Supabase credentials",
                   "the manifest", "real dataset", "port 22", "Do not expose port 8000", "stop or delete the VM before debugging",
                   "does **not** establish model quality", "conservative", "AWS Mumbai", "output/smoke_env.txt"):
        assert needle in section, needle
