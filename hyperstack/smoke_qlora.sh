#!/usr/bin/env bash
# Run ON the GPU VM after:  SKIP_DATA=1 bash hyperstack/setup_vm.sh
# Isolated QLoRA smoke test: the real Qwen/Qwen2.5-0.5B base, the frozen QLoRA configuration, SYNTHETIC data only
# (no Supabase, no real transactions, no holdout). 30 steps, validation every 10 steps.
#
#   bash hyperstack/smoke_qlora.sh            -> prints SMOKE PASSED / SMOKE FAILED
#
# Measures: peak VRAM (nvidia-smi, sampled every 2 s), training step time, scoring speed (validation-check cost),
# adapter save/reload, and the exact software/hardware versions (output/smoke_env.txt).
# Writes output/smoke_*.log, output/smoke_env.txt and output/smoke-qlora-<time>/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SYN="${SYN_DIR:-data/synthetic}"
fail() { echo -e "\033[31m[FAIL]\033[0m $*"; exit 1; }
ok()   { echo -e "\033[32m[ok]\033[0m $*"; }
case "$SYN" in *sft*) fail "refusing to use $SYN: real data lives in data/sft; the smoke test uses synthetic data only" ;; esac
[ -x "$PY" ] || fail "run first: SKIP_DATA=1 bash hyperstack/setup_vm.sh"
nvidia-smi >/dev/null 2>&1 || fail "no NVIDIA GPU visible: QLoRA has no CPU fallback"
mkdir -p output

echo "[0/5] environment record -> output/smoke_env.txt (versions only: no environment variables, no credentials)"
{
  echo "# SENTRIX smoke-test environment record, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# Versions and hardware only. Environment variables are never recorded; pip freeze lines that contain a URL are omitted."
  echo "## Python, PyTorch, CUDA, libraries"
  $PY - <<'PYEOF'
import importlib.metadata as md
import sys

import torch

print("python", sys.version.split()[0])
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| CUDA available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("torch sees GPU", p.name, "| total VRAM MiB", p.total_memory // 2**20, "| compute capability %d.%d" % (p.major, p.minor))
for pkg in ("transformers", "peft", "accelerate", "bitsandbytes", "scikit-learn", "numpy", "safetensors"):
    try:
        print(pkg, md.version(pkg))
    except md.PackageNotFoundError:
        print(pkg, "NOT INSTALLED")
PYEOF
  echo "## NVIDIA driver and GPU"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  echo "## pip freeze"
  $PY -m pip freeze --exclude-editable | grep -v '://' || true
} > output/smoke_env.txt
ok "environment recorded in output/smoke_env.txt"

echo "[1/5] test suite (the QLoRA test must RUN, not skip)"
$PY -m pytest -v -rs tests 2>&1 | tee output/smoke_pytest.log | tail -5
grep -qF "test_train_eval_infer[qlora] PASSED" output/smoke_pytest.log \
  || fail "the QLoRA test did not pass (skipped or failed); see output/smoke_pytest.log"
ok "full suite passed and the QLoRA test ran"

echo "[2/5] synthetic data -> $SYN"
$PY hyperstack/make_synthetic_data.py --out "$SYN" | tee output/smoke_data.log

echo "[3/5] QLoRA training: 30 steps, validation every 10 (nvidia-smi sampled every 2 s)"
SMI=output/smoke_vram.csv; : > "$SMI"
( while true; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits >> "$SMI"; sleep 2; done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null || true' EXIT
RUN="output/smoke-qlora-$(date +%Y%m%d-%H%M%S)"
$PY -m sentinel.train --method qlora --data-dir "$SYN" --skip-dataset-verification \
    --max-steps 30 --validate-every 10 --max-eval-rows 2000 --tag smoke --run-name "$(basename "$RUN")" \
    2>&1 | tee output/smoke_train.log
kill $SAMPLER 2>/dev/null || true
read -r PEAK TOTAL < <(awk -F', ' '{ if ($1+0 > m) m = $1+0; t = $2+0 } END { print m, t }' "$SMI")
ok "run: $RUN | peak nvidia-smi memory ${PEAK} of ${TOTAL} MiB"

echo "[4/5] evaluate on synthetic validation, sample a few rows"
$PY -m sentinel.evaluate --run "$RUN" --split validation --data-dir "$SYN" --max-rows 500 >/dev/null
$PY -m sentinel.infer --run "$RUN" sample --split validation --n 3 --data-dir "$SYN"

echo "[5/5] verify (artifacts, frozen config, early stopping + restore, reload on GPU, over-length rejection, speed)"
$PY hyperstack/verify_smoke.py --run "$RUN" --smi-peak-mib "$PEAK" --total-mib "$TOTAL" | tee output/smoke_verify.log
