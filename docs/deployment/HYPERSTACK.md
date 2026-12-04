<a id="top"></a>

# Hyperstack GPU runbook

Follows the course instructor's session. The scripts are in `hyperstack/`. Nothing here is run automatically: each step is run by you, and the VM bills hourly until it is hibernated or deleted.

## Contents

1. [1. VM](#1-vm)
2. [2. Get the code and credentials onto the VM](#2-get-the-code-and-credentials-onto-the-vm)
3. [3. Set up and check (on the VM)](#3-set-up-and-check-on-the-vm)
4. [4. Train](#4-train)
5. [5. Check and serve](#5-check-and-serve)
6. [6. After the run](#6-after-the-run)
7. [GPU-readiness checklist for the first SENTRIX-LM experiment (prepared 2026-12-04; nothing here has been run)](#gpu-readiness-checklist-for-the-first-sentrix-lm-experiment-prepared-2026-12-04-nothing-here-has-been-run)
8. [Troubleshooting](#troubleshooting)

Unfamiliar word? See the [glossary](../../README.md#16-glossary).

**In plain words:** rent one GPU machine (a VM), connect to it, copy this repository onto it, build the Python environment, check the GPU, and only then train. Stop or delete the VM when a stage ends, because it costs money while it exists. Nothing here has been run yet.

```mermaid
flowchart LR
    A["Create VM<br/>port 22 only"] --> B["Connect with PuTTY"] --> C["Clone the repo<br/>deploy key"] --> D["setup_vm.sh<br/>SKIP_DATA=1"] --> E["check.sh --full<br/>GPU and tests"] --> F{"Approved<br/>to go on?"}
    F -->|"yes"| G["train.sh --method qlora"]
    F -->|"not yet"| H["Stop or delete the VM"]
    G --> H
```

## 1. VM
Single NVIDIA GPU (any card with 16 GB or more works; training needs about 2.5 GB), Ubuntu image with NVIDIA drivers, your SSH key, public IP.
Open inbound TCP 22, and 8000 only when serving. Cheaper cards (for example RTX 4000, about $0.15 per hour) are enough for the 0.5B model; an L40 is faster.

[Back to top](#top)

## 2. Get the code and credentials onto the VM
Either clone on the VM (instructor's way) or copy from your machine:
```bash
ssh ubuntu@<VM_IP>
git clone <repo-url> sentinel && cd sentinel
cp .env.example .env && nano .env          # SUPABASE_URL, SUPABASE_KEY, SUPABASE_BUCKET (Ctrl-O, Enter, Ctrl-X)
```
```bash
export HS_HOST=<vm public ip>              # alternative, from your machine: see hyperstack/remote.sh
bash hyperstack/remote.sh push             # copies code + .env to ~/sentinel
```
Never paste keys into chat or commit `.env`. The SSH key attached to the VM stays on your machine (`secrets/` is git-ignored).

[Back to top](#top)

## 3. Set up and check (on the VM)
```bash
bash hyperstack/setup_vm.sh                # apt packages, venv, CUDA torch, requirements, SFT data from Supabase, Qwen weights
bash hyperstack/check.sh                   # quick health check: GPU, torch, data files, model cache
bash hyperstack/check.sh --full            # + GPU forward pass with Qwen and the test suite
```
Data lands in `data/sft/{train,validation}/` (the holdout is not downloaded). The 100K dataset is also kept locally in `supabase_db_kit/data/`; the 1M dataset in `sentinel_data/` is a separate experiment.

[Back to top](#top)

## 4. Train
```bash
bash hyperstack/train.sh                           # LoRA defaults (about 5 min train + 3 min eval on a 4090-class GPU)
bash hyperstack/train.sh --method qlora            # 4-bit QLoRA variant
# The SENTRIX-LM experiment must be run with --method qlora; the default (lora) is only the instructor's first pass.
bash hyperstack/train.sh --max-steps 30 --max-eval-rows 2000    # 1-2 minute demo run
tail -f output/last_train.log                      # finished at "Artifacts in output/<run>"
```
Output: `output/<run>/` with `adapter/`, `sentinel_config.json`, `calibration.json`, `metrics_validation.json`, `interval_validation.json`, `train_log.json`.
A healthy run shows the loss falling (for example from about 6 to about 0.1). `train.sh` refuses a second run while one is active (`FORCE=1` replaces it).
Training never scores the holdout; thresholds come from validation only. Before training, the dataset is checked against the approved manifest (`supabase_db_kit/data/manifest.json`, which must be present on the VM; see `docs/PROCESS_LOG.md` item 18).

[Back to top](#top)

## 5. Check and serve
```bash
source .venv/bin/activate
RUN=$(ls -1dt output/*/ | head -1)
python -m sentinel.evaluate --run $RUN --split validation
python -m sentinel.infer --run $RUN sample --split validation --n 5 --fraud-only
PUBLIC_IP=<VM_IP> bash hyperstack/serve.sh         # API on :8000 with X-API-Key (generated into .env if missing)
curl http://<VM_IP>:8000/health                    # "device": "cuda:0"
```
Copy results back with `bash hyperstack/remote.sh pull`. Stop serving with `tmux kill-session -t serve`.

[Back to top](#top)

## 6. After the run
Benchmark against XGBoost (`docs/components/xgboost_benchmark.md`): same requests to both APIs, compare PR-AUC and ROC-AUC. Deploy only if the LLM beats XGBoost by at least +0.03 absolute PR-AUC.
**Delete or hibernate the VM when done** (snapshot or stop still charge a little; delete removes everything, and the setup takes 5-10 minutes to repeat).

[Back to top](#top)

## GPU-readiness checklist for the first SENTRIX-LM experiment (prepared 2026-12-04; nothing here has been run)

**Boundaries of the synthetic-only mechanics test**
- **Purpose:** the smoke test establishes technical mechanics only (4-bit loading, memory fit, training, validation, save and reload, speed). It does **not** establish model quality: a loss that falls on synthetic data is a weak signal.
- **Data:** synthetic data only.
- **Allowed on the VM:** project code without `.env`, and public Hugging Face model weights. **Prohibited:** Supabase credentials, the manifest and any real dataset (`remote.sh push` excludes them; do not copy them by hand).
- **Network:** inbound SSH (port 22) only. Do not expose port 8000; the smoke test does not serve.
- **Qwen revision:** unpinned for this test (the SHA lookup is not approved), so the base model is whatever `Qwen/Qwen2.5-0.5B` resolves to that day. The result is not evidence for the real run's exact base revision.
- **Environment record:** `smoke_qlora.sh` writes `output/smoke_env.txt` (pip freeze, Python, PyTorch and CUDA build, CUDA availability, NVIDIA driver, GPU model and total VRAM, bitsandbytes and Transformers versions; no environment variables or credentials). It is the candidate for the dependency pins.
- **Failure rule:** if setup or the QLoRA run fails, stop or delete the VM before debugging offline; a running VM bills while you diagnose.
- **Conservative measurements:** the synthetic prompts are padded to about 1,000 tokens, while real prompts peaked at 534 tokens in an earlier sample. Memory and speed (and the validation-check cost) measured here are therefore conservative, worst-case figures.
- **Environment limit:** success on Hyperstack does not establish compatibility with the client's AWS Mumbai environment (driver, CUDA and library stack may differ), and Hyperstack is not an approved environment for real data.

**Hardware and software**
- One NVIDIA GPU, Ampere or newer (bf16 and 4-bit bitsandbytes), 16 GB or more (RTX 4000/A4000-class or L40/A6000), at least 15 GB free disk, Ubuntu with an NVIDIA driver for CUDA 12.x. `setup_vm.sh` installs torch 2.8.0 (cu126) and falls back to 2.7.1 (cu118).
- Pins: `transformers==4.57.6`, `peft==0.17.1`; **not pinned:** `torch>=2.4`, `accelerate>=1.0`, `bitsandbytes>=0.45`. bitsandbytes/torch compatibility is **unverified**; `check.sh` prints the installed versions and the QLoRA smoke run is the proof. Exact pins are set only after a passing smoke run (approval needed).
- The 2.5 GB VRAM figure in this runbook was for the earlier defaults (r=16, length 512). For r=64, length 1,024, batch 16 it is **unmeasured**. The model has no vocabulary logits (9-output head), so memory is expected to be modest, but the smoke run must measure it. Fallback if OOM: `--batch-size 8 --grad-accum 2`.

**Command for the real experiment (only after the smoke test and approvals):** `bash hyperstack/train.sh --method qlora`. Pass nothing else: all other values are the frozen defaults. Do not pass `--epochs 3` (the example in `train.sh`), `--skip-dataset-verification` or `--max-train-rows`. The CLI default is `lora`; the trainer logs a warning for any other method.

**Synthetic smoke test (no real data, no `.env`)**
1. After provisioning (not yet approved): `PUSH_ENV` is off by default, so `bash hyperstack/remote.sh push` sends only code (never `.env`, secrets, keys or datasets); then `SKIP_DATA=1 bash hyperstack/remote.sh setup` builds the environment with no Supabase access and no dataset download (the public Qwen and tiny-model weights are still cached from Hugging Face), and `SKIP_DATA=1 bash hyperstack/check.sh --full` checks GPU, versions, a 4-bit bitsandbytes layer and the test suite.
2. `bash hyperstack/remote.sh smoke` (or `bash hyperstack/smoke_qlora.sh` on the VM) runs everything below and prints SMOKE PASSED or SMOKE FAILED. It first runs the full test suite and fails unless `test_train_eval_infer[qlora]` PASSED (a skip counts as a failure).
3. It generates synthetic splits with `hyperstack/make_synthetic_data.py` (3,000 train and 1,000 validation rows, 4% fraud so exact 20:1 is reachable, prompts padded to about 1,000 tokens, never the holdout, refuses `data/sft`), then trains the real Qwen/Qwen2.5-0.5B with `--method qlora --max-steps 30 --validate-every 10 --max-eval-rows 2000 --skip-dataset-verification` and the frozen defaults, sampling `nvidia-smi` memory every 2 s.
4. It evaluates on the synthetic validation split, samples rows, then `hyperstack/verify_smoke.py` checks the pass criteria below, reloads the adapter on the GPU, scores through the scorer, confirms an over-long prompt is rejected, and times scoring (rows per second, hence the cost of one 14,061-row validation check). `serve.sh` and a `/health` check remain manual.

**Expected outputs and pass criteria (smoke)**
- `output/<run>/` has `adapter/`, `sentinel_config.json`, `calibration.json`, `metrics_validation.json`, `interval_validation.json`, `train_log.json`; no `metrics_holdout.json`.
- `sentinel_config.json`: `method` qlora, `reason_head_trained` false, `dataset_verified` false (smoke only), sampling and token-length records present.
- `interval_validation.json`: checks every 10 steps, a `best_step`, a `restored_step`, and the final weights restored when worse; loss falls in `train_log.json`.
- The log line "Training done ... peak GPU memory" gives peak VRAM; record it with step time and time per validation check.
- `POST /score` returns `{results: [...], latency_ms}` where each result has the six keys of the course-template contract (`transaction_id, fraud_probability, decision, confidence, reason_codes, explanation`) with empty `reason_codes`; a prompt over 1,024 tokens returns 400. This is **not** the client's fixed contract (CRD §10.3, nine fields); see `docs/PROCESS_LOG.md` issue #25.
- **Fail** if QLoRA is skipped, falls back to CPU, the adapter will not reload, restore is not logged, or peak VRAM leaves no margin at batch 16.

**Extra gates for the real run:** manifest present on the VM and `dataset_verified: true` (train 72,050, validation 14,061); `token_lengths` max at most 1,024; sampling record 344 fraud + 6,880 genuine = 7,224 rows, genuine weight 8.3528; `data/sft` holds only train and validation; delete or hibernate the VM afterwards.

**Cost risk to measure:** each interval check scores all 14,061 validation rows (the cap is 20,000). Over about 904 steps that is about 9 checks, or roughly 126,000 forward-only validation rows against about 14,500 training samples. Decide after measuring whether to keep it or cap `--max-eval-rows` (a cap also changes the calibration set).

[Back to top](#top)

## Troubleshooting
| Symptom | Fix |
|---|---|
| `torch ... cannot use the GPU` | Driver too old for the CUDA build: pick a newer image or let `setup_vm.sh` fall back to an older CUDA build |
| CUDA OOM | `--batch-size 8 --grad-accum 2` (gradient checkpointing is on by default) |
| `train.sh` says a run is active | `tail -f output/last_train.log`, or `FORCE=1 bash hyperstack/train.sh` |
| Training logs "Training done" but no metrics | check `output/<run>/train.log`; evaluation follows training |
| Adapter will not load | Load under the same versions it was saved with (`requirements.txt`) |

Data residency (FR-ML-09): the original requirement is AWS Mumbai. Hyperstack is outside that environment, so no compliance with it is claimed. The data is synthetic; real payment data must not go to a cloud environment until authorization and residency are approved.

[Back to top](#top)
