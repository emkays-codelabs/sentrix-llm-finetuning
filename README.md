# sentrix-llm-finetuning

Fine-tuning and benchmarking of **SENTRIX-LM**, a language-model fraud scorer, against the client's existing XGBoost model. This is a course engagement in which the team acts as vendor to a fictional payments company (Nexora Payments; the specification documents still say "PayVista" and "Project SENTINEL"). **All data is synthetic.**

## 1. What is being built
SENTRIX-LM scores a card transaction and returns `ALLOW`, `REVIEW` or `BLOCK` with a fraud probability, reason codes and an explanation.
- **Model:** `Qwen/Qwen2.5-0.5B` as a sequence-classification model with a **9-output head** (output 0 = fraud, outputs 1-8 = reason codes R01-R08), fine-tuned with **LoRA** and **4-bit NF4 QLoRA** adapters.
- **The model advises, the policy decides.** The fraud probability always comes from the classification head, never from parsed text. Thresholds fitted on validation data turn it into ALLOW / REVIEW / BLOCK.
- **Go / no-go:** deploy the LLM only if it beats XGBoost by **+0.03 absolute PR-AUC** on the same requests; otherwise XGBoost scores and the LLM only explains.
- **Reason codes** are not trained yet (reason loss weight 0.0), so the service returns none.

## 2. Components
| Folder | What |
|---|---|
| `sentinel/` | the fine-tuning package: data loading, protocol, sampling, model, training, evaluation, inference |
| `hyperstack/` | GPU-VM scripts: setup, check, training launcher, serving, synthetic-data smoke test, verifier |
| `tests/` | offline CPU test suite for SENTRIX-LM (a tiny random Qwen2 stands in for the model) |
| `xgboost_benchmark/` | the client's XGBoost baseline: features, trainer, API, tests and the **existing trained artifacts** (model, meta, validation metrics). They are preserved and never retrained |
| `ui/` | Streamlit benchmark dashboard (stats, benchmark, live and batch tests) |
| `docs/` | requirements, fine-tuning process, runbook, data governance, specifications and the running process log |
| `Dockerfile.llm`, `docker-compose.yml` | serving images, for the later deployment step only |
| `check_repo_safety.py` | pre-commit safety check: run it before every commit |

## 3. How the data is handled
| Item | Value |
|---|---|
| Dataset | `sentinel-4f2d39e4323dd482`, version 1.0.0 (100K transactions); **not in this repository** |
| Splits (temporal) | train Jan-Oct 2025 (72,050 rows), validation Nov-Dec 2025 (14,061), holdout Jan-Feb 2026 (13,889) |
| Identity check | before training, a manifest check verifies the dataset id, version, files, sizes, hashes and row counts; a mismatch stops the run |
| Holdout | refused by a guard in every code path; only `python -m sentinel.evaluate --final --confirm-final-holdout` opens it, once per run. Thresholds and calibration come from validation only |

**Training population:** keep rows whose label was known by the cutoff (`label_available_at <= 2025-11-01`); keep every fraud row and exactly 20 genuine rows per fraud row, chosen by a deterministic SHA-256 ranking of `seed:transaction_id` (seed 42); weight fraud rows 1.0 and genuine rows by eligible-genuine / kept-genuine. On the real train split: 344 fraud + 6,880 genuine = 7,224 rows (genuine weight 8.3528).

## 4. Frozen training settings
Qwen2.5-0.5B; QLoRA 4-bit NF4 with double quantization; LoRA r=64, alpha=128, all linear layers, classification head trained fully; batch 16; learning rate 2e-4 (cosine, 5% warmup); 2 epochs; maximum prompt length 1,024 tokens (longer prompts are **rejected, never truncated**); weighted binary cross-entropy on the fraud logit; seed 42. QLoRA needs a CUDA GPU and has **no CPU fallback**. Every 100 steps the model scores the validation set; training stops after 3 checks without a 0.001 PR-AUC gain, and the **best weights are restored** before the adapter is saved. The values live in `sentinel/protocol.py` and the CLI defaults of `sentinel/train.py`; the real run is `bash hyperstack/train.sh --method qlora`. Details: [docs/model_training/FINE_TUNING_PROCESS.md](docs/model_training/FINE_TUNING_PROCESS.md).

## 5. The XGBoost baseline and the comparison
The XGBoost artifacts were trained under an **older protocol** (all rows, a different class weighting, no label cutoff), so a comparison with SENTRIX-LM has that limitation (issue #19 in the process log). A controlled comparison needs a later experiment with the shared 20:1 protocol. The baseline is preserved as it is. `xgboost_benchmark/artifacts/metrics_holdout.json`, a historical holdout report, is deliberately **not** in this repository.

## 6. Status
- **Verified on CPU, offline, with synthetic data and real train/validation metadata (read-only):** identity check, maturity filter, sampling and weights, weighted loss, length rejection, early stopping and restore, calibration and thresholds, serving responses, holdout isolation.
- **Not verified (needs the GPU):** 4-bit loading and bitsandbytes/torch compatibility, QLoRA training and restore, peak VRAM at batch 16 and 1,024 tokens, step time, validation-check cost, adapter reload under QLoRA. **No GPU run has happened, and model quality has not been measured.**
- **Not requested:** the synthetic smoke test (`hyperstack/smoke_qlora.sh`) is prepared but the owner has decided not to run it.
- **Open decisions:** Qwen revision SHA and dependency pins (the base revision is unpinned; only `transformers` and `peft` are pinned); data residency (the architecture specifies AWS Mumbai) and any transfer of real data to a GPU host; the cost of validating on all 14,061 rows about nine times; an adapter from the internal six-key `/score` response to the client's nine-field contract (issue #25).

## 7. Rules for this repository
- **Never commit:** `.env` or credentials, SSH keys (`.ppk`, `.pem`), real transaction data, dataset manifests, holdout files or reports, training outputs, checkpoints or weights, `sentinel_data/`. `.gitignore` covers them; `python check_repo_safety.py` verifies the working tree and what would be committed.
- **Real-data training is not approved** (residency, data transfer, Qwen SHA, pins). On a GPU VM use `SKIP_DATA=1` for setup and checks until it is.
- **Do not edit the baseline artifacts.** Do not tune thresholds or settings on holdout numbers.
- Keep the repository private; on the VM use a deploy key or a read-only token.

## 8. Getting started
```bash
python -m pytest tests -q                 # offline CPU suite (needs requirements.txt; downloads a tiny test model once)
python check_repo_safety.py               # before each commit
```
GPU VM steps (clone, setup, checks, optional smoke test, result collection, VM deletion): [docs/deployment/UPLOAD_AND_RUN.md](docs/deployment/UPLOAD_AND_RUN.md); runbook and checklist: [docs/deployment/HYPERSTACK.md](docs/deployment/HYPERSTACK.md). The VM is billed while it exists: stop or delete it when a stage is finished and before debugging a failure offline. Documentation index: [docs/README.md](docs/README.md); the running record is [docs/PROCESS_LOG.md](docs/PROCESS_LOG.md).
