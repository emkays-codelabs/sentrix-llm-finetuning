# SENTRIX-LM fine-tuning process (current state)

Written 2026-12-04 from the current code (`sentinel/`), not from earlier notes. It describes what the pipeline does now, what is verified and what is not. The running history, decisions and issues are in [../PROCESS_LOG.md](../PROCESS_LOG.md). No GPU run has happened yet.

## 1. What is trained
A fraud scorer: the base model **Qwen/Qwen2.5-0.5B** loaded as a sequence-classification model with a **9-output head** (output 0 = fraud, outputs 1-8 = reason codes R01-R08), fine-tuned with LoRA adapters. The fraud probability always comes from the head, never from parsed text. The model advises; the thresholds decide ALLOW, REVIEW or BLOCK.
The base model revision is **unpinned** (`BASE_REVISION = None`); the commit SHA lookup is not approved yet.

## 2. Data and governance
| Item | Value |
|---|---|
| Dataset | `sentinel-4f2d39e4323dd482`, version 1.0.0 (the 100K dataset); the 1M dataset is a separate experiment and is not used |
| Splits | train Jan-Oct 2025 (72,050 rows), validation Nov-Dec 2025 (14,061 rows), holdout Jan-Feb 2026 (never read by training) |
| Identity check | before training, `sentinel/dataset_identity.py` verifies the id, version, exact file set, byte size, SHA-256 and row count of train and validation against the manifest; any mismatch stops the run. The holdout is never opened. `--skip-dataset-verification` exists only for synthetic tests and is recorded as `dataset_verified: false` |
| Holdout | refused by `guard_split` everywhere; opened only by `python -m sentinel.evaluate --final --confirm-final-holdout`, once per run folder, after validation artifacts exist |

## 3. Training population
1. **Label maturity:** keep a train row only if `label_available_at <= 2025-11-01` (UTC, inclusive); a row without the timestamp is an error. The final run would use 2026-01-01.
2. **Exact 20:1 sampling** (`sentinel/sampling.py`): keep every mature fraud row; rank genuine rows by the SHA-256 of `seed:transaction_id` (seed 42, ties by id) and keep the lowest `20 x fraud`. The choice does not depend on row order.
3. **Inverse weights:** fraud 1.0; genuine = eligible genuine / kept genuine. No second class weight exists (`--pos-weight` was removed).
4. On the real train data (computed read-only on the local copy): 57,811 mature rows = 344 fraud + 57,467 genuine; sample = 344 + 6,880 = **7,224 rows**; genuine weight 8.3528; weight sum 57,811. Derived: about 452 steps per epoch and about 904 steps for 2 epochs at batch 16.

## 4. Prompts
Format `fmt-v1` (`[TXN] [CUST] [CTX] [HIST] [TASK]`), identical in training and serving. The limit is **1,024 tokens**; a longer prompt is **rejected**, never truncated, at training start (train and validation rows) and when scoring (HTTP 400). The run records the longest prompt. An earlier 4,000-row sample peaked at 534 tokens; the full audit happens at the first real run.

## 5. Model and optimisation
| Setting | Value |
|---|---|
| LoRA | r=64, alpha=128, dropout 0.05, all linear layers; the `score` head is trained fully (`modules_to_save`); base weights frozen |
| QLoRA (`--method qlora`) | 4-bit NF4, double quantization, compute dtype bf16 (fp16 if bf16 is unsupported), `prepare_model_for_kbit_training`; **requires CUDA and raises an error without it** |
| Default method | `lora`; the SENTRIX-LM experiment must pass `--method qlora` (a warning is logged otherwise) |
| Optimiser, schedule | `paged_adamw_8bit` (QLoRA) or `adamw_torch` (LoRA); learning rate 2e-4, cosine, warmup 5%, weight decay 0; trainable tensors kept in fp32 |
| Batch, epochs | batch 16, gradient accumulation 1, 2 epochs, gradient checkpointing on, seed 42 |
| Loss | weighted mean BCE on the fraud logit (weights above); **reason loss weight 0.0**, so the reason head is untrained and serving returns no reason codes (`reason_head_trained: false`) |

## 6. Validation during training
Every **100 steps** the model scores the validation rows (a stratified cap of 20,000, so all 14,061 rows) and computes PR-AUC of the raw fraud logit. **Early stopping:** stop after 3 checks without an improvement above 0.001; an invalid (NaN or infinite) metric aborts. A CPU snapshot of every trainable tensor (LoRA matrices **and** the classification head) is kept for the best check; at the end the final weights are also scored and the **best weights are restored before the adapter is saved**. `interval_validation.json` records the history, best step, restored step and stopping step. Cost note: about 9 checks of 14,061 rows each is more scoring than the training pass itself; the real cost is unmeasured.

## 7. After training
The run scores validation once more and writes: Platt calibration on the fraud logits, the REVIEW threshold (recall at least 0.85) and the BLOCK threshold (precision at least 0.70, never below REVIEW), and `metrics_validation.json`. Output folder `output/<run>/`: `adapter/` (LoRA weights, head, tokenizer), `sentinel_config.json` (settings, dataset identity, maturity, sampling, token lengths, interval summary), `calibration.json`, `metrics_validation.json`, `interval_validation.json`, `train_log.json`, `train.log`. There is no `metrics_holdout.json` unless the one-time final evaluation is run.

## 8. Serving contract (internal)
`POST /score` returns `{results, latency_ms}`; each result has six keys: `transaction_id, fraud_probability, decision, confidence, reason_codes, explanation`. This is the course-template contract, the same for SENTRIX-LM and XGBoost. It is **not** the client's fixed nine-field CRD/LLD contract; a gateway or adapter is required before deployment (issue #25).

## 9. How to run
| Stage | Command | Status |
|---|---|---|
| Offline tests (CPU) | `python -m pytest tests -q` | 86 passed, 1 skipped (QLoRA needs CUDA) |
| GPU smoke test, synthetic data | `SKIP_DATA=1 bash hyperstack/remote.sh setup`, then `bash hyperstack/remote.sh smoke` (30 steps, validation every 10, records VRAM, step time, scoring speed, versions in `output/smoke_env.txt`) | prepared, not run |
| Real run | `bash hyperstack/train.sh --method qlora` (nothing else: the rest are the frozen defaults) | not approved |
| Evaluate, sample | `python -m sentinel.evaluate --run output/<run> --split validation`; `python -m sentinel.infer --run output/<run> sample --split validation --n 5` | |

## 10. Verified and not verified
**Verified on CPU with synthetic data and real train/validation metadata:** identity check, maturity filter, exact sampling and weights, weighted loss, length rejection, early stopping and restore (including the head), calibration and thresholds, serving responses, holdout isolation.
**Not verified (needs the GPU):** 4-bit loading and bitsandbytes/torch compatibility, QLoRA training and restore, peak VRAM at batch 16 and 1,024 tokens, step time, validation-check cost, adapter save and reload under QLoRA, the real longest prompt. Model quality has not been measured at all.

## 11. Pending approvals
Hyperstack provisioning and GPU spend; Hyperstack for synthetic-only work; dependency pins; the Qwen revision SHA lookup; manifest and real-data transfer; Hyperstack data residency (the architecture requires AWS Mumbai).
