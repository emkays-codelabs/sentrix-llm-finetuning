# SENTRIX AI: process log

Append-only record of what was done, why, and what the tests showed. Newest entry last. Nothing here claims GPU results: no GPU training has been run and the holdout has not been read.

## Standing rules (from the project owner)

- No holdout access (rows or metrics) outside the explicit final evaluation; no Hyperstack provisioning, data transfer, GPU training, dependency installs, deletions, commits or pushes without approval.
- Historical XGBoost artifacts (`xgboost_benchmark/artifacts/`) are never overwritten; retraining goes to a new folder.
- Approved 2026-12-04: **20:1 deterministic genuine-to-fraud sampling with inverse sampling weights for both models, `scale_pos_weight = 1.0`**, label cutoff 2025-11-01, reason loss weight 0.0 (untrained reason predictions are never shown as reason codes). The Qwen revision SHA lookup is **pending approval**.

---

## Issues register

Status: FIXED (code and tests), OPEN (planned for Batch 2), PENDING (needs owner approval).

| # | Issue found | Where | Status |
|---|---|---|---|
| 1 | Holdout scored on every training run | `sentinel/train.py`, `xgboost_benchmark/train.py` | FIXED (Batch 1) |
| 2 | Evaluate, sample and latency commands defaulted to the holdout | `sentinel/evaluate.py`, `sentinel/infer.py` | FIXED (Batch 1) |
| 3 | XGBoost `/samples` defaulted to holdout; `/stats` served holdout metrics | `xgboost_benchmark/server.py` | FIXED (Batch 1) |
| 4 | Dashboard Overview, Benchmark and Batch Test showed holdout results | `ui/app.py`, `ui/client.py` | FIXED (Batch 1) |
| 5 | VM scripts required holdout files and read holdout metrics | `hyperstack/check.sh` | FIXED (Batch 1) |
| 6 | Untrained reason head would present random output as reason codes | `sentinel/infer.py` | FIXED (Batch 1) |
| 7 | XGBoost retraining could overwrite the committed baseline | `xgboost_benchmark/train.py` | FIXED (Batch 1) |
| 8 | XGBoost and LLM use different sampling and weighting | both trainers | FIXED in code (Batch 2) for SENTRIX-LM and the XGBoost trainer; the **existing XGBoost baseline was NOT retrained** (owner decision), so the two models are compared under different protocols (see limitation below) |
| 9 | No label-maturity cutoff in either trainer | both trainers | FIXED (Batch 2) |
| 10 | No dataset identity or manifest check | both trainers | FIXED (Batch 2); real local train+validation verified |
| 11 | LLM defaults differ from the frozen configuration | `sentinel/train.py` | FIXED (Batch 2) |
| 12 | Prompts are silently truncated at `max_length` | `sentinel/train.py`, `sentinel/model.py` | FIXED (Batch 2: rejected over 1,024 tokens, also when serving) |
| 13 | No early stopping and no best-adapter restore | `sentinel/train.py` | FIXED (Batch 2) |
| 14 | Qwen base-model revision is not pinned | `sentinel/protocol.py`, `--revision` | PENDING (SHA lookup needs approval; plumbing is ready) |
| 15 | `requirements.txt` has loose pins (`torch>=2.4`, `accelerate>=1.0`, `bitsandbytes>=0.45`) | `requirements.txt` | OPEN (changing it needs approval) |
| 16 | The committed XGBoost baseline folder contains a pre-existing `metrics_holdout.json` | `xgboost_benchmark/artifacts/` | NOTED (API no longer reads it; file not opened) |
| 17 | The older docs mention `sentinel_ft` and the removed controls | `docs/decisions/CANONICAL_CONSOLIDATION.md` (banner added) | NOTED (documentation cleanup deferred) |
| 18 | Manifest is git-ignored (`data/`) and `hyperstack/remote.sh push` does not copy it; identity verification on the VM needs it | `.gitignore`, `hyperstack/` | OPEN (needed before the GPU phase; transfer needs approval) |
| 20 | Hash sampling gave about 20:1, not exactly 20:1 (real data: 19.75:1) | `sentinel/sampling.py` | FIXED: owner approved exact hash-ranked sampling; implemented and tested (see entry below) |
| 22 | (prepared 2026-12-04, see entry below) `setup_vm.sh` requires a filled `.env` and downloads real data; `remote.sh push` copies `.env` and not the manifest or `xgboost_benchmark/` | `hyperstack/` | FIXED for the smoke stage (`SKIP_DATA=1`, no `.env` push); the manifest transfer for the real run is still unapproved |
| 23 | Two Batch 2 tests read `xgboost_benchmark/` files that `remote.sh push` does not copy, so `check.sh --full` would fail them on the VM | `tests/test_batch2.py` | FIXED (they skip when the folder is absent) |
| 24 | Each interval check scores all 14,061 validation rows (about 9 checks), possibly more compute than training itself | `sentinel/train.py` | OPEN (measure first; no change unless the owner decides) |
| 25 | `/score` contract differs from the client's fixed contract (CRD §10.3, LLD §4.1) | `sentinel/infer.py`, `xgboost_benchmark/server.py`, README | OPEN: owner decision (see entry below); does not block the smoke test |
| 21 | Hyperstack data residency, GPU expenditure, VRAM fit of batch 16 x 1,024 tokens | GPU phase | PENDING (approvals / measurement) |
| 19 | Existing XGBoost baseline and SENTRIX-LM use different training protocols | `xgboost_benchmark/artifacts/` | NOTED limitation; a controlled comparison needs a new XGBoost run later |

---

## 2026-12-04: repo reset to the instructor's layout

- The folders were replaced: `sentinel_ft/` and `configs/` are gone; the canonical package is now `sentinel/` (instructor's template). `CLAUDE.md`, `docs/README.md`, `docs/deployment/HYPERSTACK.md`, `docs/components/xgboost_benchmark.md`, `docs/data_governance/reason_codes.md`, `docs/requirements/PROJECT_REQUIREMENTS.md` and `projecttree.md` were updated to the new layout (documentation only).
- Full read of the project found the issues that Batch 1 and 2 address: the holdout was scored by default (training, evaluate, sample, XGBoost `/samples`, dashboard), XGBoost and the LLM used different sampling and weighting, the frozen LLM settings were not the defaults, prompts were truncated silently, and there was no dataset-identity check, early stopping or best-adapter restore.

## 2026-12-04: Batch 1, holdout protection and shared protocol

**Goal:** ordinary training, evaluation, serving and the dashboard can never read the holdout; both models share one protocol.

| Step | What changed | Why |
|---|---|---|
| 1 | New `sentinel/protocol.py` (stdlib only): dataset id/version, splits, 20:1 sampling, inverse weighting, `scale_pos_weight` 1.0, cutoffs, frozen LLM values, `HoldoutAccessError`, `guard_split` | one source of truth for both models |
| 2 | `sentinel/data.py`: `load_split` and `download_split` call `guard_split`; `python -m sentinel.data` downloads train and validation only | the holdout can only be loaded with `allow_holdout=True` |
| 3 | `sentinel/train.py`: holdout scoring and `--skip-holdout` removed; defaults from protocol (base `Qwen/Qwen2.5-0.5B`, `--revision` None, reason weight 0.0); `sentinel_config.json` records `revision` and `reason_head_trained` | training uses train, calibrates on validation only |
| 4 | `sentinel/model.py`: `revision` passed through tokenizer and base-model loading | prepares SHA pinning without a lookup |
| 5 | `sentinel/evaluate.py`: `evaluate_run` defaults to validation and refuses the holdout; new `final_eval` (needs `--final --confirm-final-holdout`, validation artifacts first, writes `holdout_lock.json` before reading, refuses a second run) | the single explicit holdout pathway |
| 6 | `sentinel/infer.py`: `/stats` returns validation only plus `metrics_scope`; `sample` and `latency` use validation; `to_response` returns no reason codes when the reason head is untrained | untrained output is not evidence |
| 7 | `xgboost_benchmark/data.py, train.py, server.py`: same guard (local copy: its Docker image has no `sentinel` package); training never loads the holdout; `--final --confirm-final-holdout`; refuses to overwrite an existing model folder; `/samples` defaults to validation (holdout 403, others 422); `/stats` validation only | baseline preservation and holdout isolation |
| 8 | `ui/app.py, client.py`: every KPI, table, chart and the Batch Test use validation or train; no holdout selector; `client.samples` refuses the holdout | dashboard never shows holdout |
| 9 | `hyperstack/check.sh, setup_vm.sh`: no holdout file or metrics checks; model cache is `Qwen/Qwen2.5-0.5B` | scripts match the new rules |

**Tests (main suite, Python 3.14 CPU, offline):** `tests/test_holdout_isolation.py` added (15 tests: guard, poisoned-metrics file, CLI refuses `--split holdout`, final eval gate and lock, untrained reason codes, protocol values, train defaults); `tests/test_smoke_train.py` updated (no `metrics_holdout.json` after training; stats has validation only; reason codes empty; final evaluation runs once on synthetic data and refuses a second time).
Result: `python -m pytest tests -q` → **30 passed, 1 skipped** (the skip is QLoRA, which needs CUDA).
One of my own tests was too loose (matched docstrings); tightened to real call sites.

**Tests (XGBoost and dashboard, scratch environment `xgbvenv`, Python 3.12):**
- `xgboost_benchmark/tests/test_holdout_isolation.py` (13 tests): training works with no holdout folder; `--final` needs `--confirm-final-holdout` and writes a lock; a second final run and any overwrite of an existing model folder are refused; the historical `artifacts/` folder is protected; `/samples` defaults to validation, holdout returns 403, unknown split 422; `_split_rows("holdout")` raises; `/stats` ignores a poisoned `metrics_holdout.json`; the local protocol copy equals `sentinel/protocol.py`.
- `xgboost_benchmark/tests/test_xgb.py` assertions flipped (no holdout metrics after training; `/stats` has validation only).
- `ui/tests/test_dashboard_holdout.py` (4 tests): no quoted "holdout" in `app.py`, the client refuses holdout samples, offline render offers no holdout option.
- Results: XGBoost suite **16 passed**; UI suite **5 passed, 1 skipped** (live-service test, needs `UI_TEST_*` env vars).

**Checks:** `git status` shows no change under `xgboost_benchmark/artifacts/` (the historical baseline); I did not edit `requirements.txt` or `Dockerfile.llm` (git shows both as modified against the first commit because of the pasted instructor folders); no holdout rows or metrics file were read (all tests use synthetic data; the poisoned file is a synthetic marker). New tests were not run against the old code to watch them fail; they are written so the old behaviour (holdout scoring, holdout default, holdout widgets) violates them.

**Not done in Batch 1 (Batch 2):** 20:1 hash sampling with inverse weights in both trainers (the protocol constants exist but are not wired), `scale_pos_weight` 1.0 in XGBoost, dataset identity/manifest check, label-maturity cutoff, frozen LLM settings (r=64, alpha=128, max length 1024, 2 epochs), reject-not-truncate, interval validation with early stopping, best-adapter restore, QLoRA-needs-CUDA check beyond the existing error, retraining XGBoost into a new folder.

**Open items needing the owner:** Qwen revision SHA lookup (approval pending); the committed `xgboost_benchmark/artifacts/` contains a pre-existing `metrics_holdout.json`, which the API no longer reads and which was not opened.

## 2026-12-04: owner clarification to Batch 2

The owner confirmed the existing XGBoost model in `xgboost_benchmark/artifacts/` is already trained: **do not retrain it as part of Batch 2**, preserve it as the historical benchmark, and focus Batch 2 on SENTRIX-LM. A new XGBoost model under the 20:1 protocol is a possible later, separate controlled-comparison experiment.
**Limitation (must accompany any comparison):** the existing XGBoost baseline was trained on all rows with `scale_pos_weight` = sqrt(neg/pos), no maturity cutoff and no identity check; SENTRIX-LM is trained with 20:1 hash sampling, inverse weights, the 2025-11-01 maturity cutoff and an identity check. Differences in PR-AUC therefore mix model and protocol effects, and the +0.03 go/no-go is weaker evidence than a matched comparison.
I had already made the XGBoost trainer (`xgboost_benchmark/train.py`) follow the shared protocol; it is code only, nothing was run to retrain, and it still refuses to write into an existing model folder. It stays as optional preparation for the later experiment; it can be reverted if the owner prefers.

## 2026-12-04: Batch 2, training consistency for SENTRIX-LM

| Step | What changed | Why |
|---|---|---|
| 1 | `sentinel/dataset_identity.py` (new): checks dataset id and version, exact file set, byte size, SHA-256 and row count (train 72,050, validation 14,061) against the manifest, train and validation only; the holdout is refused and never opened. CLI: `python -m sentinel.dataset_identity verify` | the model must be trained on the approved dataset |
| 2 | `sentinel/sampling.py` (new): `mature_rows` (label_available_at <= cutoff, error on a missing timestamp) and `sample_training_rows` (SHA-256 of seed:transaction_id, keep all fraud, genuine kept with p = 20*fraud/genuine, genuine weight 1/p) | deterministic, order-independent, shared by both trainers |
| 3 | `sentinel/encoding.py` (new) and `sentinel/model.py::predict_logits`: over-length prompts raise `PromptTooLongError` (a `ValueError`, so serving returns 400) instead of truncating | truncation silently drops [HIST] and [TASK] |
| 4 | `sentinel/interval_validation.py` (new): validation PR-AUC every 100 steps, early stopping (patience 3, min delta 0.001), invalid metric aborts, in-memory CPU snapshot of trainable weights, restore best (also when the final weights are worse) before saving | best adapter, not last |
| 5 | `sentinel/train.py`: protocol defaults (r=64, alpha=128, length 1024, 2 epochs, batch 16, lr 2e-4, 20:1, cutoff 2025-11-01, reason weight 0.0); identity check before loading (`--skip-dataset-verification` only for synthetic tests, recorded as `dataset_verified: false`); maturity, then sampling; weighted-mean BCE with no `pos_weight` (`--pos-weight` removed); reason loss skipped at weight 0 and reason metrics omitted when untrained; writes `interval_validation.json`; run metadata records identity, maturity, sampling, token lengths | one reproducible protocol |
| 6 | `sentinel/data.py`: rows carry `label_available_at`; `balance` removed (replaced by hash sampling) | |
| 7 | `xgboost_benchmark/train.py` and `data.py`: same identity, maturity, sampling and weights, `scale_pos_weight` fixed 1.0 (other values rejected before writing), still no overwrite of an existing model folder. **Not run**; see the clarification above | optional preparation |

**Tests:** `tests/test_batch2.py` (32 tests: identity pass/tamper/extra/missing/rows/id/version/no manifest/holdout refused; maturity cutoff inclusive and strict; sampling deterministic, order independent, inverse weights recover the natural mix, scarce-genuine case, no-fraud error; frozen defaults; QLoRA NF4 + double quant and a clear error without CUDA; weighted loss; over-length rejection in training and scoring; early stopper patience/min delta/invalid metric; best-weight restore and shape check; callback stops early and restores best; `/score` keys equal in both servers) and `xgboost_benchmark/tests/test_batch2_xgb.py` (5 tests). Existing fixtures now carry `label_available_at` and smoke runs pass `--skip-dataset-verification`.
Results: main suite **61 passed, 1 skipped** (QLoRA needs CUDA); XGBoost suite **21 passed**; UI suite **5 passed, 1 skipped**.
**Real-data check (read-only, train and validation only):** `python -m sentinel.dataset_identity verify` passed against the approved manifest (train 72,050 rows, validation 14,061). Applying the cutoff to the real train metadata gives 57,811 mature rows (344 fraud), and 20:1 sampling keeps 7,139 rows (keep probability 0.1197, weight sum 57,101).
**Checks:** no holdout rows or metrics were read; `xgboost_benchmark/artifacts/` shows no change in `git status`; no installs, deletions, transfers, GPU use, commits or pushes.

**Not verified / remaining gaps:** no GPU run, so VRAM, speed, QLoRA compatibility and the real 1,024-token length distribution are unmeasured (the first smoke run must report the longest prompt); the best-weights snapshot is a CPU copy of all trainable tensors, which for r=64 is a few hundred MB and its cost on the VM is unmeasured; validation uses the stratified cap (`--max-eval-rows` 20,000, so all 14,061 rows); new tests were not run against the old code to watch them fail.

**Approvals still needed:** Qwen revision SHA lookup (#14); tightening `requirements.txt` pins (#15); getting the manifest onto the VM (#18) and Hyperstack data residency (still NOT APPROVED); whether to keep or revert the XGBoost trainer change; a later controlled XGBoost retrain (#19).

## 2026-12-04: documentation cleanup (text only)

Stale statements removed or corrected after Batches 1 and 2: `CLAUDE.md` (holdout is no longer scored per run; new modules; XGBoost baseline limitation), `docs/README.md` (gaps table), `docs/deployment/HYPERSTACK.md` (no holdout download or metrics, validation commands, manifest must be on the VM), `docs/components/xgboost_benchmark.md`, `xgboost_benchmark/README.md`, `docs/components/ui.md`, `ui/README.md`, root `README.md` (validation commands and Overview wording; the old holdout PR-AUC figure for the committed baseline is now described as historical), `projecttree.md` (new modules and tests). `docs/decisions/CANONICAL_CONSOLIDATION.md` is left as a historical record with its banner. The root README's mangled `uiun_service.ps1` text was already absent. No code, tests or artifacts changed; nothing deleted.
Not cleaned: the course-delivery claims in the README (timings such as "about 5 min train") are unmeasured and left as written by the instructor template.

## 2026-12-04: owner review of Batch 2 (provisionally accepted)

The owner accepted Batch 2 provisionally and asked for four verification points. Results:

1. **QLoRA/LoRA configuration (checked in code; the QLoRA path itself cannot run without CUDA):** 4-bit NF4 and double quantization are set in `sentinel/model.py` (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, asserted by a test); LoRA r=64, alpha=128 are the CLI defaults (asserted by a test); reason loss weight defaults to 0.0 (asserted); QLoRA raises a clear error without CUDA (asserted). On a tiny model with the LoRA path, the trainable tensors are only the LoRA matrices and the `score` head, all base tensors frozen. **Caveats:** (a) the CLI default method is `lora` (instructor flow: LoRA first, then `--method qlora`), so QLoRA is used only when asked for; the LoRA path may run on CPU by design (tests), the "no CPU fallback" rule applies to QLoRA only; (b) with reason weight 0.0 the 8 reason outputs still exist but get no gradient; (c) QLoRA's `prepare_model_for_kbit_training` and 4-bit behaviour are unverified until a GPU run.
2. **7,139 sampled rows (explained, real train data, mature rows at 2025-11-01):** 57,811 mature rows = 344 fraud + 57,467 genuine. The sampler keeps each genuine row independently with p = 20 x 344 / 57,467 = 0.11972, so the genuine count is random around 6,880 (sd about 78); the deterministic hash fixed it at **6,795**, which is 1.1 sd low. 344 + 6,795 = 7,139; the ratio is 19.75:1, not 20.00:1. Weights: fraud 1.0, genuine 8.3528 (= 1/p). Weighted genuine 56,757 vs true 57,467 (-1.2%); weighted fraud rate 0.6024% vs true 0.5950%. The weighting is unbiased in expectation, but the result is not exactly 20:1. An exact alternative (keep the 6,880 genuine rows with the lowest hash; weight = 57,467 / 6,880) is deterministic and exact; it was **not** implemented because the approved design was probability-based. Owner decision needed (#20).
3. **XGBoost:** baseline preserved, not retrained; trainer changes are optional preparation. Agreed.
4. **GPU memory:** batch 16 x 1,024 tokens is approved but unproven; the GPU smoke test must measure peak VRAM, step time, the real longest prompt and QLoRA behaviour. Not started.

Remaining approvals: Qwen SHA lookup; dependency pins; manifest transfer; Hyperstack data residency (the architecture requires data and training inside the client's AWS Mumbai region; Hyperstack is not approved as a substitute); GPU expenditure.

## 2026-12-04: Batch 2 verification report (owner request); no code changed

- Head and adapter restore verified on a real PEFT model (tiny Qwen2, LoRA path): the trainable set is 28 LoRA tensors plus `score.modules_to_save.default.weight`; after perturbing all of them, `BestWeights.restore` returned all 29 to the captured values. Restore runs in the callback's `on_train_end`, before `save_pretrained`. Not verified: the same on the 4-bit QLoRA path (needs CUDA).
- `git diff HEAD -- xgboost_benchmark/artifacts` shows no difference: the baseline and its artifacts are untouched. The shared-protocol XGBoost trainer is kept and was not run on real data.
- Git: still the single commit `8f9b3e9`; no commit or push was made, and the owner confirmed none is wanted. No holdout rows or metrics, GPU, data transfer or dependency install occurred. `requirements.txt` and `pyproject.toml` differ from HEAD only because of the pasted instructor folders.
- Stopped, awaiting owner approval.

## 2026-12-04: issue #20, exact 20:1 hash-ranked sampling (owner-approved)

**Decision:** replace independent probability-based genuine sampling with exact 20:1 deterministic hash-ranked sampling, shared by SENTRIX-LM and the optional future matched XGBoost experiment.
**Implementation (`sentinel/sampling.py`):** all mature fraud rows are kept; genuine rows are ranked by the 256-bit SHA-256 of `seed:transaction_id` (ties by transaction id) and the lowest `20 x fraud` are kept, so the choice does not depend on row order; fraud weight 1.0, genuine weight = eligible genuine / kept genuine; fewer genuine rows than requested keeps them all at weight 1.0; `genuine_per_fraud` 0 keeps everything; no fraud or duplicate transaction ids raise an error. The maturity filter still runs first (cutoff 2025-11-01). The sampling record now stores `selection`, `genuine_keep_fraction`, `genuine_weight`, `fraud_weight` instead of `keep_probability`. The earlier Batch 2 numbers (6,795 genuine, 7,139 rows) describe the superseded sampler.
**Real train data (read-only, train only):** 57,811 mature rows -> 344 fraud + 6,880 genuine = **7,224 rows, exactly 20:1**; genuine weight 8.3528 (= 57,467 / 6,880), fraud weight 1.0, weight sum 57,811.0 (equal to the mature population); the result is identical when the rows are reversed.
**Tests:** `tests/test_batch2.py` sampling section rewritten: exact ratio and class counts, lowest-hash choice, determinism, order independence, seed changes the choice, exact weights and weight sum, the reported 344 / 57,467 arithmetic (7,224), scarce genuine rows, exact boundary, fraud-only, ratio 0, duplicate ids, maturity applied before counting; the XGBoost meta test now checks exact 3:1. Results: main suite **66 passed, 1 skipped**; XGBoost suite **21 passed**; UI suite **5 passed, 1 skipped**. `xgboost_benchmark/artifacts/` unchanged versus HEAD; the XGBoost trainer was not run.
**QLoRA must be explicit:** the CLI default is still `--method lora` (instructor flow, and the offline tests use it). The SENTRIX-LM GPU experiment must pass `--method qlora`; `sentinel.train` now logs a warning for any other method, and the QLoRA CUDA requirement and all holdout protections are unchanged. No holdout, GPU, transfer, install, deletion, SHA lookup, commit or push.

## 2026-12-04: record of discussions and review points (owner messages and my answers)

| # | Owner point | Outcome |
|---|---|---|
| 1 | Batch 1 reviewed and approved | Holdout protection and shared protocol accepted |
| 2 | Clarification: the XGBoost model is already trained; do not retrain it; focus Batch 2 on SENTRIX-LM; document that the two models use different protocols | Agreed. Limitation recorded (issue #19). The protocol-aligned XGBoost trainer stays as optional preparation and is never run now |
| 3 | Batch 2 provisionally accepted; four checks before GPU (QLoRA settings, the 7,139 count, keep the XGBoost baseline, GPU memory unproven) | Answered in the "owner review" and "verification report" entries: settings confirmed in code, 7,139 explained as a random outcome of independent sampling (19.75:1), memory deferred to the smoke test |
| 4 | Verification report request (five points) | Done; head and adapter restore tested on a real PEFT model; baseline unchanged versus HEAD; no holdout, GPU, transfer, install or commit |
| 5 | "Don't commit or push" (repeated) | Followed; the repo is still at commit `8f9b3e9` |
| 6 | Decision on #20: exact 20:1 deterministic hash-ranked sampling, weight = eligible genuine / selected genuine; the GPU experiment must explicitly use `--method qlora` | Implemented and tested (see the #20 entry): 344 fraud + 6,880 genuine = 7,224 rows on the real data; trainer warns for any non-qlora method |
| 7 | Exact sampling approved; preserve all Batch 1 and 2 controls; no further pipeline changes unless a defect is found; prepare a GPU-readiness checklist | Checklist added to `docs/deployment/HYPERSTACK.md`; one defect found and fixed in tests only (#23) |
| 8 | "Record everything, discussions and review points" | This entry; the log is the single running record |

**Findings during checklist preparation (instructor scripts vs our changes):** (a) `setup_vm.sh` needs a filled `.env` and downloads the real data, so it cannot run a data-free smoke stage as written (#22); (b) `remote.sh push` copies `.env` (Supabase credentials), not the manifest, and not `xgboost_benchmark/` (#22, #23); (c) `check.sh --full` runs the whole test suite, which on a CUDA machine also runs the QLoRA smoke test that is skipped on this CPU machine, so it is the first real QLoRA evidence; (d) `check.sh` does not check for the manifest; (e) the interval-validation cost (#24); (f) bitsandbytes/torch compatibility is unverified (#15). The comment in `train.sh` suggests `--epochs 3`, which conflicts with the frozen 2 epochs.

**Pending approvals before the first GPU experiment**
- *For a synthetic smoke stage:* GPU spend and provisioning; pushing code without `.env`; a script change (data-free setup) and a small synthetic-data generator, or manual steps.
- *Before the real-data run:* Hyperstack data residency (the architecture requires AWS Mumbai; Hyperstack is not approved as a substitute); manifest transfer; real data download; Qwen revision SHA lookup; dependency pins (after the smoke run); decision on #24.
- Test results after the test-only fix: `tests/test_batch2.py` 37 passed. No holdout, GPU, transfer, install, deletion, SHA lookup, commit or push.
- **Test flake noted:** one run of `test_train_eval_infer[lora]` failed with a `requests` error (the Hugging Face hub was unreachable while loading the cached tiny model). It passed on rerun, and the full suite passed offline with `HF_HUB_OFFLINE=1` (66 passed, 1 skipped). Not a code defect; with no network the tiny-model tests need `HF_HUB_OFFLINE=1` or a warm cache to be deterministic.

## 2026-12-04: API contract discrepancy check (owner request: "check the project documents")

The owner said the documented `/score` contract has five keys (`fraud_probability, decision, confidence, reason_codes, explanation`) and asked me to confirm the implementation before testing. Sources read: `sentinel/infer.py`, `xgboost_benchmark/server.py`, the smoke test, README, and the text of the CRD and LLD `.docx` files (read-only; the other `.docx` files have no response schema).

| Source | Fields |
|---|---|
| **Implementation, SENTRIX-LM and XGBoost** (`RESPONSE_SCHEMA_KEYS`, enforced by `validate_response` and by the smoke test over real HTTP) | **6**: `transaction_id, fraud_probability, decision, confidence, reason_codes, explanation`. The HTTP body is `POST /score` -> `{"results": [one object per transaction], "latency_ms": <batch total>}` |
| Root README (line 15) | the same 6 |
| **CRD §10.3 and LLD §4.1 (client contract, "fixed; changes need product-owner approval")** | **9**: `transaction_id, fraud_probability, decision, risk_level, reason_codes, explanation, decision_source, model_version, latency_ms`; endpoint `POST /v1/fraud/score` (mTLS plus bearer token); request in the CRD's raw transaction fields, not a prompt |
| A five-key contract (the owner's list) | **not found in any repo document I read**; it equals our six minus `transaction_id`. If it comes from the instructor's material (for example the transcript), tell me where |

**Confirmed:** the "six keys" in my checklist were right for the implementation; `transaction_id` is returned and validated. **Discrepancies with the CRD/LLD (not fixed):** `confidence` is ours and not in the CRD; `risk_level`, `decision_source`, `model_version` and the per-call `latency_ms` are missing; the path, authentication (X-API-Key, not mTLS) and request shape differ; the CRD's `explanation` is nullable; and the CRD decision policy (ALLOW below 0.60 with a MEDIUM band, REVIEW 0.60-0.84, BLOCK from 0.85) differs from our thresholds, which are fitted on validation (recall 0.85 for REVIEW, precision 0.70 for BLOCK). The approved Batch 2 requirement ("identical `/score` contract for both models") is met; the client's external contract is not, and would need a gateway or adapter layer in the deployment phase.
**Decision needed from the owner:** treat the six-key contract as the course-template experiment contract (recommended for the first GPU run, since it needs no change), or align both servers with CRD §10.3 first. No code was changed. The smoke criteria in `HYPERSTACK.md` now say "six keys of the course-template contract".

## 2026-12-04: owner decisions on the API contract and GPU smoke-test preparation

**Owner decisions:** (1) the six-key contract is approved for the GPU experiment and stays unchanged; it is the internal course-template contract, not the client's. (2) The CRD/LLD nine-field contract is preserved: before deployment a gateway or adapter must expose `POST /v1/fraud/score`, nine response fields, mutual TLS and the service token, the client's decision policy and the raw transaction request schema; validation-fitted thresholds must not replace the client's policy. (3) Both servers unchanged; **issue #25 stays open until the adapter exists and is verified.** Approved preparation: data-free setup, synthetic-data generator, smoke-test implementation, code push excluding `.env`. **Not approved:** Hyperstack provisioning and GPU spend, real-data transfer and training, Hyperstack data residency.

**What was implemented (offline only; nothing was run on a GPU):**
| File | Change |
|---|---|
| `hyperstack/setup_vm.sh` | `SKIP_DATA=1` installs the environment with no `.env`, no Supabase access and no dataset download |
| `hyperstack/check.sh` | `SKIP_DATA=1` skips `.env`, dataset and manifest checks; without it a missing manifest is reported; `--full` adds a 4-bit bitsandbytes layer test on the GPU |
| `hyperstack/remote.sh` | `push` no longer sends `.env` (only with `PUSH_ENV=1`) and excludes secrets, keys, `sentinel_data`, `supabase_db_kit` and `*.jsonl.gz`; `setup` passes `SKIP_DATA`; new `smoke` command |
| `hyperstack/make_synthetic_data.py` (new) | synthetic train and validation only, `SYN_*` ids, 4% fraud, prompts padded to about 1,000 tokens (cap 1,024), deterministic, refuses `data/sft` |
| `hyperstack/smoke_qlora.sh` (new) | runs the full suite and fails unless the QLoRA test PASSED (a skip fails), generates data, trains the real Qwen2.5-0.5B with `--method qlora --max-steps 30 --validate-every 10` and the frozen defaults, samples `nvidia-smi` memory every 2 s, evaluates, then verifies |
| `hyperstack/verify_smoke.py` (new) | checks artifacts, no holdout files, method, frozen settings, exact 20:1, token length, several validation checks with best step restored, finite loss, peak memory logged, VRAM within 90% of the card, step time; on the GPU it reloads the adapter, scores, rejects an over-long prompt and times scoring |
| `tests/test_gpu_prep.py` (new, 17 tests) | scripts parse, `SKIP_DATA` guard, push excludes, smoke script constraints, generator (schema, determinism, refusal, exact 20:1 on its output), verifier on a CPU LoRA stand-in run (pass and fail cases) |

**Results:** main suite **83 passed, 1 skipped** (the QLoRA test; it skips here because there is no CUDA, so item 6 of the owner's plan, confirming that it runs, can only be checked on the VM and `smoke_qlora.sh` enforces it); XGBoost suite 21 passed; UI suite 5 passed, 1 skipped. Baseline artifacts unchanged versus HEAD. No holdout, GPU, provisioning, data transfer, dependency install, SHA lookup, commit or push.
**Incident (my error, no damage):** a nested `EOF` inside a shell heredoc ended it early and the rest of my edit script ran as shell commands (it started an ImageMagick `import` and produced binary output). I stopped the job, confirmed by `git status` and `ls` that no file had changed and no stray file was created, and redid the edits from a script file. Two of my own new tests then failed for test-only reasons (a Windows path passed to bash; a log level) and were fixed.
**Not verified (needs the GPU):** the QLoRA path, VRAM, step time, validation cost, `check.sh` and `smoke_qlora.sh` themselves (only syntax-checked, and their text asserted by tests), and bitsandbytes/torch compatibility.

## 2026-12-04: review of the smoke-test preparation and the GPU decision

**Owner review:** accepted: data-free setup, safe remote push, synthetic data generator, CPU test results. Accepted pending GPU execution: the QLoRA smoke script and verifier. Not yet established: actual GPU readiness. Unchanged: six-key API contract; the client nine-field adapter remains pending (issue #25).
**Two separate decisions still pending:** (1) Hyperstack provisioning and GPU spend; (2) Hyperstack as a location for *synthetic-only* experimentation. The second does not authorize real transaction data transfer; Hyperstack remains outside the client's approved AWS Mumbai production architecture.
**Owner's gates before any real data:** QLoRA runs without skipping; 4-bit quantization works; batch 16 fits with VRAM margin; training and validation work; adapter save and reload succeed; the verifier passes; GPU performance and cost are recorded.
**My additions (proposed, not implemented):** write both approvals with an exact scope (one VM, a time and cost cap, delete at the end, only port 22 open, code without `.env` plus public model weights only); have `smoke_qlora.sh` save `pip freeze`, the driver and GPU details to `output/smoke_env.txt` so the tested versions become the candidate pins for issue #15 (small script change, needs approval); record that the Qwen base is unpinned during the smoke test, so the result is not evidence for the real run's exact revision (SHA lookup before the real run); stop or delete the VM before debugging a failure; treat padded 1,000-token synthetic prompts as a conservative worst case for memory and speed (real prompts peaked at 534 tokens in a sample); the smoke test proves mechanics, not model quality, and may not exercise a real restore on QLoRA (covered by CPU unit tests); ask the client or product owner early about the real-data training environment (AWS Mumbai vs Hyperstack) so the workflow is not built on an assumption.
No code change, provisioning, transfer, install, commit or push.

## 2026-12-04: final GPU smoke-test preparation (environment record and boundaries)

**Owner instruction:** make only these changes: `smoke_qlora.sh` records the environment to `output/smoke_env.txt`; `docs/deployment/HYPERSTACK.md` states the boundaries; frozen QLoRA settings and test criteria unchanged; no provisioning, GPU, installs, downloads, transfers, SHA lookup, `.env` edits, deletions, commit or push.
**Changes:** (1) `hyperstack/smoke_qlora.sh`: new step `[0/5]` after `mkdir -p output` writes `output/smoke_env.txt` with the Python version, PyTorch version and CUDA build, CUDA availability, GPU model and total VRAM as torch sees them, versions of transformers, peft, accelerate, bitsandbytes, scikit-learn, numpy and safetensors, the NVIDIA driver, GPU name and total memory from `nvidia-smi`, and `pip freeze` (editable installs excluded and any line containing a URL omitted, since a URL could carry a credential). No environment variables are read or written. (2) `docs/deployment/HYPERSTACK.md`: new "Boundaries of the synthetic-only mechanics test" block (mechanics not model quality; synthetic data only; only code without `.env` and public Hugging Face weights on the VM; Supabase credentials, manifest and real datasets prohibited; inbound SSH 22 only and no port 8000; Qwen revision unpinned; failure rule: stop or delete the VM before offline debugging; padded prompts make memory and speed conservative; Hyperstack success does not establish AWS Mumbai compatibility). (3) `tests/test_gpu_prep.py`: three tests added (the capture block contents and absence of secret-reading code; the capture snippet runs locally and prints only versions; the runbook contains each required statement).
**Results:** main suite run after the change (see the report); `bash -n` passes for all scripts. The capture snippet was run on this CPU machine only (no GPU exists here, so the GPU lines are untested until the VM). Limitations: the `nvidia-smi` and `pip freeze` lines of the record are untested locally; `pip freeze` may still list private package names; the record does not pin anything by itself, since pins need your approval (issue #15).

## 2026-12-04: owner review of the final preparation (local preparation complete)

**Outcome:** environment capture accepted (no intentional environment-variable or secret access); runbook boundaries accepted; the three extra tests accepted; 86 passed and unchanged XGBoost baseline consistent with scope. The CUDA-dependent QLoRA test remains unverified; local success does not establish GPU compatibility. **No further code changes now.**
**Details to retain:** (1) `pip freeze` can still expose private package names, so review `output/smoke_env.txt` before sharing it. (2) The Qwen revision is unpinned: acceptable for the mechanics test, but pin and record its SHA before real-data training.
**Status:** local preparation complete. Pending explicit approval: Hyperstack provisioning (bounded, synthetic-only VM), the GPU smoke test, dependency pinning, real-data transfer. The owner recommends provisioning the bounded synthetic-only VM next, not starting the 100K real-data run. The approval has not been given to me as an instruction; nothing was executed.
**Sequence once the owner says go (each step needs the VM details from the owner):** (1) owner creates one Ampere-or-newer 16-24 GB GPU VM in the Hyperstack console, Ubuntu with NVIDIA drivers, inbound SSH 22 only, and sets a time and cost cap; (2) `export HS_HOST=<ip> HS_KEY=<key path>`, `bash hyperstack/remote.sh push` (code only, no `.env`); (3) `SKIP_DATA=1 bash hyperstack/remote.sh setup`; (4) `SKIP_DATA=1 bash hyperstack/check.sh --full` on the VM; (5) `bash hyperstack/remote.sh smoke`; (6) `bash hyperstack/remote.sh pull`, review `output/smoke_env.txt`, then delete the VM; (7) record the measured VRAM, step time, validation cost, versions and cost in this log. On any failure: stop or delete the VM before debugging offline.

---

## Observations register (consolidated 2026-12-04; everything noted during Batches 1-2, the cleanup and the GPU preparation)

Status key: VERIFIED (checked in code, tests or real train/validation metadata), UNVERIFIED (needs the GPU or an outside source), DECISION (owner choice outstanding).

### A. Data and protocol
| # | Observation | Status |
|---|---|---|
| A1 | The approved 100K dataset (`sentinel-4f2d39e4323dd482`, v1.0.0) matches its manifest on disk: train 15 files and 72,050 rows, validation 3 files and 14,061 rows (hash, size and row count) | VERIFIED |
| A2 | The manifest lists files, sizes and hashes but no per-split SFT row counts, so the expected counts live in `sentinel/protocol.py`; `tokenizer_sha256` in the manifest is empty; the protocol also holds an expected holdout row count (13,889) that is never checked or opened | VERIFIED |
| A3 | Maturity cutoff 2025-11-01 leaves 57,811 of 72,050 train rows: 344 fraud (0.595%) and 57,467 genuine | VERIFIED |
| A4 | The first sampler (independent per-row hash threshold) gave 6,795 genuine (19.75:1), 1.1 standard deviations below the 6,880 target; replaced by exact hash-ranked sampling: 344 + 6,880 = 7,224 rows, genuine weight 8.3528, weight sum 57,811 | VERIFIED |
| A5 | An earlier sample of 4,000 train rows had a longest prompt of 534 tokens (19 rows over 512, none over 1,024); the full train and validation token audit has not been run (it happens at training start, which rejects any prompt over 1,024) | UNVERIFIED |
| A6 | The existing XGBoost baseline was trained under an older protocol (all rows, sqrt `scale_pos_weight`, no cutoff, no identity check) and, per the older decision record, already wrote holdout metrics; a comparison with SENTRIX-LM therefore mixes model and protocol effects | VERIFIED (limitation, #19) |
| A7 | `xgboost_benchmark/artifacts/` still contains a pre-existing `metrics_holdout.json`; it was never opened, the API no longer reads it, and `git diff HEAD` shows the folder unchanged | VERIFIED |

### B. Code and pipeline
| # | Observation | Status |
|---|---|---|
| B1 | Before Batch 1 the holdout was scored on every training run, was the default of evaluate, sample and latency, of XGBoost `/samples` and `/stats`, and of the dashboard; now only `--final --confirm-final-holdout` opens it, once per run folder | VERIFIED |
| B2 | The untrained reason head (reason loss 0.0) outputs random values; serving now returns no reason codes and validation reason metrics are omitted | VERIFIED |
| B3 | Frozen config is the CLI default (r=64, alpha=128, length 1,024, batch 16, 2 epochs, lr 2e-4, 20:1, cutoff 2025-11-01, early stopping 100/3/0.001); the CLI default method is still `lora`, so the QLoRA experiment must pass `--method qlora` (a warning is logged otherwise) | VERIFIED |
| B4 | Trainable tensors on a tiny model are only the 28 LoRA tensors and the `score` head (modules_to_save); best-weight restore returned all 29 to the captured values; both checked on the LoRA path only | VERIFIED (LoRA), UNVERIFIED (QLoRA) |
| B5 | `--max-train-rows` is smoke-only: capping after sampling breaks the weight sum (recorded in the run) | VERIFIED |
| B6 | Interval validation scores every validation row (cap 20,000, so all 14,061) at each of about 9 checks, roughly 126,000 forward-only rows against about 14,500 training samples; this may exceed the training compute (#24) | UNVERIFIED (measure on the GPU) |
| B7 | `infer sample` and `latency` call `load_split` with download enabled, so with an empty folder and Supabase credentials present they would download; the smoke test has no credentials, so it would fail instead | VERIFIED (code reading) |
| B8 | The best-weight snapshot is a CPU copy of every trainable tensor (a few hundred MB at r=64); its cost is unmeasured | UNVERIFIED |
| B9 | The Python used locally is 3.14 (CPU torch); the pins and Docker image target 3.12, and the VM's Python is unknown; XGBoost and UI tests ran in a separate 3.12 scratch environment | UNVERIFIED on the VM |

### C. API contract (issue #25)
| # | Observation | Status |
|---|---|---|
| C1 | Both servers return six keys per result (`transaction_id, fraud_probability, decision, confidence, reason_codes, explanation`) inside `{results, latency_ms}` on `POST /score`; README says the same | VERIFIED |
| C2 | CRD §10.3 and LLD §4.1 fix a nine-field contract on `POST /v1/fraud/score` (adds `risk_level`, `decision_source`, `model_version`, `latency_ms`; no `confidence`; mTLS plus service token; raw transaction request; nullable explanation; client decision bands) | VERIFIED |
| C3 | A five-key contract (the owner's list) was not found in any repository document | VERIFIED |
| C4 | Owner decision: six keys for the GPU experiment; a gateway or adapter must expose the CRD contract and policy before deployment; #25 stays open until verified | DECISION (made) |

### D. Instructor Hyperstack scripts and runbook
| # | Observation | Status |
|---|---|---|
| D1 | `setup_vm.sh` required a filled `.env` and downloaded real data; `remote.sh push` copied `.env` and not the manifest; fixed with `SKIP_DATA=1` and a push that never sends `.env`, secrets or data | VERIFIED |
| D2 | `check.sh --full` runs the whole test suite, so on a CUDA machine it is the first real QLoRA evidence; two Batch 2 tests read `xgboost_benchmark/`, which the push does not copy (now skipped when absent) | VERIFIED |
| D3 | `train.sh` suggests `--epochs 3`, which conflicts with the frozen 2 epochs; the README and runbook quote timings ("about 5 min train", "about 2.5 GB") from the instructor's older defaults and nothing measured here | VERIFIED (text), UNVERIFIED (numbers) |
| D4 | `requirements.txt` pins only `transformers==4.57.6` and `peft==0.17.1`; `torch>=2.4`, `accelerate>=1.0` and `bitsandbytes>=0.45` are open-ended, and bitsandbytes/torch 2.8 compatibility is unknown (#15) | UNVERIFIED |
| D5 | The manifest is git-ignored (`data/`) and is not on the VM; it is needed only for the real-data run | DECISION (#18) |
| D6 | Hyperstack is outside the client's AWS Mumbai architecture; success there does not establish compatibility with it (driver, CUDA and library stack may differ) | DECISION |

### E. Tests
| # | Observation | Status |
|---|---|---|
| E1 | Suites: main 86 passed and 1 skipped (QLoRA needs CUDA), XGBoost 21 passed, UI 5 passed and 1 skipped (live-service test); I did not run the new tests against the old code to watch them fail | VERIFIED |
| E2 | One run of `test_train_eval_infer[lora]` failed because the Hugging Face hub was unreachable while loading the cached tiny model; it passed on rerun and the full suite passes with `HF_HUB_OFFLINE=1` | VERIFIED |
| E3 | Several of my own tests failed for test-only reasons and were fixed: a regex matching docstrings, a Windows path passed to bash, too few steps for the logging interval, and a log level that `main()` sets but a direct `run()` call does not | VERIFIED |
| E4 | The CPU stand-in for the smoke verifier is a LoRA run on a tiny model; it does not exercise 4-bit loading, VRAM, bitsandbytes or `prepare_model_for_kbit_training` | VERIFIED |

### F. Documentation
| # | Observation | Status |
|---|---|---|
| F1 | Stale statements (holdout scored per run, `--skip-holdout`, `sentinel_ft`, old commands) were corrected in CLAUDE.md, README, runbook, component docs and project tree; `CANONICAL_CONSOLIDATION.md` is kept as a historical record with a banner; the course-delivery timings in the README are left as written | VERIFIED |
| F2 | Documentation of requirement `.docx` files was read as text only (CRD, LLD, HLD, Architecture, Capacity Plan); only the CRD and LLD define a response schema | VERIFIED |

### G. Process and tooling incidents
| # | Observation | Status |
|---|---|---|
| G1 | A repository-wide recursive search was blocked by the permission classifier (it would have traversed `sentinel_data/`, which the project rules forbid searching); redone with scoped reads | VERIFIED |
| G2 | A nested `EOF` in a shell heredoc ended it early and the remainder of my edit script ran as shell commands (an ImageMagick `import` call produced binary output and hung); I stopped the job, `git status` and `ls` showed no file had changed and no stray file was created, and the edits were redone from a script file | VERIFIED |
| G3 | One of my register edits overwrote two Batch 1 table rows in this log; restored from my earlier read and checked | VERIFIED |
| G4 | The repository is still at the single commit `8f9b3e9`; no commit or push, no deletion, no dependency install, no GPU, no data transfer, no holdout access, no Qwen SHA lookup | VERIFIED |

### H. Open items (all pending explicit owner approval)
Hyperstack provisioning and GPU spend; Hyperstack for synthetic-only work; the GPU smoke test; dependency pins (#15); Qwen revision SHA lookup and pinning before real-data training; manifest transfer (#18); real-data transfer and training; Hyperstack data residency; the validation-cost decision (#24); the CRD gateway or adapter (#25); the later matched XGBoost experiment (#19); the full real-data token-length audit.

## 2026-12-04: review of the instructor's Hyperstack session (transcript) against our plan

**Source:** the owner's transcript of the instructor's class (`transcript(1).txt`, read in full). The owner asked: "we will train as per my instructor guidance, what u think".

**What the instructor did, in order:** deploy one VM (L40, or an RTX 4000 at about $0.15 per hour) with Ubuntu, an SSH key and a public IP, all inbound ports open; `git clone` the instructor's repo on the VM; `nano .env` with the Supabase URL, key and bucket; `bash hyperstack/setup_vm.sh` (5-10 min: drivers, torch, Qwen weights, data); `bash hyperstack/check.sh` (15 train, 3 validation, 3 holdout files); `bash hyperstack/train.sh` (LoRA, 5-8 min including evaluation, loss 6.42 falling to 0.12); `train.sh --method qlora` (2-5 more min); `infer` on the holdout (13,889 rows, 73 fraud) and the holdout used "for benchmarking"; `serve.sh` with an API key (latency 444 ms first call, then 75-78 ms); next steps: benchmark against the client's XGBoost with the same requests (go/no-go), then infrastructure with Terraform, security and scaling, a code walkthrough, deployment last; delete the VM to stop billing. He said at the start that he had not tested the scripts on a GPU before class; they then ran live on an L40 and a student's RTX 4000. Early stopping and epochs are mentioned only as concepts.

**Where our plan deliberately differs (and why):**
| Instructor | Ours | Reason |
|---|---|---|
| `git clone` his repo on the VM | `remote.sh push` of our local code, no `.env` | our hardened code is uncommitted; a clone would fetch the template without Batches 1-2 |
| `.env` with Supabase keys, data downloaded in setup | smoke stage: `SKIP_DATA=1`, synthetic data only; real data only after residency, manifest and SHA approvals | owner decisions |
| all inbound ports open | SSH 22 only; no port 8000 for the smoke test | owner boundary |
| defaults r=16, length 512, 10:1, no cutoff, holdout scored on every run | frozen r=64/128, 1,024, exact 20:1, maturity, identity check, early stopping with restore, no holdout | approved protocol; his demo numbers and his 5-8 minute timing are not comparable |
| LoRA first, then QLoRA | smoke test and the experiment use `--method qlora` explicitly; a LoRA run is optional as a control | owner decision |
| holdout used for inference and benchmarking | validation for everything; holdout only in the one-time `--final` | holdout protection |
| public API for testers | no serving in the smoke test; later serving restricted, and the CRD gateway before deployment | #25 |

**Open question raised for the owner:** the benchmark data for the go/no-go. The instructor benchmarks on the holdout; our rule keeps it for one final evaluation, but the committed XGBoost baseline already scored the holdout (a documented first-use event), so the holdout is not untouched for XGBoost. Decide before the benchmark whether to use validation, or the one-time final evaluation for both models with that caveat.
**Evidence value:** the instructor's live runs show the template stack (torch via `setup_vm.sh`, bitsandbytes, transformers) worked on an L40 and an RTX 4000 on that day; this lowers, but does not remove, the compatibility risk, because the dependencies are not pinned and our version adds r=64, 1,024 tokens, weights, callbacks and restore, none of which the class ran.
**Order we will follow once approvals allow:** (0) smoke on synthetic data (VM, `SKIP_DATA=1` setup, `check.sh --full`, `smoke_qlora.sh`); (1) the instructor's flow with real data under our config (setup, check, `train.sh --method qlora`, validation evaluation, inference samples, restricted serving, pull results); (2) benchmark against XGBoost; (3) infrastructure, security, scaling and the CRD adapter, then the code walkthrough; (4) deployment last. Delete or hibernate the VM after each stage.

## 2026-12-04: fresh fine-tuning process document (owner request: "no old details, record fresh details of the FT process")

Created `docs/model_training/FINE_TUNING_PROCESS.md`, written from the current code (training defaults and protocol constants were dumped from the code, not copied from earlier notes): data and governance, training population (maturity, exact 20:1, weights, real-data numbers), prompts and the length rule, model and QLoRA settings, loss, validation with early stopping and restore, outputs, the six-key contract, commands, verified vs not verified, pending approvals. Indexed in `docs/README.md` and `projecttree.md`. This log keeps the history; the new document describes only the current state.
**Owner question: "all set to go to the Hyperstack account and do the training?"** Answer given: the local preparation is complete, but no approval has been given to me for provisioning, GPU spend or Hyperstack use, the first step is the synthetic smoke test and not the real training, and real training additionally needs the residency, manifest, SHA and pin decisions. Nothing was executed.

## 2026-12-04: owner approval for the bounded synthetic-only Hyperstack smoke stage

**Owner reply "yes"** to my question asking for an explicit yes on (1) Hyperstack provisioning and GPU spend and (2) using Hyperstack for synthetic-only work. **Scope recorded:** one bounded VM; synthetic data only; code without `.env` and public Hugging Face weights only; no Supabase credentials, manifest or real datasets; inbound SSH 22 only; Qwen revision unpinned for this mechanics test; stop or delete the VM before offline debugging on any failure; delete the VM after the stage. **Not approved by this reply:** real-data transfer and training, data residency, dependency pins, the Qwen SHA lookup. **Not yet provided:** the VM public IP, the SSH key path (the key will not be opened or printed) and a cost cap. Nothing was executed at this point because the VM does not exist yet and cannot be created from this session.

## 2026-12-04: Hyperstack upload package prepared locally (`SENTRIX_AI_HYPERSTACK/`)

**Owner request:** a self-contained, manually uploadable folder for the approved synthetic-only QLoRA smoke test, built from the existing repository without redesign; no connection, VM, upload, download, install, data access, deletion, commit or push. An earlier folder name (`hyperstack/upload_bundle/`) was dropped for the requested root-level `SENTRIX_AI_HYPERSTACK/`; the `remote.sh` exclude I had added for it was reverted, so `remote.sh` is unchanged from before this task.
**What was done:** 35 files copied unchanged from the repository, keeping the original relative paths (`sentinel/`, `hyperstack/`, `tests/`, `docs/`, `requirements.txt`, `pytest.ini`), so the existing scripts need no change. Added `README.md` (upload and run instructions), `UPLOAD_MANIFEST.md` (generated: purpose, status, stage and computed dependencies for every file, plus exclusions with reasons), `SHA256SUMS` and `verify_package.py` (stdlib verifier and builder).
**Dependency inspection:** `serve.sh` opens port 8000 and writes `SENTINEL_API_KEY` into a new `.env`; `Dockerfile.llm` exposes 8000 and only copies `requirements.txt` and `sentinel/`; both excluded. `remote.sh push` tars a fixed list including `.env.example`, so the package is uploaded with `scp`, not `remote.sh push`. `test_gpu_prep.py` reads `docs/deployment/HYPERSTACK.md` and `remote.sh`, so both are included. Tests that read `xgboost_benchmark/` or the manifest skip when absent.
**Excluded:** `.env`, `.env.example`, `secrets/`, keys, `sentinel_data/`, `supabase_db_kit/` (data, manifest), `data/`, `output/`, weights, `xgboost_benchmark/`, `ui/`, Docker files, `serve.sh`, git and local-environment folders, project records and specifications. `requirements.txt` is unchanged (pins still only `transformers==4.57.6`, `peft==0.17.1`); the Qwen revision stays unpinned.
**Verified (executed):** `verify_package.py` 18 of 18 checks pass (required files, no forbidden names or credential-like content, imports resolve, third-party imports covered by `requirements.txt`, LF endings, `bash -n` on all shell scripts, script references resolve, smoke flags, frozen protocol values, checksums, equality with the repository originals, unpack into an empty directory and verify there). A negative test on a scratch copy (planted `.env`, fake holdout file, fake private key, removed smoke script) failed as intended. From a clean unpacked copy, offline: 61 passed, 3 skipped (the xgboost and manifest skips). A verifier bug found on the way (Windows backslash in module paths) was fixed.
**Not verified:** the full test suite and the GPU steps (none run); `setup_vm.sh`, `check.sh`, `smoke_qlora.sh` execution (syntax and text only); Python 3.12 on the VM.
**Still pending:** VM public IP, SSH key path and cost cap; real-data transfer, residency, pins, SHA lookup, validation-cost decision (#24), CRD adapter (#25). Nothing uploaded, committed or pushed.

## 2026-12-04: owner decision: stop at the package (no smoke test, no real training)

**Owner question and answer:** I said the package was ready and asked how to proceed; the owner replied "I don't want to do smoke test", then recorded the recommendation **Option 3: stop at the package**: keep preparing the complete local upload folder, start neither the smoke test nor real training, and keep the synthetic and real-data workflows clearly separate.
**Reasons recorded:** the QLoRA GPU path is unverified (a direct real run would also be the first GPU compatibility test); real-data transfer is not approved and the architecture specifies AWS Mumbai; the Qwen revision and dependency pins are unresolved.
**Decisions in force:** local upload package preparation approved; manual upload of the synthetic-only package within intended scope; synthetic smoke test not requested yet; transfer of the 100K dataset to Hyperstack not approved; real-data training not approved; change of the AWS Mumbai residency architecture not approved; Qwen SHA lookup and pins pending.
**Change made:** a status paragraph added to `SENTRIX_AI_HYPERSTACK/README.md` (prepared, not run; real-data workflow separate and unsupported by this package); the package was rebuilt so `SHA256SUMS` stays correct. No other file changed; nothing uploaded, run, committed or pushed.

## 2026-12-04: documentation index updated for the upload package

Owner asked to update `projecttree.md`, then the other indexes and `CLAUDE.md`. Changes: `projecttree.md` (package entry, diagram node, rebuild note); `docs/README.md` (package row; the `projecttree.md` row no longer says "out of date"); root `README.md` (folder table row); `CLAUDE.md` (architecture bullet: generated package, never edit copies, never contains secrets or data, not uploaded or run). Documentation only; no code, package or script changed; nothing committed or pushed.

## 2026-12-04: PuTTY upload instructions added to the package README

Owner will upload with PuTTY and PuTTYgen. Added a PuTTY section to `SENTRIX_AI_HYPERSTACK/README.md` (PuTTYgen public key to Hyperstack, `.ppk` kept outside the folder, `plink` for the directory, `pscp -r` for upload and result collection, host-key prompt, PuTTY session for the interactive steps); package rebuilt, `verify_package.py` still passes. Not executed against any VM. The key was not opened or printed. Nothing uploaded, committed or pushed.

## 2026-12-04: owner plan to clone on the VM from a separate GitHub repo

**Owner plan:** create the Hyperstack VM, connect with PuTTY, clone a Git repository on Ubuntu and run the approved synthetic-only preparation from `hyperstack/`; then a separate repo `https://github.com/emkays-codelabs/sentrix-llm-finetuning` (visibility not confirmed). **Read-only findings given to the owner:** the local repo has no remote; HEAD (`8f9b3e9`) predates the current layout (no `sentinel/`, no smoke scripts) and 79 changes are uncommitted, so a clone of it would not contain the current work; `.gitignore` covers `.env` and `supabase_db_kit/data` but **not** `secrets/` (SSH keys), `sentinel_data/` or `output/`; `xgboost_benchmark/artifacts/metrics_holdout.json` is tracked in HEAD. **Advice:** `.gitignore` first, check `git status` before staging, add named folders only, private repo with a deploy key or read-only token on the VM, `SKIP_DATA=1` for setup and check; the verified `SENTRIX_AI_HYPERSTACK/` package can serve as the repo content or as a no-push fallback. Nothing was copied, committed, pushed or fetched; no remote was added.

## 2026-12-04: README for the Git-repository workflow

Owner asked for a README file for the separate repo. The package `README.md` (the intended repository root) gained a section "Alternative to section 2: use this folder as a Git repository": `.gitignore` and `.gitattributes` contents to create before the first `git add` (keys, data, `output/` and `supabase_db_kit/` ignored; LF endings), check-before-staging steps, private repo with a deploy key or read-only token on the VM, clone and `git status` / `git log -1` checks. `verify_package.py` now ignores `.git/` and tolerates `.gitignore` and `.gitattributes`; verified on a scratch copy with a fake `.git/`. Package rebuilt; 18 of 18 checks pass. Nothing copied to the new repo, committed, pushed or fetched; repository visibility still unconfirmed.

## 2026-12-04: detailed project README for the package and repository

Owner asked for a detailed README about what is being done. `SENTRIX_AI_HYPERSTACK/README.md` is now the project overview (what SENTRIX-LM is and the go/no-go rule, data and holdout handling, training population, frozen settings, what has been done, verified vs not verified, open decisions, boundaries, where things are); the former upload instructions moved unchanged (plus a title and a link) to `UPLOAD_AND_RUN.md`. Both are in the verifier inventory; the package has 36 files and passes 18 of 18 checks. `projecttree.md` and `docs/README.md` updated. The README states figures already recorded in this log and `FINE_TUNING_PROCESS.md` (86 passed / 1 skipped full suite; 61 / 3 package subset); it claims no GPU result. Nothing copied to the new repo, committed or pushed.

## 2026-12-04: source of truth for fine-tuning moved to `sentrix-llm-finetuning/`; commit and push to the separate GitHub repo

**Owner decisions:** smoke test dropped ("we are not doing smoke test"); `SENTRIX_AI_HYPERSTACK/` deleted on the owner's instruction (36 untracked files, superseded; its upload guide was rewritten into the new repo); `sentrix-llm-finetuning/` declared the **source of truth (SOT) for fine-tuning**; owner instruction to commit and push **only that folder** to `https://github.com/emkays-codelabs/sentrix-llm-finetuning`. The outer `SENTRIX_AI` repository is not committed or pushed.
**Contents (allowlist copy, 84 files):** `sentinel/`, `hyperstack/`, `tests/`, `xgboost_benchmark/` (with its existing model, meta and validation metrics; **without** `artifacts/metrics_holdout.json`), `ui/`, `docs/` (including the `.docx` specifications and this log), `Dockerfile.llm`, `docker-compose.yml`, `.dockerignore`, `.env.example` (placeholders), `requirements.txt`, `pytest.ini`, a new `README.md`, `.gitignore`, `.gitattributes` and `check_repo_safety.py`. Not copied: `.env`, `secrets/`, `sentinel_data/`, `supabase_db_kit/`, `output/`, `pyproject.toml`, `uv.lock`, `CLAUDE.md`, `.claude/`, `projecttree.md`.
**Checks run:** `check_repo_safety.py` SAFE TO COMMIT (8 checks, 0 FAIL), negative-tested on a scratch copy (planted `.env`-style credential, fake holdout report, fake key all failed as intended); markdown links all resolve; offline test suite in a scratch copy of the folder: 85 passed, 2 skipped (the reason for 2 skips, not 1, not yet checked); `xgboost_benchmark/` and `ui/` tests not re-run in the new folder. Nothing on a GPU.
**Findings recorded:** the GitHub repo is **public** (anonymous `git ls-remote` succeeded with credential helpers disabled) although the new README says to keep it private; the remote `main` already held one commit (`Initial commit`, only a `README.md`), so the push builds on it without force and replaces that README. The owner saw both points and instructed the push. The `.docx` specifications and this log become world-readable with it; no secrets or real data are in the commit.
**Doc changes:** `CLAUDE.md`, `README.md`, `projecttree.md` and `docs/README.md` in this repository now point to the SOT folder. The same-named folders here (`sentinel/`, `hyperstack/`, ...) are the pre-split originals; whether to retire them is not decided.

## 2026-12-04: README and docs made easier to follow; project and client names checked

**Owner requests:** in the README draw Mermaid diagrams, add a table of contents, "Back to top" links, easy-to-understand language, a sequence that follows the project, and a glossary; check the project name and client wording; "change in docs also".
**Name check (sources read, not assumed):** the five `.docx` specifications consistently say the client is "PayVista Payments Pvt" and the project "Project SENTINEL". `docs/requirements/PROJECT_REQUIREMENTS.md` records that the owner confirmed the fictional client is **Nexora Payments Technologies Pvt. Ltd.** (the source of truth) and names the project **SENTRIX AI** (Intelligent Fraud & Risk Intelligence Platform, by Saffronyx AI) with the model **SENTRIX-LM**. Code names still use the older `sentinel` (folder, `SENTINEL_API_KEY`, page titles); kept so nothing breaks. The `.docx` files are unchanged.
**README (new order):** names, the idea in one minute, big picture, how one transaction is scored, the data, choosing training rows, training, after training, XGBoost comparison, repository contents, where we are now, rules, getting started, glossary (39 terms). 5 Mermaid diagrams, a contents list and a "Back to top" link after every section. The line "keep the repository private" was replaced: the repository is public.
**Docs:** contents list, "Back to top" links and a glossary pointer added to the requirements, fine-tuning process, runbook, upload guide, Supabase kit, XGBoost, reason-codes and historical consolidation documents; a plain-words summary and a Mermaid diagram added to the fine-tuning process and the runbook; titles "SENTINEL dashboard" and "SENTINEL Database Kit" renamed to SENTRIX AI, with a note that `supabase_db_kit/` is not in this repository. Language was not rewritten document by document: only the added summaries are plain-language. `PROCESS_LOG.md` untouched apart from this entry.
**Mistake caught:** the first run of the helper script duplicated the title and intro in each doc; the docs were restored from commit `9177e01` and regenerated after the fix. **Checks:** every markdown link and anchor resolves (0 broken); `check_repo_safety.py` SAFE; Mermaid diagrams checked for balanced quotes and brackets only, **not rendered**. Not committed or pushed.

## 2026-12-04: README section on the shell scripts, folder by folder

Owner noted the README did not explain what each `.sh` file does, and asked for a separate section with a table per folder. Added **section 11, "The shell scripts folder by folder"** to `README.md`: a short plain explanation of shell scripts, a run-order Mermaid diagram, and one table per folder (`hyperstack/` 7 scripts, `ui/` 1, `xgboost_benchmark/` 1) with columns Script, Runs on, What it does, Command, Status now. Descriptions come from reading all 9 scripts, not from memory. Notable status notes recorded there: `serve.sh` opens port 8000 and writes a `.env` (not used now); `remote.sh` runs on the owner's computer and `PUSH_ENV=1` must not be used; `train.sh` and the real run are not approved; the smoke test is prepared but not requested. Later sections renumbered 12 to 15 (the glossary is now section 15) and the glossary links in 7 docs were updated; 9 glossary terms added (API key, CUDA, Docker, Health check, ngrok, Shell script, SSH, tmux, venv). Checks: every link and anchor resolves, all scripts covered, safety check passes. Mermaid not rendered. Not committed or pushed.

## 2026-12-04: README section explaining the XGBoost baseline values

Owner asked to explain the XGBoost project values, from the docs. Added **section 10, "The XGBoost baseline values explained"** to `README.md` (later sections renumbered 11 to 16; the glossary is now section 16 and the glossary links in 7 docs were updated; 5 glossary terms added: Base rate, ECE, Feature, Feature importance, Gradient boosting). Sources read: `artifacts/meta.json`, `artifacts/metrics_validation.json`, `xgboost_benchmark/train.py`, `features.py`, `server.py`, `scenarios.json`, `docs/components/xgboost_benchmark.md` and `docs/requirements/PROJECT_REQUIREMENTS.md`. Contents: the 28 features in groups with feature importance; the model settings; stored baseline (older protocol: all 72,050 rows, 438 fraud, `scale_pos_weight` 12.79 = sqrt of genuine per fraud, no cutoff) against the new trainer defaults (never run); Platt calibration and the two thresholds; validation results (PR-AUC 0.280, ROC-AUC 0.988, ECE 0.0020, REVIEW and BLOCK figures); a comparison with the CRD targets; the service values (port 8001, endpoints, key, 7 scenarios).
**Findings recorded:** (1) the baseline's validation PR-AUC of 0.280 is far below the requirements' system target of 0.80; (2) the go/no-go bar would be about 0.31 only if both models are compared on the same split and protocol, which is not decided; (3) the validation figures are slightly optimistic because validation also chose the early-stopping point, the calibration and both thresholds; (4) with 89 validation fraud rows, PR-AUC differences of 0.03 can be noise. Values were checked against the artifact files by script; derived figures are marked as derived in the text. Links, anchors and the safety check pass. Not committed or pushed. The baseline files were only read.

## 2026-12-04: client treated as a real client; "PayVista" and "Project SENTINEL" removed from the current docs

**Owner instruction:** the client is not fictional; remove "PayVista" and "Project SENTINEL" and the row that told readers to read them as Nexora and SENTRIX AI. **Changed:** `README.md` (names table row removed; "fictional client" now "the client"; glossary entries "Client (Nexora)" and "sentinel" reworded), `docs/README.md` (intro) and `docs/requirements/PROJECT_REQUIREMENTS.md` (client-name note). The statements "all data is synthetic" are unchanged. **Not changed:** the five `.docx` specifications (they still say "PayVista" and "Project SENTINEL" inside, and their file names still contain `Project_SENTINEL`); this append-only log and `docs/decisions/CANONICAL_CONSOLIDATION.md`, which keep the historical wording; the outer `SENTRIX_AI` repository's `CLAUDE.md`, `README.md` and `docs/`, which still say "fictional". Links and the safety check pass. Not committed or pushed.

## 2026-12-04: data described as synthetic for demonstration (client confidentiality); terminology fixed

**Owner clarification:** the data is synthetic, generated for demonstration purposes to keep client information confidential. **Changed in this repository:** `README.md` states this in the introduction and in section 5, and defines the words used: "the 100K dataset" (the approved synthetic demo dataset) and "smoke-test data" (the tiny set generated on the VM); older "real data" wording in the README now says "the 100K dataset" (setup, training, the XGBoost service, the open decisions, the rules and a diagram label); the rule "never commit real transaction data" now reads "any real client or customer data"; the glossary gained "Synthetic data". `docs/README.md` and `docs/requirements/PROJECT_REQUIREMENTS.md` carry the same statement. **Not rewritten:** the other docs (runbook, upload guide, fine-tuning process, scripts' messages) still say "real data" / "real-data training" for the 100K dataset; `docs/README.md` now defines that wording. **Open decisions unchanged:** data residency (AWS Mumbai) and moving the 100K dataset to a GPU host remain the owner's decisions; the clarification does not decide them. Links and the safety check pass. Not committed or pushed.

## 2026-12-04: README now explains what the name XGBoost means

Owner asked whether the meaning of XGBoost had been explained. It had been described (decision trees, gradient boosting) but the name was not expanded. `README.md` section 10 now says XGBoost stands for eXtreme Gradient Boosting and explains decision trees and boosting with an example; the glossary entries "XGBoost" and "Gradient boosting" were extended. Not committed or pushed.

## 2026-12-04: technical terms explained in the README (key numbers section and glossary audit)

Owner asked for the technical terms such as "+0.03 PR-AUC" to be explained and for the README to be checked for other terms like it. **Audit:** every candidate term used in the README was checked against the glossary; about 50 were missing, of which the real jargon was selected (everyday words such as tests, disk or environment were left out). **Added:** `README.md` section 3, "The key numbers in plain words", with the four outcomes of a decision (diagram and table), precision, recall and false-positive rate worked from the baseline's real validation results (349 flagged, about 76 fraud caught, 85.4% recall, 21.8% precision), the thresholds trade-off, why accuracy misleads (99.37% for always saying genuine), PR-AUC step by step, and "+0.03 PR-AUC" (absolute 0.280 + 0.03 = 0.310, against a relative 3% = 0.288), with the caveats about 89 fraud rows and the older protocol; plain-words notes at first use for hash and seed, warm-up and cosine, LoRA r, alpha and linear layers, and cross-entropy; the glossary grew from 54 to 83 rows. Sections renumbered (glossary is now section 17; glossary links in 7 docs updated). **Checks:** every link and anchor resolves; all arithmetic in the section was recomputed by script; safety check passes. Mermaid not rendered. The other docs (runbook, upload guide, process document) were not audited for jargon; they link to the glossary. Not committed or pushed.

## 2026-12-04: more Mermaid diagrams to explain the README

Owner asked for more Mermaid diagrams where they help understanding. Added 8 diagrams (the repository now has 19, 14 of them in the README): the three score zones ALLOW / REVIEW / BLOCK (using the XGBoost baseline's thresholds as an example, marked as such); the go/no-go decision; QLoRA in one picture (frozen 4-bit model, LoRA add-ons, head); early stopping as a loop; who may open the holdout; how the repository folders work together; what happens inside `smoke_qlora.sh`; and, in `docs/deployment/UPLOAD_AND_RUN.md`, a PuTTY, VM and GitHub sequence diagram. Checks: every link and anchor resolves; every diagram checked for known type, balanced quotes and brackets and no dangling arrows; safety check passes. **The diagrams were not rendered** (no Mermaid renderer available here), so a syntax problem that only a renderer detects is possible. Not committed or pushed.

## 2026-12-04: README Getting started follows the instructor's method; consistency pass

Owner asked for the README to follow the instructor's method. The session transcript says the repository README holds the commands in order (clone, create the environment file, set up, then the next step). **Section 16** now has a nine-step flow diagram and a command table (clone, `.env`, `setup_vm.sh`, `check.sh --full`, train, sanity-check on validation, serve, benchmark, delete the VM). A review of the result found inconsistencies, and a consistency pass over sections 8, 13, 14, 15 and 16 fixed them: **(1)** section 8 now says the table describes QLoRA, the intended GPU experiment, that the code default is LoRA, and that LoRA (preliminary) and QLoRA are two separate experiments, not one run; **(2)** the section 13 GPU diagram and the `train.sh` row now show both; **(3)** step 2 says `.env` is needed only when the dataset is approved (verified in `setup_vm.sh` and `check.sh`: with `SKIP_DATA=1` there is no `.env`, Supabase or dataset access); **(4)** step 8 separates the historical XGBoost baseline (older protocol, never overwritten) from a matched-protocol benchmark (issue #19); **(5)** sections 14 and 15 now say exactly what blocks training on the 100K dataset: a hosting and governance approval (the architecture keeps data and compute in AWS Mumbai; copying the dataset to a Hyperstack host is not approved), not confidentiality, because the data is synthetic. Step 6 stays on validation; the holdout stays locked. No training, GPU run, install, commit or push happened. Still open: the Mermaid diagrams have not been rendered, and the changes are uncommitted.

## 2026-12-04: documentation corrections and a Hyperstack-readiness audit of the folder

Owner asked for documentation-only corrections and then a full audit of the fine-tuning folder to confirm everything needed to run on a Hyperstack GPU is present. No training, evaluation, inference, serving or benchmark was run, no model or training code was changed, nothing was installed or downloaded, no file was deleted, and no commit or push happened.

**Corrections.** (1) The outer `CLAUDE.md` still used `--split holdout` for `evaluate` and `infer sample`; both CLIs accept only `train` or `validation`, so those commands would have failed, and they contradicted the holdout rule. They now use `validation`, and the one-time `evaluate --final --confirm-final-holdout` is described as explicitly approved, once per run folder. The same file said `python -m sentinel.data` downloads all splits; the code loops over `ORDINARY_SPLITS`, so it now says train and validation only. (2) README section 16 is now the full twelve-step sequence: clone, `.env`, setup, dry run (`check.sh --full`), CPU mini-run (`python -m sentinel.train --max-steps 30 --max-eval-rows 2000`), full LoRA, full QLoRA, validation, inference, serving, benchmark, delete the VM. Every command was matched to the scripts and argparse options. The instructor's recording has no dry run and no CPU mini-run; steps 4 and 5 are labelled as ours. `train.sh` defaults to LoRA and QLoRA needs `--method qlora` (verified: `--method` default is `lora`). The benchmark step uses the stored XGBoost model and does not retrain it (matched retrain stays issue #19).

**Audit results.** Passed: `bash -n` on all 9 scripts; Python compile of `sentinel`, `hyperstack`, `xgboost_benchmark`, `ui`, `tests`; no CRLF in scripts; every file the Hyperstack scripts reference exists; `check_repo_safety.py` (8 checks, 0 FAIL); 217 Markdown links and anchors, 0 broken; Mermaid structural lint over 20 diagrams (15 in the README), 0 problems after switching three dotted-edge labels to the `-.->|"label"|` form (no real Mermaid renderer was available offline, so this is a structural lint, not a render). **Gap found and documented:** the identity check requires `supabase_db_kit/data/manifest.json`, which is deliberately not in the repository; a fresh clone cannot run a real-data training until the approved manifest is supplied on the VM (the runbook lists it as prohibited on the VM until approval). README section 16 now lists what a fresh clone lacks (`.env`, manifest, dataset, Qwen revision). Open and not decided here: `BASE_REVISION` is `None` (no pinned Qwen commit), `requirements.txt` still has loose pins (`torch>=2.4` and others), GPU memory at batch 16 and 1,024 tokens is unmeasured, and no GPU run has happened.

## 2026-12-04: manifest delivery left with the owner

Owner said they will handle how `supabase_db_kit/data/manifest.json` reaches the VM, and whether the first GPU stage stays on `SKIP_DATA=1`. No code, script or documentation change was made for it. Until it is placed on the VM, a real-data run stops at the dataset identity check (README section 16 lists it). Nothing was committed or pushed.
