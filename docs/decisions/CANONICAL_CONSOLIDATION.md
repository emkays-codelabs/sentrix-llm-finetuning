<a id="top"></a>

# Canonical architecture consolidation: phases and decisions

Record of the consolidation of SENTRIX AI into one implementation. Last updated 2026-12-04.
> **Historical record (superseded 2026-12-04).** This describes the earlier `sentinel_ft/` + `configs/` layout and its "Phase A to H" consolidation steps. That layout was replaced by the `sentinel/` package (the course instructor's template), so module names, commands and controls below (dataset-identity guard, label-maturity cutoff, one-time holdout gate) no longer match the code. The current process is in CLAUDE.md and [HYPERSTACK.md](../deployment/HYPERSTACK.md). The pre-change code is in git commit `8f9b3e9`.

Status (as first written): **consolidation steps A and B complete and approved; step C not started** (waiting for the owner's explicit go).

Authoritative specs: CRD `docs/requirements/`, Architecture, HLD, LLD and Capacity Plan in `docs/architecture/`.
Requirement IDs (FR-ML-xx, OBJ-xx, ADR-xx, LLD steps) are cited from those documents.

## Contents

1. [1. Goal](#1-goal)
2. [2. Phase plan and status](#2-phase-plan-and-status)
3. [3. Standing restrictions (all phases unless the owner lifts them)](#3-standing-restrictions-all-phases-unless-the-owner-lifts-them)
4. [4. Final architecture decisions (approved)](#4-final-architecture-decisions-approved)
5. [5. Phase A summary: inventory (`Finetuning/`)](#5-phase-a-summary-inventory-finetuning)
6. [6. Gap list for the canonical `sentinel_ft/` (found in Phase A)](#6-gap-list-for-the-canonical-sentinel_ft-found-in-phase-a)
7. [7. Phase B design and approved decisions](#7-phase-b-design-and-approved-decisions)
8. [8. Dependency strategy (approved, runtime unverified)](#8-dependency-strategy-approved-runtime-unverified)
9. [9. Lifecycle (LLD §5.4)](#9-lifecycle-lld-54)
10. [10. Test migration (the 52 current tests)](#10-test-migration-the-52-current-tests)
11. [11. Phase C ordering (each step gated by its tests)](#11-phase-c-ordering-each-step-gated-by-its-tests)
12. [12. Earlier decisions that still stand](#12-earlier-decisions-that-still-stand)
13. [13. Open items](#13-open-items)
14. [Status update (2026-12-04)](#status-update-2026-12-04)

Unfamiliar word? See the [glossary](../../README.md#17-glossary).

## 1. Goal

One implementation, one configuration system, one dependency strategy, one test suite and one documented training lifecycle, following the five documents, ADR-01 and LLD §5.4. No legacy code, duplicate trainers or unused configuration in the final repository.

[Back to top](#top)

## 2. Phase plan and status

| Phase | Scope | Status |
|---|---|---|
| A | Full inventory and dependency analysis of `Finetuning/` | Done, approved |
| B | Migration design and file mapping | Done, approved |
| C | Migrate useful functionality into the canonical `sentinel_ft/` package | Done (lean scope) |
| D | Add or update tests | Done (80 passed, 1 skipped) |
| E | Run tests and verify canonical workflows (CPU; GPU smoke test only when separately approved) | CPU done; GPU smoke test not run |
| F | Remove duplicate implementations and obsolete files | Done 2026-12-04 after explicit approval (see LEGACY_DELETION_READINESS.md) |
| G | Clean documentation, configurations and dependency files | Done for docs and pins; `pyproject.toml`/`uv.lock` unchanged |
| H | Final verification and repository audit | Partly done; real-data token audit pending |

Do not skip phases. Before Phase F the owner receives a list of every proposed deletion with its replacement or reason, and approves it.

[Back to top](#top)

## 3. Standing restrictions (all phases unless the owner lifts them)

- No Supabase access or database writes.
- Never read or use holdout data (`sentinel_data/training/*/holdout`). Holdout is used only through the gated one-time final evaluation.
- No data transfer to Hyperstack, no cloud provisioning, no full-scale model training.
- No GPU or QLoRA success is claimed until a GPU smoke test is separately approved and passes.
- Do not expose or modify `.env` values.
- Do not delete datasets or generated artifacts without explicit confirmation.
- No commits, pushes or branch changes.
- Do not silently upgrade dependencies.

[Back to top](#top)

## 4. Final architecture decisions (approved)

1. `sentinel_ft/` (repository root) is the single canonical neural-model implementation.
2. `xgboost_benchmark/` stays the independent mandatory baseline (FR-ML-01).
3. `Finetuning/sentinel_ft/`, `Finetuning/pipeline/` and `Finetuning/bin/` are removed only after their needed functionality is migrated and the replacement tests pass, and only after a separate deletion approval.
4. LoRA and QLoRA are both supported through the canonical trainer, not a competing package.
5. `Finetuning/output/datasets/` (863 MB legacy ChatML data) is preserved. It goes on the Phase F deletion inventory for separate approval.
6. `sentinel_model/` is retained as the model artifact and registry location.

[Back to top](#top)

## 5. Phase A summary: inventory (`Finetuning/`)

Classification: **M** migrate, **R** retain, **X** obsolete duplicate to remove after migration, **D** consolidate documentation, **G** generated.

| Path | Class | Note |
|---|---|---|
| `sentinel_ft/dataset.py` | M | Hash-based down-sampling, `assert_disjoint`, over-length rejection |
| `sentinel_ft/ports.py` | M (partial) | Split-tag check migrates. The Supabase `fmt-sb-v1` source is dropped (not interchangeable with `fmt-v1`) |
| `sentinel_ft/model.py` | M (none left) | The `dtype`/`torch_dtype` shim is obsolete on transformers 4.57.6 |
| `sentinel_ft/config.py`, `evaluator.py`, `trainer.py`, `main.py`, `__main__.py`, `__init__.py` | X | Replaced by the canonical config, head-based scoring and `sentinel_ft/train.py`. Token scoring is obsolete under ADR-01 |
| `pipeline/` (4), `bin/` (3) | X | Legacy generative-JSON flow. Replaced by `hyperstack/*.sh` and `sentinel.*` |
| `scripts/validate_dataset.py` | M | Split boundaries, holdout leakage, completeness. Three test files import it |
| `scripts/validate_env.py`, `check_gpu.py`, `download_model.py` | X (likely) | Overlap `hyperstack/check.sh`; confirm in Phase C |
| `configs/*.yaml` (4) | X | No code reads them; values fold into the canonical config |
| `docker/` (3 files) | Consolidate | One canonical GPU training image (see §8) |
| `requirements.txt`, `.gitignore`, `__init__.py`, `experiments/`, `reports/` | X | Superseded or empty |
| `README.md` | D | Merge into one authoritative README |
| `output/datasets` | G | Preserved |

Other Phase A facts:
- No CI workflows exist (`.github/` absent).
- References to the legacy paths exist in `CLAUDE.md`, `projecttree.md`, `Finetuning/README.md`, `docs/deployment/HYPERSTACK_DEPLOY.md`, `docs/model_training/FINE_TUNING_PROGRESS.md` and five test files.
- All 52 original tests depend on `Finetuning/`; deleting it unmigrated would remove them.
- Five dependency sources existed: `pyproject.toml`/`uv.lock` (Supabase only, 36 packages), root `requirements.txt` (transformers 4.57.6, peft 0.17.1), `Finetuning/requirements.txt` (4.45.0, 0.13.0), `xgboost_benchmark/requirements.txt`, `ui/requirements.txt`.
- **Verified incompatibility:** `sentinel_ft/model.py:43` passes `dtype=` to `from_pretrained`, which fails on transformers 4.45.0 (`TypeError ... unexpected keyword argument 'dtype'`).
- **Verified incompatibility:** an adapter saved with peft 0.21.2 does not load under peft 0.13.0 (`LoraConfig.__init__() got an unexpected keyword argument 'alora_invocation_tokens'`). Adapters are only loaded under the lock they were saved with.

[Back to top](#top)

## 6. Gap list for the canonical `sentinel_ft/` (found in Phase A)

| Requirement | Finding |
|---|---|
| LoRA r=64, alpha=128 (LLD step 7) | CLI defaults are 16/32 (`sentinel_ft/train.py:102-103`) |
| Max prompt 1,024 tokens, reject over-length | Default 512 and truncation (`train.py:44,95`) |
| Down-sample genuine rows ~1:20 | Default `--genuine-per-fraud 10`; `balance()` depends on row order |
| Inverse-sampling weights | `sample_weight` is 1.0 on every train and validation row and is unused; the sampler must compute weights |
| 60-day label maturity | `--eligible-only` exists but defaults off |
| Natural-prevalence evaluation | Validation and holdout are stratified-sampled to 20,000 rows by default (fraud enriched) |
| One-time holdout | Holdout scored on every run unless `--skip-holdout` |
| Metadata | No dataset hash, model revision or dependency versions recorded |
| Metrics | Missing rupee-weighted recall, fairness by age band and region, review volume, 0.05–0.95 threshold table |
| Data location | Default `data/sft` triggers a Supabase download |

LLD steps 6 (CPT), 8 (DPO), 9 (distillation), 10 (quantisation) and 13 (registry) are not implemented anywhere.

[Back to top](#top)

## 7. Phase B design and approved decisions

### 7.1 Model structure (decision)
**Option 2:** two standard Hugging Face models, a fraud scorer (sequence-classification head) and an explainer, in one codebase. Reasons: the fraud decision must not wait for explanation generation, each model is simpler to train, test and deploy, and the current adapter format (sequence-classification plus the `score` head with `sentinel_config.json`) stays compatible with the inference server, UI and `Dockerfile.llm`.

Documented deviation: LLD step 7 describes one multi-task teacher (fraud BCE + reason BCE + LM loss). That teacher exists to feed distillation (step 9), which is out of scope. ADR-02 describes separate deployed students. The deviation is recorded here, not overridden silently: "multi-task teacher not implemented; scorer and explainer are trained separately; revisit when distillation is in scope."

### 7.2 Training objective
- `L_fraud`: BCE with per-row weights, normalised `sum(w*bce)/sum(w)`. Inverse-sampling weights by default (HLD §5.1); `pos_weight` and unweighted modes stay available for the "both reported" comparison.
- `L_reason`: BCE on 8 outputs. The head stays, `reason_weight: 0.0` in the first run, then an ablation of 0.0 vs 0.5. Reason labels are weak rule outputs (`synthetic_feature_rules_weak_labels`).
- LM explanation loss: **deferred** (see 7.4). If it is ever enabled, it is token-mean over rows that have a target, zero (never NaN) for a batch with none, and training stops with an error if enabled with no targets. Targets are never invented.
- LoRA and QLoRA: both r=64, alpha=128 (about 35M trainable adapter parameters, derived from the measured 8.8M at r=16 and not yet confirmed). QLoRA differs only in 4-bit NF4 quantisation; all other hyperparameters are identical.

### 7.3 Sampling, tokenisation, maturity
- Deterministic transaction-ID-hash sampler replaces `balance()`. Keep all fraud and a genuine fraction `p` derived from counts to give ~1:20 (about 0.12 on this data). Inverse-sampling weight is `1/p` for kept genuine rows and 1 for fraud.
- Single `max_length: 1024` in config (FR-FE-05), used by training, evaluation and inference. Over-length rows are rejected, never truncated. The real tokenizer is used; the data field `estimated_token_count` undercounts (about 9% at the median, 25% at p99). Rejections are counted in the metrics; evaluation aborts above a configured rejection rate.
- Measured on a 4,000-row train sample: p50 240, p99 496, max 534 real tokens; 19 rows (0.48%) over 512, none over 1,024. A sample does not prove the full data is under 1,024, so a **complete train and validation tokenisation audit is required before training**. The holdout is not tokenised in advance; final-eval reports any rejections.
- Training enforces label maturity from `label_available_at` against an explicit cutoff, cross-checked against `eligible_at_next_split_start`: tuning runs cutoff 2025-11-01 (571,505 of 714,745 train rows eligible); the final run cutoff 2026-01-01 (all train rows, latest label 2025-12-30).

### 7.4 Gold explanations (data finding and decision)
`sentinel_data/training/gold/train/` (train split only inspected): exactly **8,000** records (5,000 + 3,000), each with `target = {reason_codes, explanation}`. All 8,000 are `is_synthetic: true` and `review_status: synthetic_candidate_not_human_reviewed`. There are 59 distinct explanations; 7,390 follow a fixed one-sentence-per-reason-code pattern and the other 610 have no reason codes. Labels are 4,800 genuine and 3,200 fraud. 4,209 of the 4,800 genuine rows carry reason codes (weak labels). All 8,000 transaction IDs are in the SFT train split.

Decision: **do not train on them yet.** They cannot support the 90% factual-correctness objective (OBJ-05, FR-ML-07). Before use: human review of explanation quality, verification that each gold prompt equals its SFT prompt (not yet checked), reason-code validation, separation of weak and reviewed labels, and a grounding evaluation. When used, gold targets merge into the matching SFT row by transaction ID; never append duplicate rows. Validation and holdout gold files have not been read.

Phase C explainer scope: an interface using deterministic reason-code templates (Capacity Plan D-02), no explainer training.

### 7.5 Evaluation and governance
- Validation: all 144,803 rows at natural prevalence (928 fraud, 0.64%), documented as a **retrospective post-hoc backtest**. Validation labels mature up to 2026-03-01, after the holdout window opens, so requiring maturity at 2026-01-01 would keep only 2,903 rows. Validation is never used for training.
- Calibration (temperature scaling vs isotonic, lower ECE wins, LLD step 11) and thresholds are fit on validation only and frozen with a hash.
- Bootstrap confidence intervals (fixed seed) for PR-AUC and recall at the precision target, because of the small positive count.
- Row caps exist only in a `smoke` profile and mark results non-comparable. The default 20,000-row cap is removed.
- Holdout gate: `train` never loads holdout. A separate `final-eval` command needs an explicit flag and a frozen calibration hash, writes a lock file recording dataset and model hashes, and refuses a second run without a logged override reason. Applies to XGBoost too.
- Existing exposure: `xgboost_benchmark` already wrote holdout metrics on every run, so the baseline has scored the holdout. Record this as a documented first-use event.
- One shared metrics module for XGBoost and the neural model, adding rupee-weighted recall, fairness by age band and region (parsed from the prompt as `xgboost_benchmark/features.py` does), review volume and the threshold table. XGBoost retrains on the same eligible rows (it currently uses about 10% of the data: 72,050 train rows).
- Run metadata: resolved config with key sources, per-split SHA-256 of the data files, eligible counts, sampling `p` and weight summary, base-model revision (needs a `revision=` argument), lock-file hash, torch/CUDA/driver/GPU, seed, a hash of the source files (the repository has no commits), runtime and peak GPU memory.

### 7.6 Configuration
Root `configs/` with a base file and `lora.yaml`, `qlora.yaml`, `smoke.yaml` overlays. Critical keys have no default in code; missing or unknown keys are errors. Precedence: YAML, then CLI `--set key=value`. Environment variables are for secrets and paths only (`HF_TOKEN`, `SUPABASE_*`, `MLFLOW_TRACKING_URI`, data directory). The four `Finetuning/configs/*.yaml` are removed later after their values are folded in.

### 7.7 Registry
Local registry first in `sentinel_model/model_registry/`, writing a manifest with the name `sentinel-lm-<major>.<minor>.<patch>-<quant>` (LLD §1). An MLflow backend sits behind the same interface and is **not claimed until implemented and tested**; MLflow stays out of the lock until then. Run directories stay in `output/`; approved artifacts are registered into `sentinel_model/`.

[Back to top](#top)

## 8. Dependency strategy (approved, runtime unverified)

- `pyproject.toml` with dependency groups (`train`, `baseline`, `ui`, `dev`) plus a regenerated `uv.lock` is the single source of truth. The four `requirements.txt` files become generated exports.
- Python `>=3.12,<3.13`. The local system Python 3.14 has no torch 2.8 wheels.
- Baseline: transformers==4.57.6, peft==0.17.1.
- Resolver dry-run (Python 3.12, Linux x86_64, cu126 index; nothing installed): torch 2.8.0+cu126, tokenizers 0.22.2, accelerate 1.16.0, bitsandbytes 0.50.2, numpy 2.2.6, pandas 2.2.3, pyarrow 18.1.0, scikit-learn 1.9.1, scipy 1.18.1. **This proves resolution, not runtime compatibility.** Runtime checks (imports, model load, adapter save/reload) run in Phase E; GPU and QLoRA checks need the approved GPU smoke test.
- CPU and GPU torch as mutually exclusive extras (CPU index for local development, cu126 for GPU).
- One multi-stage Dockerfile with `base` (the lock), `train` and `serve` targets, replacing the NGC PyTorch base image (it ships its own torch). Marked unverified until built.
- Hyperstack bootstrap: `hyperstack/setup_vm.sh:26` uses `python3 -m venv`, which would be Python 3.10 on Ubuntu 22.04. The bootstrap will use `uv python install 3.12` and be image-agnostic (the VM image is not inspected without provisioning one). Verified only at the approved GPU smoke test.

[Back to top](#top)

## 9. Lifecycle (LLD §5.4)

| Step | Final design |
|---|---|
| 1 ingest/validate | `sentinel_ft/validation.py` (migrated from `validate_dataset`) |
| 2 redact, 3 dedup, 4 replay features | Upstream data generation; out of scope, documented |
| 5 XGBoost | `xgboost_benchmark/` on the shared eligibility and evaluation contract |
| 6 CPT | Not implemented; data in `sentinel_data/training/cpt/`; documented future stage, no stub |
| 7 SFT | Scorer per §7; explainer deferred |
| 8 DPO | Not implemented; data in `dpo/` (not inspected); future |
| 9 distillation, 10 quantisation | Not implemented; future |
| 11 calibrate/threshold | Extended per §7.5 |
| 12 evaluate | Shared contract |
| 13 register | Local registry (§7.7); MLflow later |

Stages run as subcommands (`validate-data`, `train`, `calibrate`, `evaluate`, `final-eval`, `register`), each writing a status file in the run directory. This is not a workflow engine.

[Back to top](#top)

## 10. Test migration (the 52 current tests)

| Bucket | Count | Tests |
|---|---|---|
| Migrate (same intent, new module) | 27 | From `test_sentinel_ft.py` (13): reads labels, rejects other-split tag, missing split fails, down-sampling determinism, limit, reservoir, disjointness, QLoRA refuses on CPU, unknown method, 3 metrics tests, over-length rejection. All 8 in `test_data_validation.py`. All 5 in `test_temporal_splits.py`. `test_sentinel_model_directories_exist` |
| Redesign for the head architecture | 3 | real-label target, QLoRA config on GPU (mocked CUDA), prompt masking |
| Replace | 14 | JSON-prefix test and 2 Supabase source tests; 5 YAML tests in `test_model_loading.py`; 6 YAML tests in `test_training_config.py` (replaced by validated-config tests) |
| Retire | 8 | `fmt-sb-v1` prompt test, digit-token test, legacy script-exists and import tests, legacy-source test, smoke and deploy script-exists tests |

Classified from test names and imports; a few buckets may change when the bodies are reread in Phase C.

New tests required: config precedence and rejection; r=64/alpha=128; LoRA/QLoRA effective-batch parity; hash sampler and weight totals; loss values against a hand calculation and no NaN on a batch without targets; over-length boundary (1,024 passes, 1,025 rejected) with a stub tokenizer; tiny-Qwen adapter save/reload with no network; maturity cutoff vs the flag; refusal of row caps outside `smoke`; holdout gate and one-time lock; metadata completeness; fairness and rupee-weighted metrics; installed packages match the lock; XGBoost and neural model on the same eligible population; Hyperstack scripts reference only existing `sentinel.*` modules.

[Back to top](#top)

## 11. Phase C ordering (each step gated by its tests)

1. Config loader, `pyproject.toml` groups, regenerated `uv.lock`.
2. Data foundation: loader and split-tag checks, hash sampler with inverse-sampling weights, tokenisation with rejection, migrated validation checks, full train and validation token audit.
3. Scorer: r=64/alpha=128, LoRA and QLoRA, weighted loss, adapter save/reload on a tiny model.
4. Evaluation contract shared with `xgboost_benchmark` (retrained on the same eligible rows), bootstrap CIs, holdout gate.
5. Local registry, single Docker image, `uv` bootstrap.
6. Test migration and documentation. Deletion stays in Phase F.

Phase C acceptance: one canonical data, sampling, tokenisation, config and validation foundation; a classification-head fraud scorer; correct LoRA/QLoRA configuration; rewritten tests covering the old 52 plus the new safeguards; a working CPU smoke test and adapter reload test; no holdout access during training or calibration; no `sentinel_ft` deletion; no claim of GPU success.

[Back to top](#top)

## 12. Earlier decisions that still stand

- Training data is synthetic; temporal splits are train Jan–Oct 2025, validation Nov–Dec 2025, holdout Jan–Feb 2026. Holdout never reaches training or tuning.
- Prompt format `fmt-v1` must be identical in training and serving (LLD §5.3).
- Probability comes from the classification head, never parsed text (FR-ML-03, ADR-01).
- Local verification already done (CPU): 52 tests pass on both the local stack and the pinned 4.45.0/0.13.0 stack; adapter reload reproduces in-memory scores exactly on 200 rows. This proves reload reproducibility, not fraud-detection quality.

[Back to top](#top)

## 13. Open items

- Confirm that each gold prompt equals its SFT prompt (not checked).
- Reread test bodies to confirm migration buckets.
- Decide whether `scripts/download_model.py` (offline model fetch) is needed.
- Check whether `hyperstack_deploy.sh`'s results-archiving step exists in `hyperstack/remote.sh`.
- Root `README.md` has a mangled `& uiun_service.ps1` command and Euron references; fix in Phase G.
- Phase G documentation rewrite: `CLAUDE.md`, `projecttree.md`, `Finetuning/README.md`, `docs/deployment/HYPERSTACK_DEPLOY.md`, `docs/model_training/FINE_TUNING_PROGRESS.md`.

[Back to top](#top)

## Status update (2026-12-04)
Lean implementation done in `sentinel_ft/`: strict config, hash sampler, 1,024-token rejection, label cutoff, natural-prevalence validation, gated holdout, XGBoost cutoff, pinned requirements, prepared Hyperstack scripts. Full suite: 126 passed, 1 skipped (pins enforced on the VM only). Docs consolidated under `docs/`. Not done: legacy removal (awaiting approval), GPU/QLoRA run, Docker image, xgboost tests (package not installed locally).

**Rename (2026-12-04):** the canonical package was renamed from `sentinel/` to `sentinel_ft/` at the repo root at the user's request. In this record, `Finetuning/sentinel_ft/...` is the legacy package, and a bare `sentinel_ft/` at the root (or any earlier `sentinel/` mention) is the canonical one. The legacy package shares the name until it is removed.

**Later 2026-12-04:** `Finetuning/output/datasets/` and `hf_cache/` deleted on explicit approval; component requirement pins aligned; xgboost and ui tests verified in a throwaway 3.12 venv.

**Cleanup (2026-12-04):** the empty `sentinel_model/` placeholder, `tests/_retired/`, `docs/data_governance/` (a 0-byte reason-code file) and the personal `docs/career/` were removed on request. Recreate `sentinel_model/` when a registry is implemented; the reason-code definitions (CRD section 9.3) still need a real document. The pre-cleanup zip backup contains all of them.

[Back to top](#top)
