<a id="top"></a>

# SENTRIX AI: project requirements

Working summary of the requirements for the first experiment, recorded 2026-12-04 from the project owner's brief.
The authoritative specifications remain the `.docx` files in this folder and in `docs/architecture/`. Where this page and a `.docx` disagree, raise it; do not silently pick one.

> **Client name.** The project owner has confirmed the fictional client is **Nexora Payments Technologies Pvt. Ltd.** This is the source of truth. The `.docx` specifications in this folder and in `docs/architecture/` still say *PayVista*; they are unchanged and should be updated separately.

**Status labels:** Implemented, Tested, Not yet tested, Planned. A requirement listed here is not a claim that it is already built.

## Contents

1. [1. Identity](#1-identity)
2. [2. Business requirements](#2-business-requirements)
3. [3. Dataset for the first experiment](#3-dataset-for-the-first-experiment)
4. [4. Machine-learning requirements](#4-machine-learning-requirements)
5. [5. Infrastructure (Hyperstack)](#5-infrastructure-hyperstack)
6. [6. Evaluation requirements](#6-evaluation-requirements)
7. [7. Platform components (requirements, not a claim of completion)](#7-platform-components-requirements-not-a-claim-of-completion)
8. [8. Tools and governance](#8-tools-and-governance)
9. [9. Phases](#9-phases)
10. [10. GPU readiness checklist (before connecting Hyperstack)](#10-gpu-readiness-checklist-before-connecting-hyperstack)

Unfamiliar word? See the [glossary](../../README.md#14-glossary).

## 1. Identity

- Project: **SENTRIX AI** (Intelligent Fraud & Risk Intelligence Platform), by Saffronyx AI. Model: **SENTRIX-LM**.
- Tagline: *Detect. Decide. Defend.* Engineering philosophy: **the model advises, the policy decides.**
- The goal is a complete, evaluated fraud-detection system, not only a fine-tuned LLM.

[Back to top](#top)

## 2. Business requirements

The platform must identify potentially fraudulent transactions, compute a fraud probability, assign a risk category, recommend **ALLOW / REVIEW / BLOCK**, identify reason codes, explain each decision, support human review, track performance, and support monitoring and retraining.

```mermaid
flowchart LR
    T["Payment"] --> F["Feature engineering + validation"]
    F --> S["Scoring: XGBoost baseline / SENTRIX-LM"]
    S --> C["Calibration + policy rules"]
    C --> A["ALLOW (low risk)"]
    C --> R["REVIEW (uncertain)"]
    C --> B["BLOCK (high risk)"]
    A --> L["Reason codes, explanations, audit log, monitoring"]
    R --> L
    B --> L
```

The model produces a score. The policy engine applies thresholds and business rules to decide.

[Back to top](#top)

## 3. Dataset for the first experiment

The first experiment uses the **100K dataset**. The separate 1M dataset stays separate and must not be mixed in.

| Component | Records |
|---|---:|
| Total transactions | 100,000 |
| Warmup (separate) | 10,000 |
| SFT train | 72,050 |
| SFT validation | 14,061 |
| SFT holdout | 13,889 |

Identity: `sentinel-4f2d39e4323dd482`, version 1.0.0, source `supabase_db_kit/data`.

Required controls:
- Verify the manifest and SHA-256 hashes; verify train and validation row counts.
- Same train and serve feature engineering; prevent leakage.
- Enforce the 60-day label maturity during training.
- Deterministic sampling with correct sample weights.
- Holdout isolated until the final evaluation.
- Record dataset id, version and manifest hash in the model metadata.

These are requirements. The current `sentinel/` code does not yet enforce the manifest check, label maturity, sample weights or holdout isolation; treat each as open work until the code and tests show it.

[Back to top](#top)

## 4. Machine-learning requirements

**XGBoost baseline (mandatory, trained before the LLM experiment):** same 100K snapshot, same splits, approved feature set and weighting, reproducible, artifacts and metadata saved. Comparing models trained on different dataset versions is not valid.

**SENTRIX-LM:**

| Component | Configuration |
|---|---|
| Base model | Qwen2.5-0.5B |
| Fine-tuning | LoRA and QLoRA |
| LoRA rank / alpha | 64 / 128 |
| QLoRA quantization | 4-bit NF4 |
| Outputs | 1 fraud + 8 reason codes (nine retained) |
| Initial reason-code loss weight | 0.0 (explanation training deferred) |
| Training data | the approved 100K dataset |

[Back to top](#top)

## 5. Infrastructure (Hyperstack)

NVIDIA CUDA GPU with enough VRAM for the chosen quantization and batch size, Python 3.12, CUDA-compatible PyTorch, compatible Transformers, PEFT, bitsandbytes, storage for data, model cache, checkpoints and logs, and Docker if training in a container.
Do not pick a GPU by name alone: confirm actual VRAM, availability, hourly cost and storage before provisioning.
**Hyperstack connectivity and GPU compatibility are unverified.** Reconcile the original AWS Mumbai data-residency requirement before moving project data to Hyperstack.

[Back to top](#top)

## 6. Evaluation requirements

| Metric | Purpose |
|---|---|
| PR-AUC, ROC-AUC | Discrimination |
| Precision, recall, precision at BLOCK | Decision quality |
| ECE | Calibration |
| Rupee-weighted recall | Financial impact |
| Review volume | Operational workload |
| Fairness by age and region | Group performance |

Also: bootstrap confidence intervals, threshold analysis from 0.05 to 0.95, temperature scaling versus isotonic calibration, validation-only threshold selection, and a final holdout evaluation only after explicit approval.

**Targets:** recall ≥ 85%; precision at BLOCK ≥ 70%; PR-AUC ≥ 0.80; explanation factual correctness ≥ 90%; p99 latency ≤ 250 ms; p50 ≤ 80 ms; uptime ≥ 99.95%; inference cost ≤ ₹4 per 1,000 transactions; fraud losses ≤ 6.4 bps; false declines/reviews ≤ 1.4%; REVIEW queue ≤ 12,000 per day.
**Go/no-go:** the LLM must beat XGBoost by at least +0.03 absolute PR-AUC to replace it as the scorer. Otherwise keep the hybrid: XGBoost scores, the explanation layer adds context.

**Known differences from the current code:** `sentinel/evaluate.py` implements Platt calibration only (no temperature scaling or isotonic), ECE and threshold metrics. Bootstrap intervals, rupee-weighted recall, review volume and age/region fairness are not implemented.

[Back to top](#top)

## 7. Platform components (requirements, not a claim of completion)

Data ingestion, feature engineering, fraud scoring, policy engine, reason-code engine, explanation service, review interface, API layer, database, monitoring, audit logging, model registry. This repository implements the scorer, an API, a baseline and a dashboard; the rest are planned.

[Back to top](#top)

## 8. Tools and governance

Python 3.12, XGBoost, PyTorch, Transformers, PEFT, bitsandbytes, pandas, NumPy, scikit-learn, FastAPI, PostgreSQL or other approved storage, Docker, Hyperstack, Git; exact versions locked and tested together before GPU execution.
Governance: access restrictions, secret protection, dataset provenance, model versioning, reproducible experiments, audit trails, holdout protection, leakage prevention, human approval for high-impact policy changes, drift monitoring, residency and retention controls. **No real payment data goes to a cloud environment until authorization and residency are approved.**

[Back to top](#top)

## 9. Phases

Follows the course instructor's flow:

1. Requirements and architecture (the `.docx` documents).
2. Data in Supabase; fine-tune on a GPU VM: LoRA, then QLoRA (see [HYPERSTACK.md](../deployment/HYPERSTACK.md)).
3. Sanity-check and serve the model.
4. Benchmark against the client's XGBoost (go/no-go: +0.03 absolute PR-AUC).
5. Infrastructure planning: deployment, security, authentication, scaling.
6. Code walkthrough, then deployment.

[Back to top](#top)

## 10. GPU readiness checklist (before connecting Hyperstack)

- [ ] Ensure XGBoost and SENTRIX-LM use identical data
- [ ] Verify the LoRA and QLoRA configuration
- [ ] Verify CUDA / PyTorch / bitsandbytes compatibility (`hyperstack/check.sh --full`)
- [ ] Validate the evaluation and calibration pipeline
- [ ] Run the offline test suite (`python -m pytest tests/ -q`; last run: 14 passed, 1 skipped)
- [ ] Review the data-residency approval before any transfer

The immediate priority is correct data, baseline, pipeline and evaluation, not a bigger GPU: a GPU speeds up training but cannot repair a flawed experiment.

[Back to top](#top)
