<a id="top"></a>

# sentrix-llm-finetuning

**SENTRIX AI** (Intelligent Fraud & Risk Intelligence Platform, by Saffronyx AI) needs a fraud model it can own. This repository teaches a small language model, **SENTRIX-LM**, to score card transactions and checks whether it beats the client's existing XGBoost model. **All data is synthetic.**

## Contents
1. [Names used here](#1-names-used-here)
2. [The idea in one minute](#2-the-idea-in-one-minute)
3. [The big picture](#3-the-big-picture)
4. [How one transaction is scored](#4-how-one-transaction-is-scored)
5. [The data](#5-the-data)
6. [Choosing the training rows](#6-choosing-the-training-rows)
7. [Training](#7-training)
8. [After training](#8-after-training)
9. [Comparing with XGBoost](#9-comparing-with-xgboost)
10. [What is in this repository](#10-what-is-in-this-repository)
11. [Where we are now](#11-where-we-are-now)
12. [Rules for this repository](#12-rules-for-this-repository)
13. [Getting started](#13-getting-started)
14. [Glossary](#14-glossary)

## 1. Names used here
| Name | Meaning |
|---|---|
| **SENTRIX AI** | the project: an Intelligent Fraud & Risk Intelligence Platform, by Saffronyx AI |
| **SENTRIX-LM** | the fraud model built in this repository |
| **Nexora Payments Technologies Pvt. Ltd.** | the fictional client (confirmed by the project owner) |
| "PayVista" and "Project SENTINEL" | the names in the five `.docx` specifications in `docs/`. They are unchanged; read them as Nexora and SENTRIX AI |
| `sentinel` | the older working name. It is still the name of the code folder `sentinel/`, the `SENTINEL_API_KEY` setting and some page titles. It is kept so nothing breaks |

[Back to top](#top)

## 2. The idea in one minute
The client already has a fraud model (XGBoost). It wants its own model that does the same job **and** explains its answer. For each transaction the model returns:
- a **fraud probability** (a number from 0 to 1),
- a **decision**: `ALLOW`, `REVIEW` or `BLOCK`,
- reason codes and a short explanation.

Two rules shape everything:
1. **The model advises, the policy decides.** The model only produces the probability. Fixed thresholds, chosen on validation data, turn it into ALLOW, REVIEW or BLOCK.
2. **It must earn its place.** SENTRIX-LM is used only if it beats XGBoost by **+0.03 PR-AUC** (absolute) on the same requests. If not, XGBoost scores and the language model only explains.

Reason codes are not trained yet, so the service returns none for now.

[Back to top](#top)

## 3. The big picture
The steps run in this order. The holdout stays locked until the very end.

```mermaid
flowchart LR
    A["1. Synthetic transactions<br/>100K rows"] --> B["2. Split by time<br/>train, validation, holdout"]
    B --> C["3. Choose training rows<br/>mature labels, 20 genuine per fraud"]
    C --> D["4. Fine-tune Qwen2.5-0.5B<br/>QLoRA on a GPU"]
    D --> E["5. Check on validation<br/>stop early, keep best weights"]
    E --> F["6. Calibrate and set thresholds<br/>ALLOW, REVIEW, BLOCK"]
    F --> G["7. Compare with XGBoost<br/>needs +0.03 PR-AUC"]
    G -->|"wins"| H["Use SENTRIX-LM to score"]
    G -->|"does not win"| I["XGBoost scores<br/>LM only explains"]
    B -.->|"locked until the final test"| J[("Holdout")]
```

[Back to top](#top)

## 4. How one transaction is scored
```mermaid
sequenceDiagram
    participant R as Scoring request
    participant P as Prompt builder
    participant M as SENTRIX-LM
    participant T as Thresholds
    R->>P: transaction details
    Note over P: a prompt over 1024 tokens is rejected, never cut
    P->>M: text prompt in the fmt-v1 format
    M->>T: fraud score from the classification head
    T-->>R: probability and ALLOW, REVIEW or BLOCK
```
- The **prompt** is plain text with five parts: `[TXN] [CUST] [CTX] [HIST] [TASK]`. Training and serving use exactly the same format (`fmt-v1`).
- The model is Qwen2.5-0.5B with a small **9-output head**: output 0 is fraud, outputs 1 to 8 are reason codes R01 to R08. The probability always comes from output 0, never from text the model writes.
- The service answers `POST /score` with six fields per transaction: `transaction_id, fraud_probability, decision, confidence, reason_codes, explanation`. This is our internal format. The client's contract has nine fields, so an adapter is still needed before deployment (issue #25 in the process log).

[Back to top](#top)

## 5. The data
The data is a synthetic 100K-transaction dataset (`sentinel-4f2d39e4323dd482`, version 1.0.0). It is **not stored in this repository**. It is split by time, so the model is always tested on transactions that come after the ones it learned from.

```mermaid
flowchart LR
    T["Train<br/>Jan-Oct 2025<br/>72,050 rows"] --> V["Validation<br/>Nov-Dec 2025<br/>14,061 rows"] --> H["Holdout<br/>Jan-Feb 2026<br/>13,889 rows<br/>LOCKED"]
```

| Split | Used for |
|---|---|
| Train | teaching the model |
| Validation | checking progress, stopping early, setting thresholds |
| Holdout | one final, honest test. Nothing may read it before that |

**Two safety checks:**
- **Dataset identity:** before training, the data files are compared with an approved manifest (id, version, sizes, hashes, row counts). Any difference stops the run.
- **Holdout guard:** every code path refuses to open the holdout. Only `python -m sentinel.evaluate --final --confirm-final-holdout` opens it, once per run. Thresholds and calibration never use holdout numbers.

[Back to top](#top)

## 6. Choosing the training rows
Fraud is rare, so the training rows are chosen in three steps (`sentinel/sampling.py`):
1. **Keep only rows whose label was known in time.** Fraud labels arrive weeks later. A row counts only if its label was available by the cutoff (`label_available_at <= 2025-11-01`).
2. **Keep every fraud row and exactly 20 genuine rows for each one.** The genuine rows are picked by a fixed SHA-256 ranking of `seed:transaction_id` (seed 42), so the choice does not depend on row order and can be repeated exactly.
3. **Give the genuine rows a weight.** Fraud rows weigh 1.0. Each genuine row weighs (all eligible genuine rows) divided by (genuine rows kept), so the loss still reflects the real mix.

```mermaid
flowchart LR
    A["Mature train rows<br/>57,811"] --> B["344 fraud<br/>57,467 genuine"]
    B --> C["Keep all 344 fraud<br/>keep 6,880 genuine"]
    C --> D["7,224 training rows<br/>genuine weight 8.3528"]
```

[Back to top](#top)

## 7. Training
The settings are **frozen**. They live in `sentinel/protocol.py` and the defaults of `sentinel/train.py`.

| Setting | Value | In plain words |
|---|---|---|
| Base model | Qwen2.5-0.5B | a small open language model (0.5 billion parameters) |
| Method | QLoRA, 4-bit NF4 with double quantization | train small add-on weights while the big model is stored in compressed 4-bit form |
| LoRA size | r=64, alpha=128, all linear layers | how big the add-on weights are |
| Batch size | 16 | transactions per training step |
| Learning rate | 2e-4 (cosine, 5% warm-up) | how big each learning step is |
| Epochs | 2 | passes over the training rows (about 904 steps) |
| Prompt length | at most 1,024 tokens | longer prompts are **rejected**, never cut |
| Loss | weighted binary cross-entropy on the fraud output | the score the model tries to lower; reason codes get weight 0.0 |
| Hardware | one CUDA GPU | QLoRA has **no CPU fallback**: no GPU means no run |

**Checking while training.** Every 100 steps the model scores the whole validation set. If PR-AUC does not improve by 0.001 for 3 checks in a row, training stops early. At the end, the **best** weights (not the last ones) are restored and saved.

The real run is one command: `bash hyperstack/train.sh --method qlora`. Details: [docs/model_training/FINE_TUNING_PROCESS.md](docs/model_training/FINE_TUNING_PROCESS.md).

[Back to top](#top)

## 8. After training
1. **Calibration (Platt):** adjusts the raw score so a probability of 0.30 really means about 30 percent.
2. **Two thresholds**, both set on validation data:
   - REVIEW: the lowest score that still catches at least **85 percent** of fraud (recall at least 0.85);
   - BLOCK: the lowest score where at least **70 percent** of blocked transactions are really fraud (precision at least 0.70), never below REVIEW.
3. **Results saved** in `output/<run>/`: the adapter (the trained add-on weights), `sentinel_config.json`, `calibration.json`, `metrics_validation.json`, `interval_validation.json`, `train_log.json` and `train.log`. There is no `metrics_holdout.json` unless the one-time final test was run.

[Back to top](#top)

## 9. Comparing with XGBoost
`xgboost_benchmark/` holds the client's existing XGBoost model, its code and its trained files. It is kept as it is and not retrained.

The comparison has one weakness: that XGBoost model was trained under an **older protocol** (all rows, a different class weighting, no label cutoff). A fair, controlled comparison needs a later XGBoost run with the same 20:1 rules (issue #19). A historical holdout report from the old baseline is deliberately **not** in this repository.

[Back to top](#top)

## 10. What is in this repository
| Folder or file | What it is |
|---|---|
| `sentinel/` | the fine-tuning code: data, rules, model, training, evaluation, scoring |
| `hyperstack/` | scripts for the GPU VM: setup, checks, training launcher, serving, synthetic smoke test |
| `tests/` | offline tests for SENTRIX-LM (a tiny random model stands in for Qwen) |
| `xgboost_benchmark/` | the XGBoost baseline: code, API, tests and existing trained files |
| `ui/` | a Streamlit dashboard for the benchmark |
| `docs/` | requirements, process, runbook, data rules, specifications and the process log |
| `Dockerfile.llm`, `docker-compose.yml` | serving images, for the later deployment step |
| `requirements.txt`, `pytest.ini` | dependencies and test settings |
| `check_repo_safety.py` | the check to run before every commit |
| `.gitignore`, `.gitattributes`, `.env.example` | keep-out rules, line-ending rules, and a placeholder settings template |

[Back to top](#top)

## 11. Where we are now
```mermaid
flowchart LR
    A["Holdout protection"]:::done --> B["Training consistency fixes"]:::done --> C["GPU scripts and tests"]:::done --> D["Repository on GitHub"]:::done --> E["GPU check and QLoRA run"]:::todo --> F["Benchmark against XGBoost"]:::todo --> G["Deploy"]:::todo
    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    classDef todo fill:#fff3cd,stroke:#b58900,color:#000
```
- **Checked on a normal computer (no GPU), offline:** the identity check, label cutoff, 20:1 sampling and weights, the loss, the length limit, early stopping and best-weight restore, calibration and thresholds, the scoring responses, and holdout protection.
- **Not checked yet (needs a GPU):** 4-bit loading, QLoRA training, memory use at batch 16, speed, and saving and reloading the adapter. **No GPU run has happened and the model's quality has not been measured.**
- **Not being run:** the synthetic smoke test (`hyperstack/smoke_qlora.sh`) is prepared but the owner decided to skip it.
- **Waiting for decisions:** which exact Qwen version to use and the dependency versions to pin; where real data may be stored (the architecture says AWS Mumbai); moving real data to a GPU host; how often to validate (about nine full passes over 14,061 rows); and the adapter to the client's nine-field format.

[Back to top](#top)

## 12. Rules for this repository
- **Never commit** passwords or keys (`.env`, `.ppk`, `.pem`), real transaction data, dataset manifests, holdout files or reports, training outputs, checkpoints or model weights.
- **This repository is public on GitHub.** Commit only what you would be happy to publish. Run `python check_repo_safety.py` before every commit.
- **Real-data training is not approved.** On a GPU VM, use `SKIP_DATA=1` for setup and checks.
- **Do not change** the baseline XGBoost files, and never tune settings on holdout numbers.

[Back to top](#top)

## 13. Getting started
```bash
python -m pytest tests -q        # offline tests on a normal computer (install requirements.txt first)
python check_repo_safety.py      # before each commit
```
- GPU VM steps (clone, PuTTY, setup, checks, results, deleting the VM): [docs/deployment/UPLOAD_AND_RUN.md](docs/deployment/UPLOAD_AND_RUN.md)
- Runbook, readiness checklist and troubleshooting: [docs/deployment/HYPERSTACK.md](docs/deployment/HYPERSTACK.md)
- All documents: [docs/README.md](docs/README.md). The running record of decisions is [docs/PROCESS_LOG.md](docs/PROCESS_LOG.md).

The VM costs money while it exists: stop or delete it when a stage ends, and before debugging a failure offline.

[Back to top](#top)

## 14. Glossary
| Term | Plain meaning |
|---|---|
| **ALLOW / REVIEW / BLOCK** | the three decisions: let it through, send to a person, stop it |
| **Adapter** | the small set of trained add-on weights saved after fine-tuning |
| **Baseline** | the existing model we compare against (XGBoost) |
| **Batch size** | how many transactions are used in one training step |
| **Calibration (Platt)** | a correction so a score of 0.30 means roughly 30 percent real fraud |
| **Classification head** | the small output layer on top of the language model that produces the scores |
| **Client (Nexora)** | the fictional payments company the project is built for. The specs call it PayVista |
| **Epoch** | one full pass over the training rows |
| **Early stopping** | ending training when validation stops improving |
| **fmt-v1** | the fixed text format of a transaction prompt |
| **Fine-tuning** | teaching an existing model a new job with extra training |
| **Fraud / genuine** | a transaction that was fraud, or one that was legitimate |
| **GPU / VRAM** | the graphics card used for training, and its memory |
| **Go / no-go** | the rule that SENTRIX-LM is used only if it beats XGBoost by +0.03 PR-AUC |
| **Holdout** | the locked final test data (Jan to Feb 2026), opened once at the very end |
| **Hyperstack** | the cloud provider that rents the GPU virtual machine (VM) |
| **Inverse weighting** | giving sampled-down genuine rows a larger weight so the real mix is kept |
| **Label maturity** | a fraud label is trusted only after enough time has passed for it to be known |
| **Learning rate** | how big each learning step is |
| **Logit** | the raw score before it becomes a probability |
| **LoRA** | training small add-on weights instead of the whole model |
| **Loss** | the number the model tries to make smaller while learning |
| **NF4 / 4-bit / quantization** | storing the big model in a compressed 4-bit form to save memory |
| **PR-AUC** | one number (0 to 1) for how well a model ranks fraud above genuine when fraud is rare; higher is better |
| **Precision** | of the transactions we flag, how many are really fraud |
| **Recall** | of all real fraud, how much we catch |
| **Prompt / token** | the text sent to the model, and the small pieces it is cut into |
| **QLoRA** | LoRA on a 4-bit compressed model |
| **Reason codes (R01-R08)** | short codes for why a transaction looks risky; not trained yet |
| **Residency** | the country or cloud region where data is allowed to be stored |
| **ROC-AUC** | another ranking score, less useful when fraud is very rare |
| **SENTINEL** | the older name of the project, still in some code names |
| **SENTRIX AI / SENTRIX-LM** | the project, and the model inside it |
| **Smoke test** | a short trial run to check the machinery works, not the quality |
| **Source of truth** | the one place whose content wins when copies disagree |
| **SHA / pin** | a fixed model version, and fixing a software version so results can be repeated |
| **Threshold** | the cut-off score that decides ALLOW, REVIEW or BLOCK |
| **Validation** | data used during training to check progress and set thresholds |
| **XGBoost** | the client's existing fraud model, built from decision trees |

[Back to top](#top)
