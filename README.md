<a id="top"></a>

# sentrix-llm-finetuning

**SENTRIX AI** (Intelligent Fraud & Risk Intelligence Platform, by Saffronyx AI) needs a fraud model it can own. This repository teaches a small language model, **SENTRIX-LM**, to score card transactions and checks whether it beats the client's existing XGBoost model. **All data is synthetic**: it was generated for demonstration, so that no confidential client information is used or exposed.

## Contents
1. [Names used here](#1-names-used-here)
2. [The idea in one minute](#2-the-idea-in-one-minute)
3. [The key numbers in plain words](#3-the-key-numbers-in-plain-words)
4. [The big picture](#4-the-big-picture)
5. [How one transaction is scored](#5-how-one-transaction-is-scored)
6. [The data](#6-the-data)
7. [Choosing the training rows](#7-choosing-the-training-rows)
8. [Training](#8-training)
9. [After training](#9-after-training)
10. [Comparing with XGBoost](#10-comparing-with-xgboost)
11. [The XGBoost baseline values explained](#11-the-xgboost-baseline-values-explained)
12. [What is in this repository](#12-what-is-in-this-repository)
13. [The shell scripts folder by folder](#13-the-shell-scripts-folder-by-folder)
14. [Where we are now](#14-where-we-are-now)
15. [Rules for this repository](#15-rules-for-this-repository)
16. [Getting started](#16-getting-started)
17. [Glossary](#17-glossary)

## 1. Names used here
| Name | Meaning |
|---|---|
| **SENTRIX AI** | the project: an Intelligent Fraud & Risk Intelligence Platform, by Saffronyx AI |
| **SENTRIX-LM** | the fraud model built in this repository |
| **Nexora Payments Technologies Pvt. Ltd.** | the client the project is built for |
| `sentinel` | the older working name. It is still the name of the code folder `sentinel/`, the `SENTINEL_API_KEY` setting and some page titles. It is kept so nothing breaks |

[Back to top](#top)

## 2. The idea in one minute
The client already has a fraud model (XGBoost). It wants its own model that does the same job **and** explains its answer. For each transaction the model returns:
- a **fraud probability** (a number from 0 to 1),
- a **decision**: `ALLOW`, `REVIEW` or `BLOCK`,
- reason codes and a short explanation.

Two rules shape everything:
1. **The model advises, the policy decides.** The model only produces the probability. Fixed thresholds, chosen on validation data, turn it into ALLOW, REVIEW or BLOCK.
2. **It must earn its place.** SENTRIX-LM is used only if it beats XGBoost by **+0.03 PR-AUC** (absolute; [what that means](#3-the-key-numbers-in-plain-words)) on the same requests. If not, XGBoost scores and the language model only explains.

Reason codes are not trained yet, so the service returns none for now.

[Back to top](#top)

## 3. The key numbers in plain words
A few numbers decide whether SENTRIX-LM is good enough. This section explains them with the **real validation results of the XGBoost baseline**: 14,061 transactions, of which 89 are fraud. Figures marked *derived* are simple arithmetic on those results.

### 3.1 The four outcomes of one decision
Say the model flags a transaction, meaning it sends it to REVIEW. Every transaction ends up in one of four boxes:

```mermaid
flowchart TB
    A["14,061 transactions<br/>89 fraud, 13,972 genuine"] --> B["Flagged for REVIEW<br/>349"]
    A --> C["Not flagged<br/>13,712"]
    B --> D["Fraud caught<br/>about 76"]
    B --> E["Genuine flagged<br/>about 273"]
    C --> F["Fraud missed<br/>about 13"]
    C --> G["Genuine passed<br/>about 13,699"]
```

| Box | Technical name | What it costs or earns |
|---|---|---|
| Fraud caught | true positive | the goal: money saved |
| Genuine flagged | **false positive** (a false alarm) | a reviewer's time and an annoyed customer |
| Fraud missed | **false negative** | money lost |
| Genuine passed | true negative | the normal case |

### 3.2 Precision, recall and false-positive rate
| Number | The question it answers | In the example above | Meaning |
|---|---|---|---|
| **Precision** | When we flag something, how often is it really fraud? | 76 of 349 = **21.8%** | about 1 flag in 5 is real fraud |
| **Recall** | Of all the fraud, how much do we catch? | 76 of 89 = **85.4%** | about 6 of every 7 frauds |
| **False-positive rate** | Of all genuine transactions, how many do we wrongly flag? | 273 of 13,972 = **1.95%** | about 1 in 50 genuine payments |

**The trade-off.** The **threshold** is the score above which a transaction is flagged. Lower it and you catch more fraud (recall rises) but flag more genuine payments (precision falls). The baseline's two thresholds show both ends:

| Threshold | Flagged | Precision | Recall |
|---|---|---|---|
| BLOCK (strict, 0.6017) | 7 | 71.4% | 5.6% |
| REVIEW (lenient, 0.0516) | 349 | 21.8% | 85.4% |

### 3.3 Why not just "accuracy"
A model that says "genuine" for every transaction is right 13,972 times out of 14,061, an **accuracy of 99.37%** (*derived*), and catches no fraud at all. When fraud is rare, accuracy looks great and means nothing. That is why this project uses precision, recall and PR-AUC.

### 3.4 PR-AUC
1. The model gives every transaction a score.
2. Imagine sliding the threshold from very strict to very lenient. At each position you get a pair: recall and precision (as in the table above, but with many more points).
3. Draw those points with recall across and precision up. That line is the **precision-recall curve**.
4. **PR-AUC is the area under that curve**: PR stands for precision-recall, AUC for "area under the curve". It is one number from 0 to 1.

| PR-AUC | Meaning |
|---|---|
| 1.0 | perfect: every flag is fraud and every fraud is caught |
| 0.280 | the XGBoost baseline on validation |
| about 0.006 | guessing at random: it equals the fraud rate, 89 of 14,061 (*derived*) |

Higher is better. It is the main number because it looks only at how well fraud is found; the huge number of easy genuine transactions cannot inflate it.

### 3.5 What "+0.03 PR-AUC" means
The go/no-go rule says SENTRIX-LM replaces XGBoost as the scorer only if its PR-AUC is **at least 0.03 higher**, on the same data and protocol.

| Reading | Calculation | Bar for SENTRIX-LM |
|---|---|---|
| **Absolute +0.03** (the rule) | 0.280 + 0.03 | **0.310** |
| Relative +3% (not the rule) | 0.280 x 1.03 | 0.288 (*derived*) |

"Absolute" means you **add** 0.03 to the number; "relative" would mean a percentage of the old number. The idea behind a margin is that a tiny edge could be luck, and a new model brings extra cost and effort, so it must be clearly better.
The decision, step by step:

```mermaid
flowchart TB
    A["Score both models<br/>on the same data and protocol"] --> B{"SENTRIX-LM PR-AUC<br/>at least XGBoost + 0.03?"}
    B -->|"yes"| C["SENTRIX-LM becomes the scorer"]
    B -->|"no"| D["XGBoost keeps scoring<br/>SENTRIX-LM only explains"]
```

- If SENTRIX-LM reaches the bar, it becomes the scorer. If not, **XGBoost scores and the language model only explains.**
- **Be careful:** with only 89 fraud cases, PR-AUC moves a lot from a few lucky or unlucky cases, so a gap of 0.03 can be noise. The baseline was also trained under an older protocol, so a fair comparison needs the matched XGBoost retrain (issue #19). The bar of 0.310 holds only if both models are compared on this same validation split, which is not decided yet.

### 3.6 Other numbers you will meet
| Number | Plain meaning |
|---|---|
| **ROC-AUC** | like PR-AUC, but it also counts the easy genuine transactions, so it is high (0.988 for the baseline) even for a modest model. We use it as a side check only |
| **ECE** | how far the probabilities a model states are from how often it is really right; smaller is better (0.0020 for the baseline). See [After training](#9-after-training) |
| **Log loss** (cross-entropy) | a penalty that grows when a model is confidently wrong; the number training tries to lower |
| **Calibration** | adjusting scores so that "30%" really means about 30 out of 100 |

[Back to top](#top)

## 4. The big picture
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

## 5. How one transaction is scored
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

## 6. The data
The data is a synthetic 100K-transaction dataset (`sentinel-4f2d39e4323dd482`, version 1.0.0). It was **generated for demonstration purposes so that confidential client information stays confidential**: it behaves like transaction data but describes no real customer. It is **not stored in this repository**.

**Words used in this repository.** "The 100K dataset" is that approved synthetic demo dataset. "Smoke-test data" is the tiny set that `hyperstack/make_synthetic_data.py` generates on the VM for the optional smoke test. Where older text says "real data", it means the 100K dataset, never client data. It is split by time, so the model is always tested on transactions that come after the ones it learned from.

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

**Who may open the holdout:**

```mermaid
flowchart LR
    T["Training"] -.->|"refused by the guard"| H[("Holdout<br/>Jan-Feb 2026")]
    E["Evaluation on validation"] -.->|"refused"| H
    S["Serving and dashboard"] -.->|"refused"| H
    F["evaluate --final --confirm-final-holdout<br/>once per run"] ==> H
```

[Back to top](#top)

## 7. Choosing the training rows
Fraud is rare, so the training rows are chosen in three steps (`sentinel/sampling.py`):
1. **Keep only rows whose label was known in time.** Fraud labels arrive weeks later. A row counts only if its label was available by the cutoff (`label_available_at <= 2025-11-01`).
2. **Keep every fraud row and exactly 20 genuine rows for each one.** The genuine rows are picked by a fixed SHA-256 ranking of `seed:transaction_id`. A **hash** such as SHA-256 scrambles text into a fixed code, and the **seed** (42) is the starting number, so the "random" choice is exactly the same every time and does not depend on row order.
3. **Give the genuine rows a weight.** Fraud rows weigh 1.0. Each genuine row weighs (all eligible genuine rows) divided by (genuine rows kept), so the loss still reflects the real mix.

```mermaid
flowchart LR
    A["Mature train rows<br/>57,811"] --> B["344 fraud<br/>57,467 genuine"]
    B --> C["Keep all 344 fraud<br/>keep 6,880 genuine"]
    C --> D["7,224 training rows<br/>genuine weight 8.3528"]
```

[Back to top](#top)

## 8. Training
The settings are **frozen**. They live in `sentinel/protocol.py` and the defaults of `sentinel/train.py`.

| Setting | Value | In plain words |
|---|---|---|
| Base model | Qwen2.5-0.5B | a small open language model (0.5 billion parameters) |
| Method | QLoRA, 4-bit NF4 with double quantization | train small add-on weights while the big model is stored in compressed 4-bit form |
| LoRA size | r=64, alpha=128, all linear layers | how big the add-on weights are: `r` is their size and `alpha` scales how strongly they act. "All linear layers" means they are attached to every standard weight-matrix layer of the model |
| Batch size | 16 | transactions per training step |
| Learning rate | 2e-4 (cosine, 5% warm-up) | how big each learning step is. **Warm-up** starts with smaller steps for the first 5% of training; **cosine** then shrinks the step smoothly towards the end |
| Epochs | 2 | passes over the training rows (about 904 steps) |
| Prompt length | at most 1,024 tokens | longer prompts are **rejected**, never cut |
| Loss | weighted binary cross-entropy on the fraud output | the penalty the model tries to lower; it grows when the model is confidently wrong, and the weights make fraud rows count properly. Reason codes get weight 0.0 |
| Hardware | one CUDA GPU | QLoRA has **no CPU fallback**: no GPU means no run |

**Checking while training.** Every 100 steps the model scores the whole validation set. If PR-AUC does not improve by 0.001 for 3 checks in a row, training stops early. At the end, the **best** weights (not the last ones) are restored and saved.

**LoRA and QLoRA.** The table above describes the intended GPU experiment, **QLoRA**. The code's default method is plain **LoRA** (the same add-on weights without the 4-bit compression). The course flow runs LoRA first as a preliminary stage and QLoRA second, and they are two separate experiments, not one run. Section 16 lists both commands. The QLoRA command is `bash hyperstack/train.sh --method qlora`. Details: [docs/model_training/FINE_TUNING_PROCESS.md](docs/model_training/FINE_TUNING_PROCESS.md).

**QLoRA in one picture.** The big model is frozen and stored in compressed 4-bit form, so it needs little memory. Only the small add-on weights and the output head are trained:

```mermaid
flowchart LR
    Q["Qwen2.5-0.5B<br/>frozen, stored in 4-bit"] --> L["LoRA add-on weights<br/>small, trained"]
    L --> H["Classification head<br/>9 outputs, trained"]
    H --> O["Fraud score<br/>reason scores not trained yet"]
    T["Weighted training rows"] -.->|"updates"| L
    T -.->|"updates"| H
```

**Early stopping as a loop.** This is what happens every 100 steps:

```mermaid
flowchart TB
    A["Train 100 steps"] --> B["Score the validation set<br/>PR-AUC"]
    B --> C{"Better than the best so far<br/>by more than 0.001?"}
    C -->|"yes"| D["Keep a copy of these weights<br/>as the best"]
    C -->|"no"| E["Count one miss"]
    D --> F{"3 misses in a row<br/>or training finished?"}
    E --> F
    F -->|"no"| A
    F -->|"yes"| G["Restore the best weights<br/>and save the adapter"]
```

[Back to top](#top)

## 9. After training
1. **Calibration (Platt):** adjusts the raw score so a probability of 0.30 really means about 30 percent.
2. **Two thresholds**, both set on validation data:
   - REVIEW: the lowest score that still catches at least **85 percent** of fraud (recall at least 0.85);
   - BLOCK: the lowest score where at least **70 percent** of blocked transactions are really fraud (precision at least 0.70), never below REVIEW.
3. **Results saved** in `output/<run>/`: the adapter (the trained add-on weights), `sentinel_config.json`, `calibration.json`, `metrics_validation.json`, `interval_validation.json`, `train_log.json` and `train.log`. There is no `metrics_holdout.json` unless the one-time final test was run.

The two thresholds cut the score range into three zones. The picture uses the **XGBoost baseline's** thresholds as an example, because SENTRIX-LM's are not fitted yet:

```mermaid
flowchart LR
    S0["Score 0%<br/>looks genuine"] --> A["ALLOW<br/>below 5.16%"]:::zoneAllow
    A --> R["REVIEW<br/>5.16% to 60.17%<br/>a person checks"]:::zoneReview
    R --> B["BLOCK<br/>60.17% and above"]:::zoneBlock
    B --> S1["Score 100%<br/>looks like fraud"]
    classDef zoneAllow fill:#d4edda,stroke:#2e7d32,color:#000
    classDef zoneReview fill:#fff3cd,stroke:#b58900,color:#000
    classDef zoneBlock fill:#f8d7da,stroke:#b71c1c,color:#000
```

[Back to top](#top)

## 10. Comparing with XGBoost
`xgboost_benchmark/` holds the client's existing XGBoost model, its code and its trained files. It is kept as it is and not retrained.

The comparison has one weakness: that XGBoost model was trained under an **older protocol** (all rows, a different class weighting, no label cutoff). A fair, controlled comparison needs a later XGBoost run with the same 20:1 rules (issue #19). A historical holdout report from the old baseline is deliberately **not** in this repository.

[Back to top](#top)

## 11. The XGBoost baseline values explained
**XGBoost** stands for **eXtreme Gradient Boosting**. It builds a fraud model from many small decision trees, a decision tree being a short chain of yes/no questions such as "was the amount more than 10 times the customer's average?". "Boosting" means the trees are added one after another, and each new tree is trained to fix the mistakes the earlier trees still make; the final answer is the combined vote of all of them. It is fast, works well on tables of numbers, and is a common choice for fraud scoring. The client's baseline is stored in `xgboost_benchmark/artifacts/`. This section explains its values in plain words. They come from `artifacts/meta.json`, `artifacts/metrics_validation.json`, the trainer defaults in `xgboost_benchmark/train.py` and [docs/components/xgboost_benchmark.md](docs/components/xgboost_benchmark.md). Numbers marked *derived* are my arithmetic on those values.

**Read this first:** the stored model was trained under the **older protocol** (all rows, a square-root class weight, no label cutoff). It is kept as the historical baseline and is not retrained. The validation numbers are also a little **optimistic**, because the validation data chose the stopping point, the calibration and both thresholds (the holdout was deliberately not used).

### 10.1 What the model looks at (28 features)
Every feature is read from the same `fmt-v1` prompt text the language model sees (`features.py`), so both models get the same information. There are 25 numbers and 3 categories (`mcc` merchant type, `channel`, `weekday`).

| Group | Features | In plain words |
|---|---|---|
| Amount | `amt`, `amt_ratio`, `amount_24h`, `avg_90d`, `amt_vs_hist_max` | how big this payment is, compared with the customer's usual and recent spending |
| Speed of activity | `txns_1h`, `txns_30d`, `fails_24h` | how many payments in the last hour and month, and how many failed attempts in the last 24 hours |
| Time | `hour`, `night`, `weekday` | when it happened |
| Customer | `age`, `acct_age_days` | who the customer is and how old the account is |
| Device and place | `new_device`, `new_city`, `geo_mismatch`, `dist_km`, `device_users_7d` | a new device or city, distance to the merchant, how many people used the device |
| Recent history | `hist_n`, `hist_mean_amt`, `hist_max_amt`, `hist_recency_days`, `hist_n_24h`, `hist_n_cities`, `hist_city_seen`, `hist_same_mcc` | facts taken from the customer's last transactions shown in the prompt |
| Categories | `mcc`, `channel` | merchant type (10 kinds) and payment channel (UPI, card, wallet, net banking) |

The meanings are read from the feature names and the scenario data in `scenarios.json`.

**What mattered most** (feature importance, share of the model's decisions): `fails_24h` 36.5%, `amt_ratio` 24.2%, `amt_vs_hist_max` 4.8%, `amt` 4.0%, `txns_1h` 3.4%. The top two alone are about 61% (*derived*): failed attempts, and a payment that is large compared with the customer's average. `geo_mismatch` (0.02%) and `hist_city_seen` (0.04%) barely matter.

### 10.2 Model settings (`params` in `meta.json`)
| Setting | Value | In plain words |
|---|---|---|
| `objective` | `binary:logistic` | answer "fraud or not" as a probability |
| `eval_metric` | `aucpr`, `logloss` | the scores watched while training (PR-AUC, and log loss, a penalty for confident wrong answers) |
| `max_depth` | 5 | each tree asks at most 5 questions in a row |
| `eta` | 0.03 | the learning rate: each new tree changes the answer only a little |
| `subsample`, `colsample_bytree` | 0.8, 0.8 | each tree sees 80% of the rows and 80% of the features, to avoid memorising |
| `min_child_weight`, `lambda` | 5, 1.0 | rules that stop trees fitting tiny groups of rows |
| `scale_pos_weight` | 12.79 | counts each fraud row 12.79 times as much. It is the square root of genuine rows per fraud row, (72,050 minus 438) / 438 = 163.5, so sqrt = 12.79 (*derived*) |
| `tree_method`, `device` | `hist`, `cpu` | the fast histogram method, run on the processor |
| `max_cat_to_onehot` | 16 | how categories are encoded |
| `seed` | 42 | makes the run repeatable |
| `best_iteration` | 1154 | the model kept 1,154 trees. Training could run up to 3,000 rounds and stops after 200 rounds without improvement |

### 10.3 Training data and the new defaults
| | Stored baseline (older protocol) | New trainer defaults (never run) |
|---|---|---|
| Rows | all 72,050 train rows (438 fraud, 0.61%) | the same 7,224 rows as SENTRIX-LM |
| Label cutoff | none | `2025-11-01` |
| Genuine per fraud | all of them | exactly 20 |
| Class weight (`scale_pos_weight`) | 12.79 | 1.0, with inverse sampling weights doing the job (a second weight would count twice) |
| Training time | 12.6 seconds on a CPU (XGBoost 3.4.1) | |

### 10.4 Calibration and thresholds
- **Platt calibration** turns the raw score into a probability: `p = 1 / (1 + e^-(a x score + b))`, with `a = 0.648` and `b = -1.251`.
- **REVIEW threshold 0.0516:** a transaction with a probability of 5.16% or more goes to a person. It was chosen so at least **85%** of fraud is caught (target recall 0.85).
- **BLOCK threshold 0.6017:** 60.17% or more is blocked. It was chosen so at least **70%** of blocked transactions are really fraud (target precision 0.70).

### 10.5 Results on the validation split (14,061 rows, 89 fraud)
| Value | Result | In plain words |
|---|---|---|
| Fraud rate (*derived*) | 0.63% | about 1 transaction in 160 is fraud, so a model guessing at random would score a PR-AUC of only about 0.006 |
| **PR-AUC** | **0.280** | how well fraud is ranked above genuine when fraud is rare; this is the number the go/no-go uses |
| ROC-AUC | 0.988 | looks excellent, but it is easy to score high when fraud is rare, which is why PR-AUC matters more |
| ECE | 0.0020 | predicted probabilities are off by only 0.2 percentage points on average (flattering, because validation also set the calibration) |
| At REVIEW | 349 flagged; precision 21.8%; recall 85.4%; false-positive rate 1.95% | about 76 of the 89 frauds are caught (*derived*), at the cost of sending about 273 genuine transactions to a person |
| At BLOCK | 7 flagged; precision 71.4%; recall 5.6%; false-positive rate 0.014% | 5 of 7 blocks were fraud (*derived*), but only 5 of 89 frauds are blocked outright |

### 10.6 How these values compare with the targets
| Target (requirements) | Baseline on validation | Reading |
|---|---|---|
| Recall at least 85% | 85.4% at REVIEW | just met |
| Precision at BLOCK at least 70% | 71.4% | met, but on only 7 transactions |
| PR-AUC at least 0.80 | 0.280 | **far below** the system target |
| Go/no-go: SENTRIX-LM must beat XGBoost by +0.03 PR-AUC | the bar would be about **0.31** (0.280 + 0.03, *derived*) | only if both are compared on this same split and protocol, which is not decided yet |

**Be careful with small numbers.** With only 89 fraud rows, PR-AUC moves a lot from a few lucky or unlucky cases, so a difference of 0.03 can be noise. A fair comparison needs the matched XGBoost retrain (issue #19) and, ideally, confidence intervals.

### 10.7 The XGBoost service
| Value | Meaning |
|---|---|
| Port 8001 | where the API listens |
| `/health`, `/stats`, `/score`, `/samples`, `/scenarios` | status, validation metrics, scoring (the same six-field answer as the LLM), labelled sample rows, and test cases |
| `X-API-Key` header | needed on every call except `/health` when `XGB_API_KEY` is set. Always set it before exposing the service |
| `/samples` | train and validation only; asking for the holdout returns 403 |
| `scenarios.json` | 7 hand-made test transactions, each with the decision we expect (ALLOW, REVIEW or BLOCK) |

[Back to top](#top)

## 12. What is in this repository
How the folders work together:

```mermaid
flowchart LR
    D["Dataset<br/>not in this repository"] --> S["sentinel/<br/>train, evaluate, score"]
    D --> X["xgboost_benchmark/<br/>the baseline"]
    H["hyperstack/<br/>GPU VM scripts"] --> S
    T["tests/"] -.->|"checks"| S
    S --> O["output/ run folder<br/>adapter, calibration, metrics<br/>never committed"]
    S --> U["ui/<br/>benchmark dashboard"]
    X --> U
```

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

## 13. The shell scripts folder by folder
A **shell script** (`.sh`) is a short text file of commands that Bash runs for you, so a long job becomes one command. There are 9 in this repository. Each one first moves to the repository root, so you can start it from any folder. The scripts in `hyperstack/` run **on the GPU VM**, except `remote.sh`, which runs on your own computer.

The order for the GPU VM:
```mermaid
flowchart LR
    A["setup_vm.sh<br/>build the environment"] --> B["check.sh --full<br/>GPU, libraries, tests"]
    B --> L["train.sh<br/>LoRA, preliminary stage, not approved"]
    L --> C["train.sh --method qlora<br/>separate QLoRA experiment, not approved"]
    C --> D["serve.sh<br/>API on port 8000, later"]
    B -.-> S["smoke_qlora.sh<br/>optional, not requested"]
    L -.-> H["_tmux_run.sh<br/>helper, never run by hand"]
    C -.-> H
    D -.-> H
```

Inside `smoke_qlora.sh` (optional, not requested):

```mermaid
flowchart LR
    A["0. Record versions<br/>output/smoke_env.txt"] --> B["1. Full tests<br/>QLoRA test must run"] --> C["2. Make synthetic data"] --> D["3. Train 30 steps<br/>validate every 10"] --> E["4. Evaluate and sample"] --> F["5. Verify<br/>SMOKE PASSED or FAILED"]
```

### hyperstack/ (GPU VM scripts)
| Script | Runs on | What it does | Command | Status now |
|---|---|---|---|---|
| `setup_vm.sh` | the VM | Checks the GPU and at least 15 GB of free disk. Installs system packages (Python venv, pip, tmux, curl). Creates the `.venv` environment, installs PyTorch for CUDA (2.8.0, falling back to 2.7.1 for older drivers) and `requirements.txt`. Caches the Qwen2.5-0.5B and tiny test-model weights. Downloads the 100K dataset only when `SKIP_DATA` is not 1. Safe to run again | `SKIP_DATA=1 bash hyperstack/setup_vm.sh` | **First step.** Always use `SKIP_DATA=1` until real data is approved |
| `check.sh` | the VM | A one-screen health check: GPU, disk, tmux, PyTorch with CUDA, library versions, cached Qwen weights, a running training job, the latest finished run's validation scores and whether the API is up. `--full` also loads Qwen on the GPU, runs a 4-bit (bitsandbytes) test and runs the whole test suite | `SKIP_DATA=1 bash hyperstack/check.sh --full` | **Second step.** The first real GPU check |
| `smoke_qlora.sh` | the VM | The synthetic QLoRA smoke test in 6 steps: record the software versions in `output/smoke_env.txt`, run the test suite (the QLoRA test must really run), generate synthetic data, train 30 steps with validation every 10, evaluate and sample, then verify the results. Prints SMOKE PASSED or SMOKE FAILED | `bash hyperstack/smoke_qlora.sh` | Prepared. **The owner chose not to run it** |
| `train.sh` | the VM | Starts the full training on the 100K dataset in a background tmux session called `train`, so it survives a dropped connection. Refuses to start while another run is going unless `FORCE=1`. Writes `output/last_train.log` and checks after 8 seconds that it really started | `bash hyperstack/train.sh` (LoRA, the default) or `bash hyperstack/train.sh --method qlora` (nothing else: the rest are the frozen defaults). Two separate runs | **Not approved** (see section 14 for exactly what is outstanding) |
| `_tmux_run.sh` | the VM | An internal helper that `train.sh` and `serve.sh` call inside tmux. In `train` mode it runs `sentinel.train`, logs the output and prints the exit code. In `serve` mode it keeps the scoring server running and restarts it after 5 seconds if it crashes | never run by hand | Internal |
| `serve.sh` | the VM | Starts the scoring API on port 8000 in a tmux session called `serve`, using the newest finished run. Creates a `SENTINEL_API_KEY` in `.env` if there is none, waits until `/health` answers, then prints the test-page address and the key | `bash hyperstack/serve.sh` | **Not used now.** It opens port 8000 and writes a `.env` |
| `remote.sh` | **your computer** | Drives the VM over SSH. Commands: `push`, `setup`, `smoke`, `train`, `logs`, `status`, `pull`, `test`, `ssh`, `all`. Needs `HS_HOST`, `HS_USER` and `HS_KEY`. `push` copies the code but never `.env`, keys or data (unless you set `PUSH_ENV=1`) | `bash hyperstack/remote.sh status` | Optional. Not needed with the Git-clone workflow. Do not use `PUSH_ENV=1` |

### ui/ (benchmark dashboard)
| Script | Runs on | What it does | Command | Status now |
|---|---|---|---|---|
| `run_service.sh` | your computer, with Docker | Builds and starts the Streamlit dashboard in a Docker container called `sentinel-ui` on port 8501, restarting it automatically. Saves the addresses and keys of the two scoring services in `ui/.env` (kept out of Git). `--rebuild` rebuilds the image, `--stop` stops it | `bash ui/run_service.sh` | Later, for the benchmark step. Not needed for training |

### xgboost_benchmark/ (the baseline)
| Script | Runs on | What it does | Command | Status now |
|---|---|---|---|---|
| `run_service.sh` | your computer, with Docker | Builds and starts the XGBoost API in a Docker container called `sentinel-xgb` on port 8001, restarting it automatically. Creates a random `XGB_API_KEY` in `xgboost_benchmark/.env` if there is none, and mounts the local `data/sft` folder. `--rebuild` rebuilds the image, `--stop` stops it | `bash xgboost_benchmark/run_service.sh` | Later, for the benchmark step. Needs the dataset folder for scoring |

[Back to top](#top)

## 14. Where we are now
```mermaid
flowchart LR
    A["Holdout protection"]:::done --> B["Training consistency fixes"]:::done --> C["GPU scripts and tests"]:::done --> D["Repository on GitHub"]:::done --> E["GPU check and QLoRA run"]:::todo --> F["Benchmark against XGBoost"]:::todo --> G["Deploy"]:::todo
    classDef done fill:#d4edda,stroke:#2e7d32,color:#000
    classDef todo fill:#fff3cd,stroke:#b58900,color:#000
```
- **Checked on a normal computer (no GPU), offline:** the identity check, label cutoff, 20:1 sampling and weights, the loss, the length limit, early stopping and best-weight restore, calibration and thresholds, the scoring responses, and holdout protection.
- **Not checked yet (needs a GPU):** 4-bit loading, QLoRA training, memory use at batch 16, speed, and saving and reloading the adapter. **No GPU run has happened and the model's quality has not been measured.**
- **Not being run:** the synthetic smoke test (`hyperstack/smoke_qlora.sh`) is prepared but the owner decided to skip it.
- **Waiting for decisions:** which exact Qwen version to use and the dependency versions to pin; how often to validate (about nine full passes over 14,061 rows); and the adapter to the client's nine-field format.
- **Why training on the 100K dataset is not approved yet.** The data is synthetic and holds no client information, so confidentiality is not the reason. The outstanding approvals are about **hosting and governance**: the architecture documents say data and compute stay in AWS Mumbai, and nobody has yet approved copying the dataset to a Hyperstack GPU host outside that plan. Until that is decided, only the steps that need no dataset (setup and checks with `SKIP_DATA=1`) are in scope.

[Back to top](#top)

## 15. Rules for this repository
- **Never commit** passwords or keys (`.env`, `.ppk`, `.pem`), any real client or customer data (the demo data is synthetic, and real client data must never be added), dataset manifests, holdout files or reports, training outputs, checkpoints or model weights.
- **This repository is public on GitHub.** Commit only what you would be happy to publish. Run `python check_repo_safety.py` before every commit.
- **Training on the 100K dataset is not approved yet.** The reason is the hosting decision (section 14), not secrecy: the data is synthetic. On a GPU VM, use `SKIP_DATA=1` for setup and checks; it skips the dataset download and needs no `.env`.
- **Do not change** the baseline XGBoost files, and never tune settings on holdout numbers.

[Back to top](#top)

## 16. Getting started
The commands are written here in order, so you can follow them from this file alone (the same way the course runs the repository). The first column says where to run each step. Every command below exists in this repository's scripts or command-line options.

```mermaid
flowchart LR
    A["1. Clone"] --> B["2. Create .env<br/>only with the dataset"] --> C["3. setup_vm.sh"] --> D["4. Dry run<br/>check.sh --full"] --> E["5. CPU mini-run<br/>30 steps"] --> F["6. Full LoRA"] --> G["7. Full QLoRA"] --> H["8. Evaluate<br/>validation"] --> I["9. Inference<br/>validation sample"] --> J["10. Serve"] --> K["11. Benchmark<br/>existing XGBoost"] --> L["12. Delete the VM"]
    classDef stop fill:#fff3cd,stroke:#b58900,color:#000
    class E,F,G,H,I,J,K stop
```

Yellow steps (5 to 11) need approval first, because they use the 100K dataset (hosting and governance decision, section 14). Steps 1, 3, 4 and 12 need no dataset.

**What the instructor's recording shows, and what we added.** The recorded class ran: clone, `.env`, setup, check, LoRA, QLoRA, inference, serve, then said the benchmark against the client's XGBoost comes next, then delete the VM. It did not include a dry run or a CPU mini-run. Steps 4 and 5 are **our additions** and use commands that already exist. The recording also ran inference on the holdout. We do not: see the rules below the table.

| # | Where | Step | Command |
|---|---|---|---|
| 1 | VM | Copy the repository | `git clone https://github.com/emkays-codelabs/sentrix-llm-finetuning.git && cd sentrix-llm-finetuning` |
| 2 | VM | **Only when the dataset is approved.** Create the environment file from the template and fill in your own Supabase values (never commit it). With `SKIP_DATA=1` (steps 3 and 4) no `.env` is needed, so skip this step | `cp .env.example .env` |
| 3 | VM | Build the Python environment and cache the weights | `SKIP_DATA=1 bash hyperstack/setup_vm.sh` |
| 4 | VM | **Dry run:** check the GPU, libraries, 4-bit loading and the test suite. Nothing is trained | `SKIP_DATA=1 bash hyperstack/check.sh --full` |
| 5 | your computer (CPU) | **Mini-run:** a tiny LoRA run to confirm that the loss goes down and a run folder is written. It reads `data/sft`, so it needs the dataset. QLoRA cannot run on a CPU. On the GPU VM the same limits work as `bash hyperstack/train.sh --max-steps 30 --max-eval-rows 2000` | `python -m sentinel.train --max-steps 30 --max-eval-rows 2000` |
| 6 | VM | **Full LoRA.** `train.sh` uses **LoRA by default**, so no method flag is needed. This is the preliminary experiment | `bash hyperstack/train.sh` |
| 7 | VM | **Full QLoRA** is a **separate** experiment, and QLoRA is used **only when you add `--method qlora`**. It is the intended GPU experiment (section 8). Start it only after step 6 was checked in steps 8 and 9 | `bash hyperstack/train.sh --method qlora` |
| 8 | VM | **Validation:** score the validation split and check the numbers. Use a run folder name from `output/`. This is the only evaluation split for routine work | `python -m sentinel.evaluate --run output/<run> --split validation` |
| 9 | VM | **Inference:** score a few validation transactions | `python -m sentinel.infer --run output/<run> sample --split validation --n 5 --fraud-only` |
| 10 | VM | **Serving:** start the scoring API (needs the `X-API-Key` header). Later | `bash hyperstack/serve.sh` |
| 11 | VM or your computer | **Benchmark:** send the same requests to SENTRIX-LM and to the **existing** XGBoost baseline and compare PR-AUC and ROC-AUC. The stored XGBoost model is kept as the historical baseline (older protocol) and is **not retrained** for this step. Its numbers are not a fair match for SENTRIX-LM until a matched-protocol XGBoost is trained, which is a separate decision (issue #19). Deploy only if SENTRIX-LM beats XGBoost by 0.03 PR-AUC on that matched comparison | start the baseline service with `bash xgboost_benchmark/run_service.sh`, then see [section 10](#10-comparing-with-xgboost) |
| 12 | Hyperstack console | **Delete** the VM (or hibernate it). It is billed while it exists | |

**Rules for evaluation and inference**
- **Routine work uses `validation`, never `holdout`.** `evaluate` and `infer sample` accept only `train` or `validation`, so a `--split holdout` command is refused. Calibration and the REVIEW and BLOCK thresholds also come from validation only.
- **The final holdout evaluation is a one-time operation that needs explicit approval.** It is run once per run folder, only after the validation steps are finished and the thresholds are frozen, with exactly this command, which is never part of routine work: `python -m sentinel.evaluate --run output/<run> --final --confirm-final-holdout`. It refuses to run without the confirmation flag, without `calibration.json` and `metrics_validation.json` in the run folder, or if `holdout_lock.json` already exists. The holdout is never used to tune anything.

**What a fresh clone does not contain.** The repository is public, so these are kept out of Git on purpose. Steps 3 and 4 need none of them. The full-data steps (5 to 9) need all of the first three, supplied on the VM only after approval:

| Needed for the full-data steps | Why it is not in Git | Where it must be on the VM |
|---|---|---|
| `.env` with `SUPABASE_URL`, `SUPABASE_KEY`, `SUPABASE_BUCKET` | secrets | `.env` in the repository root (step 2) |
| the approved dataset manifest | sizes, fingerprints and row counts of the dataset; the identity check stops the run without it | `supabase_db_kit/data/manifest.json` (`check.sh` and `sentinel.train` look for exactly this path) |
| the dataset itself (train and validation) | data is never committed; the holdout is never downloaded | `data/sft/`, filled by `setup_vm.sh` when `SKIP_DATA` is not 1 |
| the exact Qwen revision | not decided yet: `BASE_REVISION` in `sentinel/protocol.py` is empty, so the latest public weights are used until it is pinned | pinned in `sentinel/protocol.py` before the real run |

The GPU memory need at batch 16 and 1,024 tokens has not been measured, so the first real run is also the first test of it.

On your own computer, before any commit:
```bash
python -m pytest tests -q        # offline tests (install requirements.txt first)
python check_repo_safety.py      # must pass before each commit
```


- GPU VM steps (clone, PuTTY, setup, checks, results, deleting the VM): [docs/deployment/UPLOAD_AND_RUN.md](docs/deployment/UPLOAD_AND_RUN.md)
- Runbook, readiness checklist and troubleshooting: [docs/deployment/HYPERSTACK.md](docs/deployment/HYPERSTACK.md)
- All documents: [docs/README.md](docs/README.md). The running record of decisions is [docs/PROCESS_LOG.md](docs/PROCESS_LOG.md).

The VM costs money while it exists: stop or delete it when a stage ends, and before debugging a failure offline.

[Back to top](#top)

## 17. Glossary
| Term | Plain meaning |
|---|---|
| **ALLOW / REVIEW / BLOCK** | the three decisions: let it through, send to a person, stop it |
| **Absolute change** | adding a fixed amount (0.280 plus 0.03 is 0.310), as opposed to a relative change, which is a percentage of the old number |
| **Accuracy** | the share of all decisions that are right; misleading when fraud is rare, because saying "genuine" every time scores about 99 percent |
| **Adapter** | the small set of trained add-on weights saved after fine-tuning |
| **Alpha and r (LoRA)** | `r` is the size of the add-on weights and `alpha` scales how strongly they act |
| **API key** | a secret password a program sends with each request to prove it may use the service |
| **AUC** | area under the curve: one number summarising a curve; PR-AUC and ROC-AUC are two of them |
| **Base rate** | how common the thing is overall; here fraud is about 0.6 percent of transactions |
| **Baseline** | the existing model we compare against (XGBoost) |
| **Batch size** | how many transactions are used in one training step |
| **Benchmark** | a fair side-by-side test of two models on the same data |
| **bitsandbytes** | the software library that does the 4-bit compression of the model |
| **Calibration (Platt)** | a correction so a score of 0.30 means roughly 30 percent real fraud |
| **Classification head** | the small output layer on top of the language model that produces the scores |
| **Client (Nexora)** | Nexora Payments Technologies Pvt. Ltd., the payments company the project is built for |
| **Commit, push, clone (Git)** | save a snapshot of the files, send saved snapshots to GitHub, copy a repository to another computer |
| **Confidence** | how sure the service says it is; one of the six fields in its answer |
| **Cosine schedule and warm-up** | the learning rate starts small (warm-up) and then shrinks smoothly (cosine) over the run |
| **Cross-entropy / log loss** | a penalty that grows when the model is confidently wrong; training tries to make it small |
| **CUDA** | NVIDIA's software layer that lets PyTorch use the GPU |
| **Dashboard (Streamlit)** | a web page that shows the benchmark; Streamlit is the Python tool that builds it |
| **Deploy** | put the model into real use for the client |
| **Docker** | a tool that packs a program and everything it needs into a container so it runs the same anywhere |
| **ECE** | expected calibration error: the average gap between the probability a model states and how often it is right; smaller is better |
| **Epoch** | one full pass over the training rows |
| **Early stopping** | ending training when validation stops improving |
| **False negative** | a missed fraud: the model let a fraudulent transaction through |
| **False positive** | a false alarm: a genuine transaction was flagged |
| **False-positive rate** | of all genuine transactions, the share that are wrongly flagged |
| **Feature** | one input fact the model uses, such as the amount or the hour |
| **Feature importance** | how much each feature contributed to the model's decisions |
| **fmt-v1** | the fixed text format of a transaction prompt |
| **Fine-tuning** | teaching an existing model a new job with extra training |
| **Fraud / genuine** | a transaction that was fraud, or one that was legitimate |
| **GPU / VRAM** | the graphics card used for training, and its memory |
| **Go / no-go** | the rule that SENTRIX-LM is used only if it beats XGBoost by +0.03 PR-AUC |
| **Gradient boosting** | building a strong model from many small decision trees, each one fixing the mistakes of the ones before. XGBoost is a fast, popular version of it |
| **Hash (SHA-256)** | a fixed scrambling of text into a code, used here so the "random" choice of rows is repeatable |
| **Health check** | a quick request (`/health`) that tells you whether a service is up |
| **Holdout** | the locked final test data (Jan to Feb 2026), opened once at the very end |
| **Hyperstack** | the cloud provider that rents the GPU virtual machine (VM) |
| **Identity check** | the test that the data files are exactly the approved dataset before training starts |
| **Inverse weighting** | giving sampled-down genuine rows a larger weight so the real mix is kept |
| **JSON** | a plain-text format for structured data; the API answers in it, and each data file holds one JSON record per line |
| **Label maturity** | a fraud label is trusted only after enough time has passed for it to be known |
| **Learning rate** | how big each learning step is |
| **LLM** | large language model: a program trained on text; SENTRIX-LM is a small one |
| **Logit** | the raw score before it becomes a probability |
| **LoRA** | training small add-on weights instead of the whole model |
| **Loss** | the number the model tries to make smaller while learning |
| **Manifest** | the approved list of dataset files with their sizes, fingerprints and row counts |
| **Mermaid** | a text format that GitHub draws as a diagram |
| **NF4 / 4-bit / quantization** | storing the big model in a compressed 4-bit form to save memory |
| **ngrok** | a tool that gives a service on your computer a temporary public web address |
| **Offline test** | a test that needs no internet and no GPU |
| **Parameters** | the numbers inside a model that training adjusts; Qwen2.5-0.5B has about 0.5 billion |
| **PR-AUC** | one number from 0 to 1: the area under the precision-recall curve. It shows how well a model ranks fraud above genuine when fraud is rare; higher is better. See [the key numbers](#3-the-key-numbers-in-plain-words) |
| **Precision** | of the transactions we flag, how many are really fraud (76 of 349 flagged is 21.8 percent) |
| **Precision-recall curve** | the line you get by plotting precision against recall for every possible threshold; PR-AUC is the area under it |
| **pytest** | the Python tool that runs the tests |
| **Qwen** | a family of open language models (made by Alibaba Cloud); we use the 0.5-billion-parameter size |
| **Recall** | of all the fraud, how much we catch (76 of 89 is 85.4 percent) |
| **Prompt / token** | the text sent to the model, and the small pieces it is cut into |
| **QLoRA** | LoRA on a 4-bit compressed model |
| **Reason codes (R01-R08)** | short codes for why a transaction looks risky; not trained yet |
| **Residency** | the country or cloud region where data is allowed to be stored |
| **ROC-AUC** | another ranking score, less useful when fraud is very rare |
| **Sampling** | choosing a subset of the rows |
| **Seed** | a starting number that makes a "random" step repeatable |
| **sentinel** | the name of the code folder and some settings (such as `SENTINEL_API_KEY`); an older working name of the project |
| **SENTRIX AI / SENTRIX-LM** | the project, and the model inside it |
| **Shell script (.sh)** | a text file of commands that Bash runs, so a long job is one command |
| **Smoke test** | a short trial run to check the machinery works, not the quality |
| **Source of truth** | the one place whose content wins when copies disagree |
| **SHA / pin** | a fixed model version, and fixing a software version so results can be repeated |
| **Split** | dividing the dataset by time into train, validation and holdout |
| **SSH** | a secure way to log in to and run commands on another computer, such as the GPU VM |
| **Synthetic data** | made-up data generated by a program for the demo, so no confidential client information is used. It behaves like transactions but describes no real customer |
| **Threshold** | the cut-off score that decides ALLOW, REVIEW or BLOCK |
| **tmux** | a tool that keeps a job running on the VM after you disconnect |
| **Validation** | data used during training to check progress and set thresholds |
| **venv (.venv)** | a private folder holding one project's Python packages so they do not clash with others |
| **XGBoost** | short for eXtreme Gradient Boosting: the client's existing fraud model, built from many small decision trees added one after another, each fixing the earlier trees' mistakes |

[Back to top](#top)
