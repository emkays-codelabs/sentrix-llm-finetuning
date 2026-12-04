<a id="top"></a>

# Reason codes (R01–R08)

Source of truth: **CRD section 9.3** ("Reason codes"). The CRD says the API must translate model drivers into codes that support staff can read,
that this is the *initial* list, and that the team may propose additions. This page restates the CRD list and records how the code uses it.

## Contents

1. [The codes](#the-codes)
2. [Where they appear in the code](#where-they-appear-in-the-code)
3. [What the labels are and are not](#what-the-labels-are-and-are-not)
4. [Rules for explanations](#rules-for-explanations)
5. [Adding or changing a code](#adding-or-changing-a-code)

---

## The codes

| Index | Code | Meaning (CRD section 9.3) | Short text used in explanations |
|---|---|---|---|
| 1 | `R01_NEW_DEVICE` | Transaction from a device not previously used by the customer | new device |
| 2 | `R02_GEO_MISMATCH` | Customer far from merchant or in an unusual city | location differs from merchant/home city |
| 3 | `R03_ODD_HOUR` | Transaction at an unusual time of day | unusual hour |
| 4 | `R04_FAILED_ATTEMPTS` | Multiple failed attempts before this transaction | recent failed attempts |
| 5 | `R05_AMOUNT_SPIKE` | Amount much higher than the customer's usual spend | amount far above the customer's average |
| 6 | `R06_NEW_ACCOUNT` | Account created very recently | new account |
| 7 | `R07_VELOCITY` | Unusually many transactions in a short period | high transaction velocity |
| 8 | `R08_HIGH_RISK_MCC` | Merchant category with elevated fraud history | high-risk merchant category |

The "Index" is the position of the code in the model's output: output 0 is the fraud logit, outputs 1–8 are `R01`–`R08`.

[↑ Back to top](#top)

---

## Where they appear in the code

| Place | What it does |
|---|---|
| `sentinel/__init__.py` (`REASON_CODES`) | The ordered list; `NUM_LABELS = 1 + 8 = 9` model outputs |
| `sentinel/infer.py` (`REASON_TEXT`) | Maps each code to the short text above, used by the template explanation |
| `sentinel/data.py` (`reason_vector`) | Turns a row's reason targets into an 8-value 0/1 vector for training |
| `sentinel/train.py` (`SentinelTrainer.compute_loss`) | Adds the reason loss weighted by `--reason-weight` (default 0.5; `0.0` trains the fraud output only) |
| API response | `reason_codes` lists the codes returned with a decision (CRD section 10.3 sample response) |

When the reason head is not trained (`reason_head_trained: false` in the run's `sentinel_config.json`), inference returns **no reason codes** instead of untrained output.

[↑ Back to top](#top)

---

## What the labels are and are not

- The reason targets in the SFT data are **weak labels derived from feature rules** (`synthetic_feature_rules_weak_labels`), not human judgements.
- They can be non-empty on genuine transactions (in the gold sample, 4,209 of 4,800 genuine rows carry reason codes), so a reason code means "this signal was present", not "this transaction is fraud".
- Reason-code metrics (per-code quality) are only meaningful once the reason head is trained; a planned ablation compares `reason_weight` 0.0 against 0.5.

[↑ Back to top](#top)

---

## Rules for explanations

From the CRD:
- Explanations must cite **only facts present in the input**, and generation must be constrained to the JSON schema.
- Reviewers rate explanation correctness on a blind sample of 500 cases (a trustworthiness target).
- If the model output fails JSON validation, the service returns the probability and decision **with reason codes only** and logs the failure (FR-API-06).

Today the explanation is a fixed **template** built from the codes above; it is not a trained generative model.

[↑ Back to top](#top)

---

## Adding or changing a code

The CRD allows the team to propose additions. A change touches several places, so do it in one change set:
1. Agree the new code and meaning with the product owner (the response contract is fixed without approval, CRD section 10).
2. Add it to `REASON_CODES` and `REASON_TEXT`; `NUM_LABELS` follows automatically.
3. Add or update the rule that derives its training label, and regenerate or re-validate the data.
4. Retrain: the head size changes, so existing adapters are not reusable.
5. Update this page, the tests and the CRD reference.

[↑ Back to top](#top)
