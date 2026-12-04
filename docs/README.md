<a id="top"></a>

# SENTRIX AI documentation

Everything written about **SENTRIX AI** (Intelligent Fraud & Risk Intelligence Platform, by Saffronyx AI) lives here. The client is **Nexora Payments Technologies Pvt. Ltd.**, and the code folder is called `sentinel/` (an older working name of the project). The project overview, diagrams and a glossary are in the [root README](../README.md). All data is synthetic, generated for demonstration so that no confidential client information is used. In these documents "real data" means the approved 100K demo dataset, as opposed to the tiny generated data of the smoke test; it never means client data.

## Contents

1. [Start here (reading order)](#start-here-reading-order)
2. [Folder map](#folder-map)
3. [Document index](#document-index)
4. [Known documentation gaps](#known-documentation-gaps)
5. [Keeping docs consistent](#keeping-docs-consistent)

---

## Start here (reading order)

1. [Root README](../README.md): the project in plain language, with diagrams, the data and training rules, current status and a glossary.
2. [Client Requirement Document](requirements/Project_SENTINEL_Client_Requirement_Document.docx): the CRD. Requirement IDs such as `FR-ML-03` and `OBJ-04` come from here.
3. [Requirements summary](requirements/PROJECT_REQUIREMENTS.md): the working summary of targets and the go/no-go rule.
4. [Architecture](architecture/Project_SENTINEL_Architecture_Document.docx), then the [HLD](architecture/Project_SENTINEL_High-Level_Design_HLD_.docx), [LLD](architecture/Project_SENTINEL_Low-Level_Design_LLD_.docx) and [Capacity Plan](architecture/Project_SENTINEL_Capacity_Planning_Document.docx).
5. [Reason codes](data_governance/reason_codes.md): the eight codes (R01-R08).
6. [Hyperstack runbook](deployment/HYPERSTACK.md): prepare, check, train and serve on the GPU VM.
7. [Decision record](decisions/CANONICAL_CONSOLIDATION.md): why the code was shaped the way it was (history).

[↑ Back to top](#top)

---

## Folder map

```mermaid
flowchart LR
    D["docs/"] --> R["requirements/<br/>the CRD and summary"]
    D --> A["architecture/<br/>Architecture, HLD, LLD, Capacity Plan"]
    D --> G["data_governance/<br/>reason codes"]
    D --> X["decisions/<br/>decision records"]
    D --> P["deployment/<br/>GPU VM runbook"]
    D --> C["components/<br/>ui, XGBoost, Supabase kit"]
```

| Folder | Purpose | Kind |
|---|---|---|
| `requirements/` | The client's requirements and acceptance targets | Source of truth (`.docx`) plus a summary |
| `architecture/` | Overall design, high-level and low-level design, capacity sizing | Source of truth (`.docx`) |
| `data_governance/` | Reason-code definitions and rules for explanations | Reference (from the CRD) |
| `decisions/` | Why the code is shaped this way | Decision records (history) |
| `deployment/` | Runbook for the Hyperstack GPU VM | Living runbook |
| `components/` | One short note per sub-project that has its own commands | Living notes |

[↑ Back to top](#top)

---

## Document index

| Document | What it covers | Audience |
|---|---|---|
| [requirements/PROJECT_REQUIREMENTS.md](requirements/PROJECT_REQUIREMENTS.md) | Targets, dataset, model settings, evaluation metrics and the go/no-go rule | Everyone |
| [model_training/FINE_TUNING_PROCESS.md](model_training/FINE_TUNING_PROCESS.md) | The fine-tuning process as it is now: data checks, sampling, QLoRA settings, validation, outputs, verified vs not | Everyone |
| [data_governance/reason_codes.md](data_governance/reason_codes.md) | R01-R08 meanings, code locations, label caveats, explanation rules | Everyone |
| [decisions/CANONICAL_CONSOLIDATION.md](decisions/CANONICAL_CONSOLIDATION.md) | Earlier approved decisions. **Historical:** it describes the removed `sentinel_ft` layout | Maintainers (history) |
| [deployment/HYPERSTACK.md](deployment/HYPERSTACK.md) | VM setup, checks, training, serving, troubleshooting | Whoever runs the GPU VM |
| [components/ui.md](components/ui.md) | Streamlit dashboard tabs and running it | Dashboard users |
| [components/xgboost_benchmark.md](components/xgboost_benchmark.md) | The baseline model, its protocol and API | Anyone comparing models |
| [components/supabase_db_kit.md](components/supabase_db_kit.md) | Loading the synthetic data into Supabase | Data owners |
| [deployment/UPLOAD_AND_RUN.md](deployment/UPLOAD_AND_RUN.md) | Clone on the GPU VM, PuTTY, setup, checks, results, VM deletion | Whoever runs the GPU VM |

[↑ Back to top](#top)

---

## Known documentation gaps

| Gap | Why it matters |
|---|---|
| `CANONICAL_CONSOLIDATION.md` describes the removed `sentinel_ft` layout (banner added) | Historical only; use `PROCESS_LOG.md` and `data_governance/` for current decisions |
| Benchmark results and deployment/infrastructure notes | These are the next steps in the course flow (XGBoost comparison, then infrastructure, security and scaling); add pages when they exist |
| Operations and monitoring runbooks | Planned only. Add an `operations/` folder when they exist |
| Region fairness | No approved city-to-region mapping, so it cannot be computed |

[↑ Back to top](#top)

---

## Keeping docs consistent

- Commands in docs must match the real CLIs: `python -m sentinel.<module> --help`.
- When structure or commands change, update the [root README](../README.md) and this index together.
- Mark anything not yet run on real data or a GPU as unverified. Do not describe planned work as done.
- Personal material (resume and interview notes) does not belong in this repository.

[↑ Back to top](#top)
