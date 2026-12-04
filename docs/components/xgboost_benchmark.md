<a id="top"></a>

# XGBoost benchmark (runs on your machine)

The gradient-boosting baseline the LLM must beat (CRD OBJ-04: PR-AUC uplift ≥ +0.03).
It uses the **same splits, the same fmt-v1 prompts, and the same protocol** as the LLM: every feature is
parsed from the prompt text (`features.py`), early-stopping + Platt calibration + thresholds come from
validation (REVIEW: recall ≥ 0.85, BLOCK: precision ≥ 0.70), and metrics are frozen-threshold on validation. `train.py` never reads the holdout (only `--final --confirm-final-holdout`, once per folder) and refuses to write into a folder that already holds a model. It follows the shared protocol in `sentinel/protocol.py` (identity check, maturity cutoff 2025-11-01, 20:1 hash sampling with inverse weights, `scale_pos_weight` 1.0); that path has not been run on real data.
The committed `artifacts/` were trained earlier under a different protocol (all rows, sqrt `scale_pos_weight`, no cutoff). They are preserved as the historical benchmark, so a comparison with SENTRIX-LM has that limitation; a matched retrain into a new folder is a possible later experiment.

```
features.py   prompt -> 25 numeric + 3 categorical features; build_prompt() mirrors the LLM's
train.py      trains, calibrates, writes artifacts/ (model.json, meta.json, metrics_validation.json)
server.py     FastAPI: /health /stats /score /samples /scenarios (same /score contract as the LLM)
              /stats returns validation metrics only; /samples?split=train|validation (default validation; holdout returns 403)
              returns labelled rows for live benchmarking.
scenarios.json  curated test transactions served to the dashboard
```

## Contents

1. [Run (Python)](#run-python)
2. [Always-on service (recommended)](#always-on-service-recommended)
3. [Run (Docker, manual)](#run-docker-manual)
4. [Expose with ngrok](#expose-with-ngrok)

Unfamiliar word? See the [glossary](../../README.md#16-glossary).

## Run (Python)
```bash
cd xgboost_benchmark
pip install -r requirements.txt
python train.py --data-dir ../supabase_db_kit/data/training/sft --out artifacts_new   # --device cuda on a GPU; --out keeps the committed artifacts/
python -m pytest -q tests           # parser, training, every endpoint
export XGB_API_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(24))")   # PowerShell: $env:XGB_API_KEY="..."
uvicorn server:app --host 0.0.0.0 --port 8001
```
Data: `--data-dir` points at the SFT folder (`train/`, `validation/` of `*.jsonl.gz`; the holdout is not needed). The 100K dataset is in `supabase_db_kit/data/training/sft`. Class imbalance is handled by the inverse sampling weights; `--scale-pos-weight` must stay 1.0. There is no Supabase download in this folder.

[Back to top](#top)

## Always-on service (recommended)
The trained model (`artifacts/`) is committed, so the service is ready without retraining.
This starts it as a Docker container with `--restart unless-stopped`, so it comes back by itself
after a reboot or Docker Desktop restart:
```powershell
powershell -ExecutionPolicy Bypass -File xgboost_benchmark\run_service.ps1            # Windows
bash xgboost_benchmark/run_service.sh                                                  # Linux/macOS/Git Bash
```
It prints the URL and the API key (kept in `xgboost_benchmark/.env`, git-ignored). After retraining
(`python train.py`), run it again with `-Rebuild` / `--rebuild`. Stop it with `-Stop` / `--stop`.
For Docker Desktop to come back after a reboot, enable *Settings → General → Start Docker Desktop when you sign in*.

[Back to top](#top)

## Run (Docker, manual)
```bash
docker build -t sentinel-xgb xgboost_benchmark
docker run --rm -p 8001:8001 -e XGB_API_KEY=$XGB_API_KEY -v "$PWD/supabase_db_kit/data/training/sft:/data/sft:ro" sentinel-xgb
```

[Back to top](#top)

## Expose with ngrok
```bash
ngrok http 8001          # copy the https://….ngrok-free.app URL into the dashboard (XGBoost URL)
```
Always set `XGB_API_KEY` before exposing the API; anyone who has the ngrok URL can reach it.

[Back to top](#top)
