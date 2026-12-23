# 🌱 Crop Health Monitoring & Advisory System

**Enter soil and weather readings for a field. The app finds which ones put the crop under stress, explains why, and returns advice taken from agronomy guidelines, with the source cited. Runs fully offline.**

![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E)
![Tests](https://img.shields.io/badge/tests-64%20passing-brightgreen)
![Docker](https://img.shields.io/badge/docker-ready-2496ED)

![Field health check](docs/screenshots/01_field_health_check.png)

This project began as our team's (Tech Titans) entry to the *Agentic AI Hackathon with IBM Granite and LangFlow*.
The first version was a Streamlit chat box that sent questions to a hosted Langflow flow, which used IBM Granite and an Astra DB vector store. That version needed four cloud accounts to run and had no way to measure its quality.
This version runs the same agent design (*data analysis → risk detection → knowledge retrieval → advisory*) as plain, tested Python.
It runs without any API key. An LLM is an optional extra on top. The original Langflow scripts are kept in [`legacy/`](legacy/).

| More screenshots | |
|---|---|
| ![Ask](docs/screenshots/02_ask_the_agronomist.png) | ![Metrics](docs/screenshots/03_model_metrics.png) |
| *Ask the agronomist: retrieved, cited answers* | *Model card with measured metrics* |

## Features

- **Stress detection that explains itself.** Each of the 7 readings (N, P, K, temperature, humidity, pH, rainfall) is compared with that crop's healthy range, which is learned from data. Each out-of-range reading becomes a flag with a condition (for example *Nitrogen deficiency*), a severity and a stress type (nutrient, water, temperature or soil).
- **Health score (0 to 100) and a status** (Healthy, At risk or Stressed), worked out from a small penalty table you can read.
- **Crop suitability model.** It predicts which of 22 crops suit the conditions (**99.55 % test accuracy**, macro-F1 0.995). Four models were compared with 5-fold cross-validation.
- **Advice grounded in documents (RAG).** A local BM25 search runs over 14 agronomy guideline documents (36 sections). Every recommended action links to the section it came from.
- **Pluggable answer generator.** `template` (offline and deterministic, the default), `openai` (any OpenAI-compatible API, including Ollama), or `langflow` (the original flow). If a provider fails, the app falls back to the offline answer automatically.
- **REST API** (FastAPI) with input validation, a `/health` endpoint, request timing headers and OpenAPI docs.
- **Streamlit dashboard** with sample fields, a chat tab and a model card.
- **Reproducible pipeline.** Fixed seeds, `make train` and `make eval` write the metric JSON files in `reports/`, and the Docker build trains the model inside the image.

## Tech stack

| Layer | Tools |
|---|---|
| ML | scikit-learn (Gaussian Naive Bayes, Random Forest, Logistic Regression, kNN), pandas, NumPy |
| Retrieval | Okapi BM25 (written by hand) and TF-IDF (scikit-learn), plus query expansion with agronomy synonyms |
| Generation | Extractive templates; optional OpenAI-compatible or Langflow (IBM Granite) |
| Serving | FastAPI, Uvicorn, Pydantic v2 |
| UI | Streamlit |
| Tooling | uv (lockfile), pytest, ruff, Docker (multi-stage), docker compose, GitHub Actions |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        UI[Streamlit dashboard]
        CLI[curl / other apps]
    end
    subgraph Service["crop_advisor (Python package)"]
        API[FastAPI api.py]
        ADV[Advisor orchestrator<br/>advisor.py]
        STR[Data analysis +<br/>risk detection<br/>stress.py]
        MOD[Crop suitability model<br/>model.py]
        RET[BM25 retriever<br/>retriever.py]
        GEN[Answer generator<br/>llm.py]
    end
    KB[(Agronomy guidelines<br/>14 Markdown docs)]
    ART[(artifacts/crop_model.joblib<br/>model + crop profiles)]
    DATA[(data/crop_recommendation.csv)]
    LLM{{Optional LLM:<br/>OpenAI-compatible / Langflow}}

    UI --> ADV
    CLI --> API --> ADV
    ADV --> STR & MOD & RET & GEN
    STR --> ART
    MOD --> ART
    RET --> KB
    GEN -. if configured .-> LLM
    DATA -- scripts/train.py --> ART
```

### Data flow: `POST /analyze`

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant S as Stress analyser
    participant M as Suitability model
    participant R as Retriever
    C->>A: {crop: "maize", readings: {N, P, K, temperature, humidity, ph, rainfall}}
    A->>A: Pydantic validation (ranges, unknown crop → 422)
    A->>S: compare each reading with maize's 5th–95th percentile band
    S-->>A: flags (condition, severity, stress type) + health score
    A->>M: predict_proba(readings)
    M-->>A: P(maize), top-3 suitable crops
    loop for the 4 most severe flags
        A->>R: search(condition query, restricted to that condition's guideline doc)
        R-->>A: best section → 2 most relevant sentences
    end
    A-->>C: summary, score, flags, actions[+source], suitability, sources, disclaimer
```

### Data flow: `POST /ask`

```mermaid
flowchart LR
    Q[Question] --> T[Tokenise + drop stop words] --> E[Expand synonyms<br/>burnt→scorch, flooded→waterlogging]
    E --> B[BM25 over 36 sections] --> K[Top-k sections]
    K --> P{LLM_PROVIDER}
    P -- template --> X[Pick the best-matching sentences, cite as 1, 2, 3]
    P -- openai / langflow --> L[Prompt with numbered context] -- error --> X
    L --> O[Answer + sources]
    X --> O
```

## How it works (plain explanation)

**1. Learning what "healthy" looks like.** The dataset has 2,200 field records: 100 for each of 22 crops, each with 7 measurements. For every crop and measurement we take the 5th and 95th percentiles of the training rows. That range is the crop's *healthy band*. For example, rice in this data has nitrogen between 60 and 98 kg/ha. There is no black box here: the band is just what typical successful fields look like in the data.

**2. Spotting stress (the "Data Analysis" and "Risk Detection" agents).** A reading outside the band becomes a flag. How far outside it is gets measured in units of the crop's natural spread: the larger of the inter-quartile range and a quarter of the 5–95 band. That makes 10 kg/ha mean "a lot" for a tightly controlled nutrient and "very little" for one that varies widely. A distance under 0.5 is *mild*, under 1.5 is *moderate*, and anything more is *severe*. Each (measurement, direction) pair maps to a named condition. For example, low rainfall means *water deficit*, and high pH means *soil alkalinity*. The health score starts at 100 and loses 8, 18 or 30 points per mild, moderate or severe flag.

**3. Suitability model.** A classifier answers a separate question: *which crops do these conditions suit?* Four models are compared with stratified 5-fold cross-validation on the 80 % training split, and the best by macro-F1 is scored once on the 20 % held-out split. Gaussian Naive Bayes wins narrowly over Random Forest. That makes sense here: each crop's measurements form tight, roughly bell-shaped clusters, which is exactly what Naive Bayes assumes.

**4. Retrieval (the "R" in RAG).** The guideline documents are split into one chunk per `##` section. BM25 scores a section higher when it contains the query's rarer words, with diminishing returns for repeats and a penalty for long sections. Before searching, farmer wording is mapped to agronomy wording ("burnt" → "scorch"). For a detected condition we search only inside that condition's own document, so the advice for a flag is always on topic.

**5. Generation.** By default the answer is *extractive*: it picks the sentences that best match the query from the retrieved sections and cites them. It cannot invent a fertiliser dose that isn't in the documents. If you set `LLM_PROVIDER=openai` or `langflow`, an LLM writes the answer from the same numbered context instead. If that call fails, the app logs the reason and falls back to the extractive answer.

## Measured results

All numbers are reproducible with `make train && make eval` (seed 42). They are written to `reports/metrics.json` and `reports/retrieval_metrics.json`.

**Crop suitability (440 held-out rows, 22 classes)**

| Model | 5-fold CV accuracy | CV macro-F1 |
|---|---|---|
| Logistic regression | 0.968 ± 0.007 | 0.968 |
| kNN (k=5) | 0.965 ± 0.012 | 0.965 |
| Random forest (200 trees) | 0.994 ± 0.005 | 0.994 |
| **Gaussian NB (selected)** | **0.995 ± 0.004** | **0.995** |

Held-out test results: accuracy **0.9955**, macro-F1 **0.9954**. With Gaussian noise of 10 % of each feature's standard deviation added (to imitate cheap sensors), accuracy is 0.9841. The weakest classes are rice (F1 0.947) and jute (0.952), because both grow in hot, wet, high-rainfall conditions. Prediction takes under 0.01 ms per row.

**Retrieval (32 hand-labelled questions, document-level)**

| Ranker | hit@1 | hit@3 | MRR |
|---|---|---|---|
| TF-IDF | 0.781 | 0.938 | 0.870 |
| BM25 | 0.781 | 0.938 | 0.870 |
| TF-IDF + synonym expansion | 0.875 | 1.000 | 0.938 |
| **BM25 + synonym expansion (used)** | **0.875** | **1.000** | **0.938** |

> ⚠️ Read these honestly. The crop dataset is very clean, probably partly synthetic, so 99 % accuracy here will not carry over to real farms. The retrieval set is small, I wrote it myself, and I added the synonym list *after* looking at the misses on that same set, so the "+ expansion" row is optimistic. A held-out set of real farmer questions would be the right next test.

## Getting started

### Prerequisites
- Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `pip`)
- Docker (optional)

### Local setup

```bash
git clone https://github.com/sg2006-developer/crop_monitoring_and_analysis.git
cd crop_monitoring_and_analysis
make install          # uv sync --extra ui --extra dev  → .venv/
make train            # trains the model, writes artifacts/ and reports/metrics.json (~3 s)
make api              # http://localhost:8000/docs
make ui               # http://localhost:8501   (in a second terminal)
```

Without uv: `python -m venv .venv && . .venv/bin/activate && pip install -e ".[ui,dev]"`.
If you skip `make train`, the model trains itself on first start.

### Environment variables

Copy `.env.example` to `.env`. You don't need any of them for the default offline mode.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `template` | `template` (offline), `openai`, or `langflow` |
| `LLM_TIMEOUT` | `30` | Seconds before an LLM call gives up and falls back |
| `RETRIEVAL_K` | `3` | Sections retrieved for `/ask` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible server, e.g. Ollama `http://localhost:11434/v1` |
| `OPENAI_API_KEY` | – | Key for that server (Ollama doesn't need one) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |
| `LANGFLOW_API_URL` / `LANGFLOW_TOKEN` / `LANGFLOW_ORG_ID` | – | Original hosted Langflow flow |
| `CROP_DATA_PATH`, `CROP_MODEL_PATH`, `CROP_METRICS_PATH`, `KNOWLEDGE_DIR` | repo paths | Override file locations |

### Run with Docker

```bash
docker compose up -d --build     # API on :8000, UI on :8501
curl localhost:8000/health
docker compose down
```

The image is multi-stage. uv installs the locked dependencies, and the model is trained during the build, so containers start ready. The image runs as a non-root user and has a `HEALTHCHECK`.

### Run tests

```bash
make test     # 64 tests: stress rules, model, retriever, LLM providers (mocked), API
make lint     # ruff check + format check
```

### Continuous integration
The workflow lives in [`ci/github-actions-ci.yml`](ci/github-actions-ci.yml). It runs lint, tests, metric reproduction, a Docker build and a smoke test. To turn it on:
```bash
gh auth refresh -s workflow
mkdir -p .github/workflows && git mv ci/github-actions-ci.yml .github/workflows/ci.yml
```

## API reference

Interactive docs are at `http://localhost:8000/docs`.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | – | status, version, model, crop count, LLM provider |
| GET | `/crops` | – | the 22 supported crops |
| GET | `/samples` | – | 4 example fields |
| GET | `/metrics` | – | full model metrics |
| POST | `/analyze` | `{crop, readings}` | health score, status, flags, actions with sources, suitability |
| POST | `/recommend` | `{readings, k}` | top-k suitable crops with probabilities |
| POST | `/ask` | `{question, k}` | answer, provider, fallback reason, sources |

`readings` = `{N, P, K, temperature, humidity, ph, rainfall}`. Each value is range-checked: pH 0–14, humidity 0–100, and so on. Bad input returns 422.

```bash
curl -s -X POST localhost:8000/analyze -H 'content-type: application/json' -d '{
  "crop": "maize",
  "readings": {"N": 35, "P": 48, "K": 20, "temperature": 24, "humidity": 60, "ph": 6.3, "rainfall": 40}
}'
# → "Maize is at risk (score 64/100). Main issues: nitrogen deficiency (moderate),
#    water deficit / drought stress (moderate)."  + actions citing nitrogen#1, water_stress#1
```

## Project structure

```
crop_advisor/            core package
  config.py              env-driven settings
  data.py                dataset loader, feature metadata and bounds
  profiles.py            per-crop percentile bands
  stress.py              data analysis + risk detection agents
  model.py               model comparison, training, evaluation, persistence
  retriever.py           section chunking, BM25, TF-IDF, synonym expansion
  llm.py                 template / OpenAI-compatible / Langflow generators with fallback
  advisor.py             orchestrator used by both API and UI
  api.py                 FastAPI app
  knowledge/*.md         14 agronomy guideline documents
ui/streamlit_app.py      dashboard
scripts/train.py         → artifacts/crop_model.joblib, reports/metrics.json
scripts/eval_retrieval.py→ reports/retrieval_metrics.json
data/                    crop dataset, sample fields, retrieval eval set
tests/                   pytest suite (64 tests)
legacy/                  original Langflow + Astra DB + watsonx scripts
ci/                      GitHub Actions workflow (see CI note)
docs/                    screenshots, interview notes
```

## Deployment notes

- **Render / Railway / Fly.io:** deploy the Dockerfile as is. Set the port to `8000` for the API. For the UI, override the command to `streamlit run ui/streamlit_app.py --server.port=$PORT --server.address=0.0.0.0`.
- **EC2 / any VM:** install Docker, `git clone`, then `docker compose up -d`. Put Nginx or Caddy in front for TLS.
- **Streamlit Community Cloud:** point it at `ui/streamlit_app.py`. It installs from `pyproject.toml`. Secrets go in the app settings only if you use an LLM provider.
- The API container used about 140 MB of RAM after warm-up (measured with `docker stats`). The app needs no GPU. The image is about 1.1 GB, mostly pyarrow and scipy pulled in by Streamlit and scikit-learn. A build without the UI would be smaller.

## Limitations

- **Dataset.** The public *Crop Recommendation* dataset is clean and balanced (100 rows per crop), with narrow bands per crop. Real field data is noisier, so the healthy bands should be recalibrated on local data.
- **The bands are statistical, not agronomic.** "Outside the 5–95 % range of this dataset" is a sensible first warning, but it is not an expert threshold. For example, this data's chickpea humidity band is 14–20 %.
- **There is no soil-moisture or time-series input yet.** Each analysis is a single snapshot.
- **Lexical retrieval misses meaning.** For "brown burnt edges on banana leaves", the potassium section ranks second, behind cold stress.
- **The knowledge base is short general guidance** that I wrote from standard agronomy practice. It is not a replacement for ICAR, KVK or Soil Health Card advice. The app shows a disclaimer.

## Future work

- Dense or hybrid retrieval (small sentence embeddings combined with BM25), checked on a held-out question set
- Ingest official ICAR/FAO PDFs, reusing the chunker from `legacy/ingest_pdfs.py`
- Time-series stress forecasting (LSTM/GRU) from IoT sensors, and NDVI from satellite imagery
- Multi-language advice (Kannada, Hindi) and SMS alerts
- Calibrate the health-score weights against yield outcomes

## Credits

- Dataset: *Crop Recommendation Dataset* (Atharva Ingle, Kaggle), augmented from Indian rainfall, climate and fertiliser data
- Original hackathon team: Tech Titans (Sai Shreekar G, Sai Kumar R, Prajwal Ganesh C)
- See [`docs/INTERVIEW_NOTES.md`](docs/INTERVIEW_NOTES.md) for design decisions and Q&A
