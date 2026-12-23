.PHONY: install train eval test lint format api ui docker-build docker-up docker-down clean

install:        ## Create .venv and install app + UI + dev deps
	uv sync --extra ui --extra dev

train:          ## Train the crop model -> artifacts/, reports/metrics.json
	uv run python scripts/train.py

eval:           ## Measure retrieval quality -> reports/retrieval_metrics.json
	uv run python scripts/eval_retrieval.py

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .

api:            ## FastAPI on http://localhost:8000 (docs at /docs)
	uv run uvicorn crop_advisor.api:app --reload --port 8000

ui:             ## Streamlit on http://localhost:8501
	uv run streamlit run ui/streamlit_app.py

docker-build:
	docker build -t crop-advisor:latest .

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache artifacts/*.joblib **/__pycache__
