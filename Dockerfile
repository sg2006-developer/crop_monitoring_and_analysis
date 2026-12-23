# ---- builder: resolve deps with uv and train the model once ----
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra ui --no-install-project
COPY crop_advisor ./crop_advisor
COPY scripts ./scripts
COPY data ./data
# The app runs from source (PYTHONPATH), so only third-party deps live in the venv.
RUN PYTHONPATH=/app /opt/venv/bin/python scripts/train.py

# ---- runtime: slim image, non-root user ----
FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=app:app /app/artifacts ./artifacts
COPY --from=builder --chown=app:app /app/reports ./reports
COPY --chown=app:app data ./data
COPY --chown=app:app ui ./ui
COPY --chown=app:app crop_advisor ./crop_advisor
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1
CMD ["uvicorn", "crop_advisor.api:app", "--host", "0.0.0.0", "--port", "8000"]
