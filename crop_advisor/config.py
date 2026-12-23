"""Runtime settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value) if value else default


@dataclass(frozen=True)
class Settings:
    data_path: Path = field(
        default_factory=lambda: _path("CROP_DATA_PATH", ROOT / "data" / "crop_recommendation.csv")
    )
    model_path: Path = field(
        default_factory=lambda: _path("CROP_MODEL_PATH", ROOT / "artifacts" / "crop_model.joblib")
    )
    metrics_path: Path = field(
        default_factory=lambda: _path("CROP_METRICS_PATH", ROOT / "reports" / "metrics.json")
    )
    knowledge_dir: Path = field(
        default_factory=lambda: _path("KNOWLEDGE_DIR", Path(__file__).parent / "knowledge")
    )
    # LLM provider: "template" (offline, default), "openai" (any OpenAI-compatible API,
    # including Ollama), or "langflow" (the original hosted Langflow flow).
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "template"))
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "30")))
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    langflow_api_url: str = field(default_factory=lambda: os.getenv("LANGFLOW_API_URL", ""))
    langflow_token: str = field(default_factory=lambda: os.getenv("LANGFLOW_TOKEN", ""))
    langflow_org_id: str = field(default_factory=lambda: os.getenv("LANGFLOW_ORG_ID", ""))
    retrieval_k: int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_K", "3")))


def get_settings() -> Settings:
    return Settings()
