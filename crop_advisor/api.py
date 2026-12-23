"""FastAPI service exposing the advisory pipeline."""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from .advisor import Advisor
from .config import ROOT

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("crop_advisor.api")


class Readings(BaseModel):
    N: Annotated[float, Field(ge=0, le=300, description="Soil nitrogen, kg/ha")]
    P: Annotated[float, Field(ge=0, le=300, description="Soil phosphorus, kg/ha")]
    K: Annotated[float, Field(ge=0, le=300, description="Soil potassium, kg/ha")]
    temperature: Annotated[float, Field(ge=-10, le=55, description="Air temperature, °C")]
    humidity: Annotated[float, Field(ge=0, le=100, description="Relative humidity, %")]
    ph: Annotated[float, Field(ge=0, le=14, description="Soil pH")]
    rainfall: Annotated[float, Field(ge=0, le=1000, description="Rainfall, mm")]

    model_config = {
        "json_schema_extra": {
            "example": {
                "N": 35,
                "P": 48,
                "K": 20,
                "temperature": 24,
                "humidity": 60,
                "ph": 6.3,
                "rainfall": 40,
            }
        }
    }


class AnalyzeRequest(BaseModel):
    crop: str = Field(..., examples=["maize"])
    readings: Readings


class RecommendRequest(BaseModel):
    readings: Readings
    k: Annotated[int, Field(ge=1, le=10)] = 3


class AskRequest(BaseModel):
    question: Annotated[str, Field(min_length=3, max_length=500)]
    k: Annotated[int, Field(ge=1, le=10)] = 3


@asynccontextmanager
async def lifespan(app: FastAPI):
    advisor = Advisor()
    _ = advisor.bundle, advisor.retriever  # warm up: load model + index once
    app.state.advisor = advisor
    log.info(
        "Advisor ready: %d crops, %d knowledge chunks",
        len(advisor.crops),
        len(advisor.retriever.chunks),
    )
    yield


app = FastAPI(
    title="Crop Health Monitoring & Advisory API",
    version=__version__,
    description="Detects crop stress from soil/weather readings and returns grounded advice.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"]
)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.1f}"
    log.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code, ms)
    return response


def _advisor(request: Request) -> Advisor:
    return request.app.state.advisor


@app.get("/health")
def health(request: Request) -> dict:
    a = _advisor(request)
    return {
        "status": "ok",
        "version": __version__,
        "model": a.bundle.metrics["selected_model"],
        "crops": len(a.crops),
        "llm_provider": a.settings.llm_provider,
    }


@app.get("/crops")
def crops(request: Request) -> dict:
    return {"crops": _advisor(request).crops}


@app.get("/samples")
def samples() -> list[dict]:
    return json.loads((ROOT / "data" / "sample_readings.json").read_text())


@app.get("/metrics")
def metrics(request: Request) -> dict:
    return _advisor(request).bundle.metrics


@app.post("/analyze")
def analyze(body: AnalyzeRequest, request: Request) -> dict:
    a = _advisor(request)
    crop = body.crop.strip().lower()
    if crop not in a.crops:
        raise HTTPException(422, f"Unknown crop '{body.crop}'. See GET /crops.")
    return a.analyze(crop, body.readings.model_dump())


@app.post("/recommend")
def recommend(body: RecommendRequest, request: Request) -> dict:
    return {"top_crops": _advisor(request).recommend(body.readings.model_dump(), body.k)}


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> dict:
    return _advisor(request).ask(body.question, body.k)
