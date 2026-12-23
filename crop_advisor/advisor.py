"""Orchestrator: the agent pipeline from the original Langflow design, in plain Python.

readings -> Data Analysis + Risk Detection (stress.py)
         -> Crop suitability (model.py)
         -> Knowledge retrieval per detected stress (retriever.py)
         -> Advisory generation (llm.py)
"""

from __future__ import annotations

import logging
import time
from functools import cached_property

from .config import Settings, get_settings
from .llm import best_sentences, generate
from .model import ModelBundle, load_or_train
from .retriever import Hit, Retriever
from .stress import Flag, analyze

log = logging.getLogger(__name__)

DISCLAIMER = (
    "General guidance only. Confirm doses with a soil test and your local agriculture "
    "extension office (e.g. KVK) before applying."
)


class Advisor:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    @cached_property
    def bundle(self) -> ModelBundle:
        s = self.settings
        return load_or_train(s.model_path, s.data_path, s.metrics_path)

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever.from_dir(self.settings.knowledge_dir)

    @property
    def crops(self) -> list[str]:
        return self.bundle.classes

    def recommend(self, readings: dict[str, float], k: int = 3) -> list[dict]:
        return self.bundle.recommend(readings, k)

    def _action_for(self, crop: str, flag: Flag) -> tuple[str, Hit | None]:
        # Search the condition's own guideline doc, so advice is always on-topic.
        query = flag.keywords
        hits = self.retriever.search(query, k=1, doc_ids={flag.doc_id})
        if not hits:
            return "No specific guidance found in the knowledge base.", None
        return " ".join(best_sentences(query, hits[0], n=2)), hits[0]

    def analyze(self, crop: str, readings: dict[str, float]) -> dict:
        start = time.perf_counter()
        report = analyze(crop, readings, self.bundle.profiles)
        probs = self.bundle.predict_proba(readings)
        actions, sources = [], {}
        for flag in report.flags[:4]:  # most severe first
            text, hit = self._action_for(crop, flag)
            ref = None
            if hit is not None:
                sources.setdefault(hit.chunk.chunk_id, hit.to_dict())
                ref = hit.chunk.chunk_id
            actions.append(
                {
                    "condition": flag.condition,
                    "severity": flag.severity,
                    "action": text,
                    "source": ref,
                }
            )
        if report.flags:
            worst = ", ".join(f"{f.condition.lower()} ({f.severity})" for f in report.flags[:3])
            summary = (
                f"{crop.title()} is {report.status.lower()} (score {report.health_score}/100). "
                f"Main issues: {worst}."
            )
        else:
            summary = (
                f"{crop.title()} looks healthy (score 100/100): all readings are inside "
                "the typical range for this crop."
            )
        result = {
            **report.to_dict(),
            "summary": summary,
            "suitability": {
                "probability": round(probs.get(crop, 0.0), 4),
                "top_crops": self.recommend(readings, 3),
            },
            "actions": actions,
            "sources": list(sources.values()),
            "disclaimer": DISCLAIMER,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
        log.info("analyze crop=%s score=%s flags=%d", crop, report.health_score, len(report.flags))
        return result

    def ask(self, question: str, k: int | None = None) -> dict:
        start = time.perf_counter()
        hits = self.retriever.search(question, k=k or self.settings.retrieval_k)
        gen = generate(self.settings, question, hits)
        return {
            "question": question,
            "answer": gen.text,
            "provider": gen.provider,
            "fallback_reason": gen.fallback_reason,
            "sources": [h.to_dict() for h in hits],
            "disclaimer": DISCLAIMER,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }
