"""Answer generation. Offline extractive templates by default; LLMs are optional.

Providers
---------
template  Extractive: picks the retrieved sentences that best match the query.
          No network, deterministic, always available. Used as the fallback.
openai    Any OpenAI-compatible /chat/completions endpoint (OpenAI, Ollama,
          vLLM, IBM watsonx via an OpenAI-compatible gateway, ...).
langflow  The original hosted Langflow flow (IBM Granite + Astra DB).
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass

import requests

from .config import Settings
from .retriever import Hit, tokenize

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an agronomy advisor for farmers. Answer using ONLY the numbered context passages. "
    "Cite passages like [1]. If the context does not cover the question, say so. Be concise, "
    "practical and cautious; recommend a soil test or the local extension office for doses."
)


@dataclass
class Generation:
    text: str
    provider: str
    fallback_reason: str | None = None


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def best_sentences(query: str, hit: Hit, n: int = 2) -> list[str]:
    """Rank a chunk's sentences by token overlap with the query, keep original order."""
    q = set(tokenize(query))
    sents = split_sentences(hit.chunk.text)
    scored = [(len(q & set(tokenize(s))), i) for i, s in enumerate(sents)]
    keep = sorted(i for _, i in sorted(scored, key=lambda t: (-t[0], t[1]))[:n])
    return [sents[i] for i in keep]


def extractive_answer(question: str, hits: list[Hit]) -> str:
    if not hits:
        return (
            "I could not find anything about that in the knowledge base. Try asking about "
            "nutrients (N, P, K), soil pH, water, temperature or disease risk."
        )
    lines = []
    for i, hit in enumerate(hits, 1):
        body = " ".join(best_sentences(question, hit))
        lines.append(f"- {body} [{i}]")
    return "From the agronomy guidelines:\n" + "\n".join(lines)


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(
        f"[{i}] {h.chunk.title} - {h.chunk.section}: {h.chunk.text}" for i, h in enumerate(hits, 1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def _openai(settings: Settings, question: str, hits: list[Hit]) -> str:
    headers = {"Content-Type": "application/json"}
    if settings.openai_api_key:
        headers["Authorization"] = f"Bearer {settings.openai_api_key}"
    resp = requests.post(
        settings.openai_base_url.rstrip("/") + "/chat/completions",
        json={
            "model": settings.openai_model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        },
        headers=headers,
        timeout=settings.llm_timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def extract_langflow_message(response: dict) -> str:
    """Pull the chat text out of a Langflow /run response (shape varies by version)."""
    outputs = response.get("outputs") or []
    inner = (outputs[0].get("outputs") or []) if outputs else []
    message = (inner[0].get("results") or {}).get("message", {}) if inner else {}
    if isinstance(message.get("text"), str):
        return message["text"]
    data = message.get("data") or {}
    if isinstance(data.get("text"), str):
        return data["text"]
    raise ValueError("Could not find message text in Langflow response")


def _langflow(settings: Settings, question: str, hits: list[Hit]) -> str:
    if not settings.langflow_api_url:
        raise ValueError("LANGFLOW_API_URL is not set")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if settings.langflow_token:
        headers["Authorization"] = f"Bearer {settings.langflow_token}"
    if settings.langflow_org_id:
        headers["X-DataStax-Current-Org"] = settings.langflow_org_id
    resp = requests.post(
        settings.langflow_api_url,
        json={
            "input_value": build_prompt(question, hits),
            "input_type": "chat",
            "output_type": "chat",
            "session_id": str(uuid.uuid4()),
        },
        headers=headers,
        timeout=settings.llm_timeout,
    )
    resp.raise_for_status()
    return extract_langflow_message(resp.json())


PROVIDERS = {"openai": _openai, "langflow": _langflow}


def generate(settings: Settings, question: str, hits: list[Hit]) -> Generation:
    provider = settings.llm_provider.lower()
    if provider == "template" or not hits:
        return Generation(extractive_answer(question, hits), "template")
    fn = PROVIDERS.get(provider)
    if fn is None:
        reason = f"unknown LLM_PROVIDER '{provider}'"
    else:
        try:
            return Generation(fn(settings, question, hits), provider)
        except Exception as exc:  # network, auth, schema: degrade, don't crash
            reason = f"{provider} failed: {type(exc).__name__}: {exc}"[:300]
    log.warning("Falling back to template answer (%s)", reason)
    return Generation(extractive_answer(question, hits), "template", reason)
