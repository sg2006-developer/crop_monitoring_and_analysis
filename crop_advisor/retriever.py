"""Local retrieval over the agronomy knowledge base (the "R" in RAG).

Documents are Markdown files split into one chunk per "## " section. Two
lexical rankers are provided and compared in scripts/eval_retrieval.py:
TF-IDF cosine similarity and Okapi BM25. Both run in milliseconds on CPU and
need no API key or vector database, so the app works offline.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

_TOKEN = re.compile(r"[a-z0-9]+")


# Farmer wording -> agronomy wording. Lexical rankers miss these pairs otherwise
# ("burnt edges" vs "scorch"). Applied to queries only, never to documents.
SYNONYMS: dict[str, str] = {
    "hot": "heat",
    "heatwave": "heat",
    "burnt": "scorch",
    "burned": "scorch",
    "burning": "scorch",
    "yellow": "yellowing chlorosis",
    "yellowish": "yellowing chlorosis",
    "pale": "chlorosis",
    "flooded": "waterlogging",
    "flood": "waterlogging",
    "waterlogged": "waterlogging",
    "dry": "drought",
    "wilting": "wilt water stress",
    "wilted": "wilt water stress",
    "falling": "lodging",
    "lodged": "lodging",
    "fungus": "fungal",
    "mould": "fungal",
    "mold": "fungal",
    "cold": "cold frost",
    "chilly": "cold",
    "acid": "acidic",
    "salty": "sodic",
    "manure": "organic manure",
    "purple": "purplish phosphorus",
    "potash": "potassium",
    "urea": "nitrogen",
    "dap": "phosphorus",
    "fertilizer": "fertiliser",
    "fertilizers": "fertiliser",
}


def expand(tokens: list[str]) -> list[str]:
    out = list(tokens)
    for t in tokens:
        out.extend(SYNONYMS.get(t, "").split())
    return out


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "text": self.chunk.text,
            "score": round(self.score, 4),
        }


def load_chunks(knowledge_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(knowledge_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title_match = re.search(r"^# (.+)$", raw, flags=re.M)
        title = title_match.group(1).strip() if title_match else path.stem
        for i, part in enumerate(re.split(r"^## ", raw, flags=re.M)[1:]):
            section, _, body = part.partition("\n")
            chunks.append(
                Chunk(
                    chunk_id=f"{path.stem}#{i}",
                    doc_id=path.stem,
                    title=title,
                    section=section.strip(),
                    text=" ".join(body.split()),
                )
            )
    if not chunks:
        raise ValueError(f"No knowledge chunks found in {knowledge_dir}")
    return chunks


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean())
        n = len(docs)
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.tf], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out


class Retriever:
    def __init__(self, chunks: list[Chunk], method: str = "bm25", expand_query: bool = True):
        if method not in {"bm25", "tfidf"}:
            raise ValueError("method must be 'bm25' or 'tfidf'")
        self.chunks, self.method, self.expand_query = chunks, method, expand_query
        corpus = [f"{c.title} {c.section} {c.text}" for c in chunks]
        if method == "tfidf":
            self.vec = TfidfVectorizer(
                tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True
            )
            self.matrix = self.vec.fit_transform(corpus)
        else:
            self.bm25 = BM25([tokenize(t) for t in corpus])

    @classmethod
    def from_dir(cls, knowledge_dir: Path, method: str = "bm25", expand_query: bool = True):
        return cls(load_chunks(knowledge_dir), method, expand_query)

    def search(self, query: str, k: int = 3, doc_ids: set[str] | None = None) -> list[Hit]:
        """Top-k chunks by score; optionally restricted to some documents."""
        if not query.strip():
            return []
        tokens = tokenize(query)
        if self.expand_query:
            tokens = expand(tokens)
        if self.method == "tfidf":
            q = self.vec.transform([" ".join(tokens)])
            scores = (self.matrix @ q.T).toarray().ravel()
        else:
            scores = self.bm25.scores(tokens)
        if doc_ids is not None:
            mask = np.array([c.doc_id in doc_ids for c in self.chunks])
            scores = np.where(mask, scores, 0.0)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]
