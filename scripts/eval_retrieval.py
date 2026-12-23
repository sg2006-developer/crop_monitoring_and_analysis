"""Measure retrieval quality on a small hand-labelled query set.

Metrics are computed at document level: a query counts as a hit@k if any of
its relevant documents appears among the top-k retrieved chunks.
"""

import json
import sys
import time
from pathlib import Path

from crop_advisor.config import ROOT, get_settings
from crop_advisor.retriever import Retriever, load_chunks


def evaluate(retriever: Retriever, rows: list[dict], k: int = 3) -> dict:
    hits1 = hitsk = rr = 0.0
    start = time.perf_counter()
    for row in rows:
        docs = []
        for h in retriever.search(row["query"], k=10):
            if h.chunk.doc_id not in docs:
                docs.append(h.chunk.doc_id)
        ranks = [i + 1 for i, d in enumerate(docs) if d in row["relevant"]]
        first = min(ranks) if ranks else None
        hits1 += first == 1
        hitsk += first is not None and first <= k
        rr += 1 / first if first else 0
    n = len(rows)
    return {
        "queries": n,
        "hit@1": round(hits1 / n, 4),
        f"hit@{k}": round(hitsk / n, 4),
        "mrr": round(rr / n, 4),
        "latency_ms_per_query": round((time.perf_counter() - start) * 1000 / n, 3),
    }


if __name__ == "__main__":
    s = get_settings()
    rows = [json.loads(line) for line in (ROOT / "data" / "retrieval_eval.jsonl").open()]
    chunks = load_chunks(s.knowledge_dir)
    results = {
        f"{m}{'+expansion' if e else ''}": evaluate(Retriever(chunks, m, expand_query=e), rows)
        for m in ("tfidf", "bm25")
        for e in (False, True)
    }
    results["chunks"] = len(chunks)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "retrieval_metrics.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
