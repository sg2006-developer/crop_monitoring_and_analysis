import json

import pytest

from crop_advisor.config import ROOT, get_settings
from crop_advisor.retriever import BM25, Retriever, expand, load_chunks, tokenize


@pytest.fixture(scope="module")
def chunks():
    return load_chunks(get_settings().knowledge_dir)


def test_chunks_loaded_with_metadata(chunks):
    assert len(chunks) >= 30
    assert len({c.doc_id for c in chunks}) == 14
    assert all(c.title and c.section and c.text for c in chunks)


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("The pH is 4.8, what?") == ["ph", "4", "8"]


def test_expand_adds_synonyms():
    assert "scorch" in expand(["burnt"])
    assert expand(["unrelated"]) == ["unrelated"]


@pytest.mark.parametrize("method", ["bm25", "tfidf"])
@pytest.mark.parametrize(
    "query,doc",
    [
        ("how much lime for acidic soil", "soil_ph"),
        ("field flooded after monsoon", "waterlogging"),
        ("when to apply DAP", "phosphorus"),
    ],
)
def test_top_hit(chunks, method, query, doc):
    hits = Retriever(chunks, method).search(query, k=3)
    assert hits[0].chunk.doc_id == doc


def test_doc_filter_and_empty_query(chunks):
    r = Retriever(chunks)
    hits = r.search("deficiency", k=5, doc_ids={"potassium"})
    assert hits and all(h.chunk.doc_id == "potassium" for h in hits)
    assert r.search("   ") == []
    assert r.search("zzzz qqqq") == []


def test_invalid_method(chunks):
    with pytest.raises(ValueError):
        Retriever(chunks, "dense")


def test_bm25_prefers_rarer_term():
    bm = BM25([["a", "b"], ["a", "c"], ["a", "a", "a"]])
    s = bm.scores(["b"])
    assert s[0] > 0 and s[1] == 0 and s[2] == 0


def test_eval_set_meets_floor(chunks):
    """Guards against regressions; numbers in reports/retrieval_metrics.json."""
    from scripts.eval_retrieval import evaluate

    rows = [json.loads(line) for line in (ROOT / "data" / "retrieval_eval.jsonl").open()]
    m = evaluate(Retriever(chunks, "bm25"), rows)
    assert m["hit@3"] >= 0.9
    assert m["mrr"] >= 0.85


def test_missing_dir_raises(tmp_path):
    with pytest.raises(ValueError):
        load_chunks(tmp_path)
