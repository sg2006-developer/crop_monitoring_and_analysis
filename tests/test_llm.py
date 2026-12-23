from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from crop_advisor.llm import (
    build_prompt,
    extract_langflow_message,
    extractive_answer,
    generate,
    split_sentences,
)


@pytest.fixture
def hits(advisor):
    return advisor.retriever.search("acidic soil lime", k=2)


def _resp(payload):
    r = MagicMock()
    r.json.return_value = payload
    r.raise_for_status.return_value = None
    return r


def test_split_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_extractive_answer_cites_sources(hits):
    text = extractive_answer("acidic soil lime", hits)
    assert "[1]" in text and "[2]" in text
    assert "lime" in text.lower()


def test_extractive_answer_no_hits():
    assert "could not find" in extractive_answer("x", [])


def test_prompt_contains_numbered_context(hits):
    p = build_prompt("q?", hits)
    assert p.startswith("Context:\n[1]") and "Question: q?" in p


def test_template_provider(tmp_settings, hits):
    g = generate(tmp_settings, "acidic soil", hits)
    assert g.provider == "template" and g.fallback_reason is None


def test_openai_provider_success(tmp_settings, hits):
    s = replace(tmp_settings, llm_provider="openai", openai_api_key="sk-test")
    payload = {"choices": [{"message": {"content": "Apply lime [1]."}}]}
    with patch("crop_advisor.llm.requests.post", return_value=_resp(payload)) as post:
        g = generate(s, "acidic soil", hits)
    assert g.text == "Apply lime [1]." and g.provider == "openai"
    kwargs = post.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer sk-test"
    assert kwargs["json"]["messages"][0]["role"] == "system"


def test_openai_failure_falls_back(tmp_settings, hits):
    s = replace(tmp_settings, llm_provider="openai")
    with patch("crop_advisor.llm.requests.post", side_effect=ConnectionError("down")):
        g = generate(s, "acidic soil", hits)
    assert g.provider == "template"
    assert "ConnectionError" in g.fallback_reason


def test_langflow_provider_success(tmp_settings, hits):
    s = replace(
        tmp_settings,
        llm_provider="langflow",
        langflow_api_url="http://lf/run",
        langflow_token="t",
        langflow_org_id="org",
    )
    payload = {"outputs": [{"outputs": [{"results": {"message": {"text": "Lime it."}}}]}]}
    with patch("crop_advisor.llm.requests.post", return_value=_resp(payload)) as post:
        g = generate(s, "acidic soil", hits)
    assert g.text == "Lime it." and g.provider == "langflow"
    assert post.call_args.kwargs["headers"]["X-DataStax-Current-Org"] == "org"


def test_langflow_without_url_falls_back(tmp_settings, hits):
    g = generate(replace(tmp_settings, llm_provider="langflow"), "q", hits)
    assert g.provider == "template" and "LANGFLOW_API_URL" in g.fallback_reason


def test_unknown_provider_falls_back(tmp_settings, hits):
    g = generate(replace(tmp_settings, llm_provider="nope"), "q", hits)
    assert g.provider == "template" and "unknown" in g.fallback_reason


def test_extract_langflow_message_variants():
    data_shape = {"outputs": [{"outputs": [{"results": {"message": {"data": {"text": "hi"}}}}]}]}
    assert extract_langflow_message(data_shape) == "hi"
    with pytest.raises(ValueError):
        extract_langflow_message({"outputs": []})
