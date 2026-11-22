"""Check meaningful extraction and the single-call LLM boundary offline."""

import json

import httpx
import pytest

from legal_doc_analyzer.llm_baseline import LLMConfig, predict_llm
from legal_doc_analyzer.regex_baseline import predict_regex
from legal_doc_analyzer.schema import FIELDS

TEXT = (
    "SUPPLY AGREEMENT\n\n"
    "This agreement is dated as of January 1, 2024 between Alpha Inc. and Beta LLC. "
    "It automatically renews for one year. "
    "Either party may terminate without cause on thirty days notice. "
    "The total liability shall not exceed $1000. "
    "This agreement is governed by the laws of New York."
)


def test_regex_extracts_clauses_and_returns_exact_source_offsets():
    result = predict_regex(TEXT, "example")
    assert result.fields["agreement_date"][0].text == "January 1, 2024"
    for key in (
        "document_name",
        "parties",
        "renewal_term",
        "termination_for_convenience",
        "liability_cap",
        "governing_law",
    ):
        assert result.fields[key], key
    assert result.fields["uncapped_liability"] == []
    for spans in result.fields.values():
        assert all(TEXT[span.start : span.end] == span.text for span in spans)


def test_llm_uses_one_full_document_request_and_rejects_invented_quotes():
    calls = []

    def respond(request):
        calls.append(request)
        body = json.loads(request.content)
        assert body["messages"][1]["content"].endswith(TEXT)
        assert body["model"] == "qwen3.6-35b-a3b"
        assert body["temperature"] == 0
        assert "tools" not in body
        fields = {name: [] for name in FIELDS}
        fields["parties"] = ["Alpha Inc.", "Imaginary Corp."]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps({"fields": fields}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    result = predict_llm(
        TEXT,
        "opaque-id",
        LLMConfig(api_key="test-key", model="qwen3.6-35b-a3b"),
        transport=httpx.MockTransport(respond),
    )
    assert len(calls) == 1
    assert [span.text for span in result.fields["parties"]] == ["Alpha Inc."]
    assert len(result.warnings) == 1
    assert result.usage["prompt_tokens"] == 100
    assert "test-key" not in result.model_dump_json()


@pytest.mark.parametrize(
    "mode", ["http", "json", "truncated", "missing_fields", "bad_envelope"]
)
def test_llm_never_retries_or_repairs_a_failed_response(mode):
    calls = []

    def respond(request):
        calls.append(request)
        if mode == "http":
            return httpx.Response(429, text="provider details must not be echoed")
        if mode == "bad_envelope":
            return httpx.Response(200, json={"choices": ["wrong shape"]})
        content = "not-json" if mode == "json" else '{"fields": {}}'
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length" if mode == "truncated" else "stop",
                        "message": {"content": content},
                    }
                ]
            },
        )

    with pytest.raises(ValueError, match="no retry"):
        predict_llm(
            TEXT,
            "id",
            LLMConfig(api_key="test-key", model="test-model"),
            transport=httpx.MockTransport(respond),
        )
    assert len(calls) == 1


def test_context_guard_sends_no_request():
    def respond(request):
        pytest.fail("Context guard must run before the HTTP request")

    with pytest.raises(ValueError, match="no request sent"):
        predict_llm(
            TEXT,
            "id",
            LLMConfig(api_key="test-key", model="test-model", max_input_chars=1),
            transport=httpx.MockTransport(respond),
        )


def test_neuraldeep_environment_defaults(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEURAL_DEEP_API_KEY", "private-test-key")
    config = LLMConfig.from_environment()
    assert config.model == "qwen3.6-35b-a3b"
    assert config.base_url == "https://api.neuraldeep.ru/v1"
    assert "private-test-key" not in repr(config)
