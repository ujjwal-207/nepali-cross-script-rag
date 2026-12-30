"""Unit tests for Grounded RAG Generation Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.generation.rag_pipeline import (
    APIKeyPool,
    ContextChunk,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    GroundedRAGPipeline,
    RateLimitError,
    SchemaValidationError,
    detect_query_script,
    extract_inline_citations,
    parse_and_validate_rag_json,
    resolve_api_keys,
    resolve_model_name,
    resolve_response_language,
    verify_citations,
)


def _sample_chunks() -> list[ContextChunk]:
    return [
        ContextChunk(
            chunk_id="nrb_mp_2082_83_ne_c018",
            doc_id="nrb_mp_2082_83_ne",
            source="NRB",
            page=9,
            section="मौद्रिक उपाय",
            text="ब्याजदर करिडोरको माथिल्लो सीमाको रूपमा रहेको बैंकदरलाई ६.० प्रतिशत, नीतिगत दरलाई ४.५ प्रतिशत र निक्षेप सङ्कलन दरलाई २.७५ प्रतिशत कायम गरिएको छ।",
        ),
        ContextChunk(
            chunk_id="sebon_margin_trading_dir_2082_ne_c004",
            doc_id="sebon_margin_trading_dir_2082_ne",
            source="SEBON",
            page=2,
            section="मार्जिन कारोबार",
            text="मार्जिन कारोबार सुविधा अन्तर्गत प्रारम्भिक मार्जिन कम्तीमा ३० प्रतिशत कायम गर्नु पर्नेछ।",
        ),
    ]


def test_resolve_model_aliases() -> None:
    assert resolve_model_name("llama-3.3-70b") == "llama-3.3-70b-versatile"
    assert resolve_model_name("llama-3.1-8b") == "llama-3.1-8b-instant"
    assert resolve_model_name("gemini-flash") == "gemini-3.5-flash-lite"
    assert resolve_model_name("qwen/qwen3.8-27b") == "qwen/qwen3.8-27b"


def test_detect_query_script_and_response_language() -> None:
    assert detect_query_script("बैंकदर कति प्रतिशत कायम गरिएको छ?") == "devanagari"
    assert (
        detect_query_script("FY 2082/83 ko monetary policy ma bank rate kati percent cha?")
        == "romanized"
    )
    assert (
        detect_query_script("What is the bank rate set in the FY 2082/83 Monetary Policy?")
        == "english"
    )

    assert resolve_response_language("devanagari") == "nepali"
    assert resolve_response_language("english") == "english"
    assert resolve_response_language("romanized", romanized_response_language="english") == "english"
    assert resolve_response_language("romanized", romanized_response_language="nepali") == "nepali"
    assert resolve_response_language("romanized", romanized_response_language="romanized") == "romanized"
    assert resolve_response_language("devanagari", response_language="english") == "english"


def test_resolve_api_keys_precedence_and_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_BACKUP_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        'GROQ_API_KEY="k1, k2"\nGROQ_BACKUP_KEY=k_backup\nGEMINI_API_KEY=g1\n',
        encoding="utf-8",
    )

    # 1. Explicit key wins over everything
    assert resolve_api_keys("groq", api_key="explicit_a,explicit_b", env_path=env_file) == [
        "explicit_a",
        "explicit_b",
    ]
    # 2. Custom env var name reads from .env
    assert resolve_api_keys("groq", api_key_env="GROQ_BACKUP_KEY", env_path=env_file) == [
        "k_backup"
    ]
    # 3. Default env var parses comma-separated keys
    assert resolve_api_keys("groq", env_path=env_file) == ["k1", "k2"]
    assert resolve_api_keys("gemini", env_path=env_file) == ["g1"]
    # 4. OS environment overrides .env
    monkeypatch.setenv("GROQ_API_KEY", "env_override")
    assert resolve_api_keys("groq", env_path=env_file) == ["env_override"]


def test_parse_and_validate_rag_json_clean_fenced_and_think() -> None:
    raw = (
        "<think>reasoning here</think>\n"
        "```json\n"
        '{"answer": "Bank rate is 6.0% [nrb_mp_2082_83_ne_c018].", '
        '"citations": ["nrb_mp_2082_83_ne_c018"], '
        '"is_answerable": true, "confidence": "high"}\n'
        "```"
    )
    parsed = parse_and_validate_rag_json(raw)
    assert parsed.is_answerable is True
    assert parsed.citations == ("nrb_mp_2082_83_ne_c018",)
    assert parsed.confidence == "high"


def test_parse_and_validate_rag_json_errors() -> None:
    with pytest.raises(SchemaValidationError):
        parse_and_validate_rag_json("not json at all")

    with pytest.raises(SchemaValidationError):
        parse_and_validate_rag_json('{"answer": "ok", "citations": [], "is_answerable": "yes"}')

    with pytest.raises(SchemaValidationError):
        parse_and_validate_rag_json('{"answer": "", "citations": [], "is_answerable": true}')


def test_citation_extraction_and_verification() -> None:
    answer = (
        "The bank rate is 6.0% [nrb_mp_2082_83_ne_c018] and initial margin is 30% "
        "[sebon_margin_trading_dir_2082_ne_c004, fake_doc_2099_ne_c999]."
    )
    provided = ["nrb_mp_2082_83_ne_c018", "sebon_margin_trading_dir_2082_ne_c004"]
    inline = extract_inline_citations(answer, provided)
    assert inline == (
        "nrb_mp_2082_83_ne_c018",
        "sebon_margin_trading_dir_2082_ne_c004",
        "fake_doc_2099_ne_c999",
    )

    verified, hallucinated = verify_citations(
        ["nrb_mp_2082_83_ne_c018", "another_fake_doc_c001"],
        inline,
        provided,
    )
    assert verified == (
        "nrb_mp_2082_83_ne_c018",
        "sebon_margin_trading_dir_2082_ne_c004",
    )
    assert hallucinated == ("another_fake_doc_c001", "fake_doc_2099_ne_c999")


def test_groq_pipeline_end_to_end_and_payload() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "Bank rate is 6.0%, policy rate is 4.5%, and deposit collection rate is 2.75% [nrb_mp_2082_83_ne_c018].",
                                    "citations": ["nrb_mp_2082_83_ne_c018"],
                                    "is_answerable": True,
                                    "confidence": "high",
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 310,
                    "completion_tokens": 48,
                    "total_tokens": 358,
                },
            },
        )

    pipeline = GroundedRAGPipeline(
        provider="groq",
        model="llama-3.3-70b",
        api_key="gsk_test_123",
        transport=fake_transport,
    )
    res = pipeline.generate(
        "What is the bank rate in FY 2082/83?",
        _sample_chunks(),
    )

    assert captured["headers"]["Authorization"] == "Bearer gsk_test_123"
    assert captured["payload"]["model"] == "llama-3.3-70b-versatile"
    assert captured["payload"]["temperature"] == 0.0
    assert captured["payload"]["response_format"] == {"type": "json_object"}

    assert res.error is None
    assert res.is_answerable is True
    assert res.is_refusal is False
    assert res.verified_citations == ("nrb_mp_2082_83_ne_c018",)
    assert res.hallucinated_citations == ()
    assert res.total_tokens == 358
    assert res.attempts == 1


def test_gemini_pipeline_end_to_end_and_refusal() -> None:
    captured: dict[str, Any] = {}

    def fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return (
            200,
            {},
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "answer": "Information not found in the provided regulatory documents.",
                                            "citations": [],
                                            "is_answerable": False,
                                            "confidence": "high",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 250,
                    "candidatesTokenCount": 25,
                    "totalTokenCount": 275,
                },
            },
        )

    pipeline = GroundedRAGPipeline(
        provider="gemini",
        model="gemini-flash",
        api_key="AIza_test_key",
        transport=fake_transport,
    )
    res = pipeline.generate(
        "What is today's USD selling exchange rate published by NRB?",
        _sample_chunks(),
    )

    assert DEFAULT_GEMINI_MODEL in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "AIza_test_key"
    assert captured["payload"]["generationConfig"]["temperature"] == 0.0
    assert captured["payload"]["generationConfig"]["responseMimeType"] == "application/json"

    assert res.error is None
    assert res.is_answerable is False
    assert res.is_refusal is True
    assert res.verified_citations == ()
    assert res.total_tokens == 275


def test_key_rotation_on_429_succeeds_with_second_key() -> None:
    seen_auth_headers: list[str] = []
    sleeps: list[float] = []

    def fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        seen_auth_headers.append(headers["Authorization"])
        if len(seen_auth_headers) == 1:
            return 429, {"Retry-After": "12"}, {"error": {"message": "Rate limit reached"}}
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "Initial margin is 30% [sebon_margin_trading_dir_2082_ne_c004].",
                                    "citations": ["sebon_margin_trading_dir_2082_ne_c004"],
                                    "is_answerable": True,
                                    "confidence": "high",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        )

    pipeline = GroundedRAGPipeline(
        provider="groq",
        api_key="key_exhausted,key_fresh",
        max_retries=2,
        transport=fake_transport,
        sleep_fn=sleeps.append,
    )
    res = pipeline.generate("What is the initial margin?", _sample_chunks())

    assert seen_auth_headers == ["Bearer key_exhausted", "Bearer key_fresh"]
    assert res.error is None
    assert res.attempts == 2
    assert res.api_key_index == 1
    assert res.verified_citations == ("sebon_margin_trading_dir_2082_ne_c004",)
    assert sleeps == [0.2]


def test_single_key_429_respects_retry_after_and_raises_rate_limit_error() -> None:
    sleeps: list[float] = []

    def always_429(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        return 429, {"Retry-After": "3"}, {"error": {"message": "Daily token limit reached"}}

    pipeline = GroundedRAGPipeline(
        provider="groq",
        api_key="only_key",
        max_retries=2,
        transport=always_429,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(RateLimitError, match="HTTP 429"):
        pipeline.generate("What is the bank rate?", _sample_chunks(), raise_on_error=True)

    assert sleeps == [3.0, 3.0]


def test_empty_chunks_refuses_without_calling_api() -> None:
    called = False

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Transport should not be called when chunks are empty.")

    pipeline = GroundedRAGPipeline(provider="groq", transport=fail_if_called)
    res = pipeline.generate("बैंकदर कति छ?", [])
    assert called is False
    assert res.is_refusal is True
    assert res.is_answerable is False
    assert res.attempts == 0
    assert "जानकारी फेला परेन" in res.answer


def test_groq_json_mode_400_retries_without_response_format() -> None:
    payloads: list[dict[str, Any]] = []

    def fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        payloads.append(payload)
        if len(payloads) == 1:
            return (
                400,
                {},
                {"error": {"message": "Failed to generate JSON. Please adjust your prompt."}},
            )
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "Initial margin is 30% [sebon_margin_trading_dir_2082_ne_c004].",
                                    "citations": ["sebon_margin_trading_dir_2082_ne_c004"],
                                    "is_answerable": True,
                                    "confidence": "high",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            },
        )

    pipeline = GroundedRAGPipeline(
        provider="groq",
        model="openai/gpt-oss-20b",
        api_key="test_key",
        max_retries=2,
        transport=fake_transport,
    )
    res = pipeline.generate("What is the initial margin?", _sample_chunks())
    assert res.error is None
    assert res.attempts == 2
    assert "response_format" in payloads[0]
    assert "response_format" not in payloads[1]
    assert res.verified_citations == ("sebon_margin_trading_dir_2082_ne_c004",)


def test_vercel_ai_gateway_provider_and_env_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL_AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("VERCEL_AI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("AI_GATEWAY_API_KEY=vck_test_123\n", encoding="utf-8")

    assert resolve_api_keys("vercel", env_path=env_file) == ["vck_test_123"]

    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []
    seen_models: list[str] = []

    def fake_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        seen_urls.append(url)
        seen_headers.append(headers)
        seen_models.append(payload["model"])
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "Initial margin is 30% [sebon_margin_trading_dir_2082_ne_c004].",
                                    "citations": ["sebon_margin_trading_dir_2082_ne_c004"],
                                    "is_answerable": True,
                                    "confidence": "high",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135},
            },
        )

    pipeline = GroundedRAGPipeline(
        provider="vercel",
        model="anthropic/claude-sonnet-4",
        env_path=env_file,
        transport=fake_transport,
    )
    res = pipeline.generate("What is the initial margin?", _sample_chunks())
    assert res.error is None
    assert seen_urls == ["https://ai-gateway.vercel.sh/v1/chat/completions"]
    assert seen_headers[0]["Authorization"] == "Bearer vck_test_123"
    assert seen_models == ["anthropic/claude-sonnet-4"]
    assert res.verified_citations == ("sebon_margin_trading_dir_2082_ne_c004",)
