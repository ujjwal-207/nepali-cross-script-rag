"""Unit tests for src.retrieval.query_normalizer (Romanized -> Devanagari)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.retrieval.query_normalizer import (
    GroqQueryNormalizer,
    clean_normalized_output,
    load_env_key,
)


def test_clean_normalized_output_strips_prefixes_and_quotes():
    assert clean_normalized_output('  "नेपाल राष्ट्र बैंकको बैंकदर कति छ?"  ') == "नेपाल राष्ट्र बैंकको बैंकदर कति छ?"
    assert clean_normalized_output("Devanagari: शेयर धितो कर्जा सीमा कति हो?") == "शेयर धितो कर्जा सीमा कति हो?"
    assert clean_normalized_output("`मौद्रिक नीति २०८२/८३`\nExplanation: ...") == "मौद्रिक नीति २०८२/८३"
    assert clean_normalized_output("<think>translate terms</think>\nशेयर धितो कर्जा सीमा कति छ?") == "शेयर धितो कर्जा सीमा कति छ?"


def test_load_env_key_reads_from_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TEST_GROQ_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nTEST_GROQ_KEY="gsk_secret_123"\n', encoding="utf-8")
    assert load_env_key("TEST_GROQ_KEY", env_path=env_file) == "gsk_secret_123"


def test_skips_devanagari_query_without_calling_api():
    called = False

    def fake_transport(*args: Any):
        nonlocal called
        called = True
        return 200, {}, {}

    normalizer = GroqQueryNormalizer(api_key="k", transport=fake_transport)
    res = normalizer.normalize("आर्थिक वर्ष २०८२/८३ को बैंकदर कति प्रतिशत हो?")
    assert not called
    assert res.was_normalized is False
    assert res.detected_script == "devanagari"
    assert res.latency_ms == 0.0
    assert res.normalized_query == "आर्थिक वर्ष २०८२/८३ को बैंकदर कति प्रतिशत हो?"


def test_normalizes_romanized_query_and_records_tokens():
    captured: dict[str, Any] = {}

    def fake_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float):
        captured["url"] = url
        captured["payload"] = payload
        return (
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा बैंकदर कति प्रतिशत छ?"
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 25,
                    "total_tokens": 145,
                },
            },
        )

    normalizer = GroqQueryNormalizer(api_key="k", transport=fake_transport)
    res = normalizer.normalize("FY 2082/83 ko monetary policy ma bank rate kati percent cha?")

    assert res.was_normalized is True
    assert res.detected_script == "latin"
    assert res.normalized_query == "आर्थिक वर्ष २०८२/८३ को मौद्रिक नीतिमा बैंकदर कति प्रतिशत छ?"
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 25
    assert res.total_tokens == 145
    assert res.error is None
    assert captured["payload"]["temperature"] == 0.0
    assert captured["payload"]["model"] == "qwen/qwen3.8-27b"


def test_retries_on_rate_limit_429_then_succeeds():
    attempts = 0
    sleeps: list[float] = []

    def fake_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, {"Retry-After": "0.25"}, {"error": {"message": "Rate limit"}}
        return (
            200,
            {},
            {
                "choices": [{"message": {"content": "शेयर धितो कर्जा कति प्रतिशत?"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    normalizer = GroqQueryNormalizer(
        api_key="k",
        transport=fake_transport,
        sleep_fn=sleeps.append,
        max_retries=2,
    )
    res = normalizer.normalize("share dhito karja kati percent?")
    assert attempts == 2
    assert sleeps == [0.25]
    assert res.was_normalized is True
    assert res.normalized_query == "शेयर धितो कर्जा कति प्रतिशत?"


def test_fallback_on_error_returns_original_query():
    def failing_transport(*args: Any):
        return 500, {}, {"error": {"message": "Internal server error"}}

    normalizer = GroqQueryNormalizer(
        api_key="k",
        transport=failing_transport,
        sleep_fn=lambda _: None,
        max_retries=1,
        fallback_on_error=True,
    )
    res = normalizer.normalize("CD ratio limit kati ho?")
    assert res.was_normalized is False
    assert res.normalized_query == "CD ratio limit kati ho?"
    assert res.error is not None and "500" in res.error

    strict_normalizer = GroqQueryNormalizer(
        api_key="k",
        transport=failing_transport,
        sleep_fn=lambda _: None,
        max_retries=0,
        fallback_on_error=False,
    )
    with pytest.raises(RuntimeError, match="500"):
        strict_normalizer.normalize("CD ratio limit kati ho?")
