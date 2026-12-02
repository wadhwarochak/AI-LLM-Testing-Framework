
from types import SimpleNamespace

import pytest
from openai import OpenAIError

from src.llm import openai_client


def test_successful_response(monkeypatch):
    """Verify successful OpenAI response."""

    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")

    class FakeOpenAI:
        def __init__(self, api_key):
            assert api_key == "test-api-key"
            self.responses = self

        def create(self, model, input):
            assert model == "gpt-4.1-mini"
            assert input == "Explain ETL testing"

            return SimpleNamespace(
                output_text="ETL testing validates data pipelines."
            )

    monkeypatch.setattr(
        openai_client, "OpenAI", FakeOpenAI
    )

    result = openai_client.generate_response(
        "Explain ETL testing"
    )

    assert result == "ETL testing validates data pipelines."


def test_empty_prompt():
    """Verify empty prompts are rejected."""

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        openai_client.generate_response("")


def test_missing_api_key(monkeypatch):
    """Verify missing API key is handled."""

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(
        ValueError,
        match="OPENAI_API_KEY is not configured"
    ):
        openai_client.generate_response("Hello AI")


def test_openai_api_failure(monkeypatch):
    """Verify OpenAI API failures are handled."""

    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")

    class FakeOpenAI:
        def __init__(self, api_key):
            self.responses = self

        def create(self, model, input):
            raise OpenAIError("Simulated API failure")

    monkeypatch.setattr(
        openai_client, "OpenAI", FakeOpenAI
    )

    with pytest.raises(
        RuntimeError,
        match="OpenAI API request failed"
    ):
        openai_client.generate_response("Test prompt")
