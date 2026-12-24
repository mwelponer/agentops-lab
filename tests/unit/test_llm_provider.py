from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.llm.provider import LiteLLMProvider
from app.llm.schemas import ChatMessage


@pytest.fixture
def settings():
    return Settings(
        database_url="postgresql+asyncpg://test:test@localhost/test",
        redis_url="redis://localhost:6379/0",
        llm_model="openai/gpt-4.1-mini",
        llm_api_key=SecretStr("test-api-key"),
    )


@pytest.mark.asyncio
async def test_generate_returns_typed_response(settings, monkeypatch):
    async def fake_acompletion(**kwargs):
        assert kwargs["model"] == "openai/gpt-4.1-mini"
        assert kwargs["api_key"] == "test-api-key"
        assert kwargs["messages"] == [{"role": "user", "content": "Hello"}]

        return SimpleNamespace(
            model="openai/gpt-4.1-mini",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Hello there!"),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        )

    monkeypatch.setattr(
        "app.llm.provider.litellm.acompletion",
        fake_acompletion,
    )

    provider = LiteLLMProvider(settings)

    result = await provider.generate(
        messages=[ChatMessage(role="user", content="Hello")]
    )

    assert result.content == "Hello there!"
    assert result.model == "openai/gpt-4.1-mini"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 15
    assert result.finish_reason == "stop"


@pytest.mark.asyncio
async def test_generate_rejects_empty_messages(settings):
    provider = LiteLLMProvider(settings)

    with pytest.raises(ValueError, match="At least one message"):
        await provider.generate(messages=[])
