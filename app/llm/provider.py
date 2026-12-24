from collections.abc import Sequence
from typing import Protocol

import litellm

from app.core.config import Settings
from app.llm.schemas import ChatMessage, LLMResponse, TokenUsage


class LLMProvider(Protocol):
    async def generate(
        self,
        messages: Sequence[ChatMessage],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...


class LiteLLMProvider:
    def __init__(self, settings: Settings):
        self.model = settings.llm_model
        self.api_key = settings.llm_api_key
        self.api_base = settings.llm_api_base

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("At least one message is required")

        kwargs = {
            "model": self.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "temperature": temperature,
        }

        if self.api_key is not None:
            kwargs["api_key"] = self.api_key.get_secret_value()

        if self.api_base is not None:
            kwargs["api_base"] = self.api_base

        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        response = await litellm.acompletion(**kwargs)

        content = response.choices[0].message.content

        if not isinstance(content, str):
            raise RuntimeError("LLM returned an empty or unsupported response")

        usage = response.usage

        return LLMResponse(
            content=content,
            model=response.model or self.model,
            usage=TokenUsage(
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
            ),
            finish_reason=response.choices[0].finish_reason,
        )
