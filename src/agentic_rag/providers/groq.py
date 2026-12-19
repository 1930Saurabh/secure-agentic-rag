"""Groq LLM provider via the OpenAI-compatible API."""

from __future__ import annotations

import os

import openai

from agentic_rag.config import Settings
from agentic_rag.providers.openai import OpenAIProvider


class GroqProvider(OpenAIProvider):
    """Groq LLM provider using the shared OpenAI adapter."""

    name = "groq"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)

    def _default_model(self) -> str:
        return self.settings.groq.model

    def _get_client(self) -> openai.AsyncOpenAI:
        """Initialize the client with Groq credentials and endpoint."""
        if self._client is None:
            self._client = openai.AsyncOpenAI(
                api_key=os.environ.get("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
            )
        return self._client
