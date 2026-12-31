from __future__ import annotations

import os
from typing import Any

from google import genai
from google.genai import types

from utils.prompt_manager import PromptManager


class LLMError(RuntimeError):
    pass


class LLMNotConfiguredError(LLMError):
    pass


class LLM:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        system_instruction: str | None = None,
    ):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self.system_instruction = system_instruction or PromptManager().system_prompt()

        if client is not None:
            self.client = client
        else:
            key = api_key or os.getenv("GEMINI_API_KEY")
            self.client = genai.Client(api_key=key) if key else None

    @property
    def is_configured(self) -> bool:
        return self.client is not None

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")
        if self.client is None:
            raise LLMNotConfiguredError(
                "GEMINI_API_KEY is not set. Add it to .env or the environment."
            )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=self.system_instruction,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
        except Exception as exc:
            raise LLMError(f"Gemini request failed: {exc}") from exc

        if not text:
            raise LLMError("Gemini returned an empty response.")
        return text
