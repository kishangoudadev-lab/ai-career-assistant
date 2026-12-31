from __future__ import annotations

from llm import LLMError, LLMNotConfiguredError


class FakeLLM:
    def __init__(
        self,
        responses: list[str] | None = None,
        configured: bool = True,
        error: LLMError | None = None,
    ):
        self.responses = list(responses or ["fake answer"])
        self.configured = configured
        self.error = error
        self.calls: list[str] = []
        self.model = "fake-model"

    @property
    def is_configured(self) -> bool:
        return self.configured

    def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        if not self.configured:
            raise LLMNotConfiguredError("GEMINI_API_KEY is not set.")
        if self.error is not None:
            raise self.error
        if len(self.responses) == 1:
            return self.responses[0]
        return self.responses.pop(0)
