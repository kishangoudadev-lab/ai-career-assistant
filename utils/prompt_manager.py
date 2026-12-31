from __future__ import annotations

from pathlib import Path


class PromptManager:
    def __init__(self, prompt_dir: Path | None = None):
        self.prompt_dir = prompt_dir or Path(__file__).resolve().parent.parent / "prompts"

    def load_prompt(self, filename: str) -> str:
        safe_name = Path(filename).name
        path = self.prompt_dir / safe_name
        if not path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {safe_name}")
        return path.read_text(encoding="utf-8")

    def format_prompt(self, filename: str, **kwargs: object) -> str:
        template = self.load_prompt(filename)
        try:
            return template.format(**kwargs)
        except KeyError as exc:
            raise ValueError(f"Missing prompt field: {exc.args[0]}") from exc

    def system_prompt(self) -> str:
        return self.load_prompt("system.txt")
