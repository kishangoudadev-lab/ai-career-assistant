from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    gemini_model: str
    documents_path: Path | None
    max_upload_bytes: int = 2_000_000
    chunk_size: int = 700
    chunk_overlap: int = 100
    max_context_chunks: int = 4

    @classmethod
    def from_env(cls) -> "Settings":
        raw_path = os.getenv("DOCUMENTS_PATH", "data/documents.json").strip()
        if raw_path.lower() in {"", "none", "memory", ":memory:"}:
            documents_path = None
        else:
            path = Path(raw_path).expanduser()
            documents_path = path if path.is_absolute() else PROJECT_ROOT / path

        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip()
            or "gemini-3.6-flash",
            documents_path=documents_path,
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", "2000000")),
        )
