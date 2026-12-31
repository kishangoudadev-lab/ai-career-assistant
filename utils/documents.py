from __future__ import annotations

import io
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}
STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "but",
    "can",
    "for",
    "from",
    "have",
    "into",
    "not",
    "that",
    "the",
    "this",
    "what",
    "when",
    "with",
    "you",
    "your",
}


class DocumentError(ValueError):
    pass


def extract_text(filename: str, data: bytes, max_bytes: int = 2_000_000) -> str:
    if len(data) > max_bytes:
        raise DocumentError(f"File is too large. Limit is {max_bytes} bytes.")

    suffix = Path(filename or "upload.txt").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentError(f"Unsupported file type. Use one of: {allowed}.")

    try:
        if suffix in {".txt", ".md", ".markdown"}:
            text = data.decode("utf-8", errors="replace")
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise DocumentError(
                    "PDF support needs pypdf. Run pip install -r requirements.txt."
                ) from exc
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        else:
            try:
                from docx import Document
            except ImportError as exc:
                raise DocumentError(
                    "DOCX support needs python-docx. Run pip install -r requirements.txt."
                ) from exc
            document = Document(io.BytesIO(data))
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Could not read the document: {exc}") from exc

    text = text.strip()
    if not text:
        raise DocumentError("The document has no extractable text.")
    return text


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and less than chunk_size.")

    normalized = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines())
    normalized = normalized.strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = max(
                normalized.rfind("\n\n", start, end),
                normalized.rfind(". ", start, end),
                normalized.rfind("\n", start, end),
            )
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if len(token) >= 3 and token not in STOPWORDS and token not in tokens:
            tokens.append(token)
    return tokens


class DocumentStore:
    def __init__(
        self,
        path: Path | None = None,
        chunk_size: int = 700,
        chunk_overlap: int = 100,
        max_upload_bytes: int = 2_000_000,
    ):
        self.path = Path(path) if path is not None else None
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_upload_bytes = max_upload_bytes
        self._documents: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(raw, dict):
            self._documents = {
                key: value for key, value in raw.items() if isinstance(value, dict)
            }

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(f"{self.path.name}.tmp")
        temp.write_text(
            json.dumps(self._documents, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp, self.path)

    def count(self) -> int:
        with self._lock:
            return len(self._documents)

    @staticmethod
    def _public_document(document: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": document["id"],
            "title": document["title"],
            "source": document["source"],
            "created_at": document["created_at"],
            "characters": document["characters"],
            "chunk_count": len(document["chunks"]),
        }

    def add_text(self, title: str, text: str, source: str | None = None) -> dict[str, Any]:
        clean_title = (title or "").strip()
        clean_text = (text or "").strip()
        if not clean_title:
            raise DocumentError("Document title must not be empty.")
        if not clean_text:
            raise DocumentError("Document text must not be empty.")
        if len(clean_text.encode("utf-8")) > self.max_upload_bytes:
            raise DocumentError(
                f"Document text is too large. Limit is {self.max_upload_bytes} bytes."
            )

        chunks = chunk_text(clean_text, self.chunk_size, self.chunk_overlap)
        document = {
            "id": uuid.uuid4().hex[:12],
            "title": clean_title,
            "source": (source or clean_title).strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "characters": len(clean_text),
            "chunks": [{"index": index, "text": chunk} for index, chunk in enumerate(chunks)],
        }
        with self._lock:
            self._documents[document["id"]] = document
            self._save()
        return self._public_document(document)

    def add_file(self, filename: str, content: bytes) -> dict[str, Any]:
        text = extract_text(filename, content, self.max_upload_bytes)
        return self.add_text(Path(filename).stem or "document", text, filename)

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock:
            documents = sorted(
                self._documents.values(), key=lambda item: item.get("created_at", "")
            )
            return [self._public_document(document) for document in documents]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            document = self._documents.get(document_id)
            if document is None:
                return None
            return self._public_document(document)

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            if document_id not in self._documents:
                return False
            del self._documents[document_id]
            self._save()
            return True

    def search(
        self, query: str, top_k: int = 4, source: str | None = None
    ) -> list[dict[str, Any]]:
        if top_k < 1 or top_k > 20:
            raise ValueError("top_k must be between 1 and 20.")
        query_lower = (query or "").strip().lower()
        tokens = _tokenize(query_lower)
        if not tokens:
            return []

        source_filter = (source or "").strip().lower()
        results: list[dict[str, Any]] = []
        with self._lock:
            documents = list(self._documents.values())

        for document in documents:
            haystack = f"{document.get('title', '')} {document.get('source', '')}".lower()
            if source_filter and source_filter not in haystack:
                continue
            for chunk in document.get("chunks", []):
                chunk_text_value = chunk.get("text", "")
                chunk_lower = chunk_text_value.lower()
                score = 0
                for token in tokens:
                    score += min(chunk_lower.count(token), 3)
                    if token in haystack:
                        score += 2
                if len(tokens) > 1 and query_lower in chunk_lower:
                    score += 4
                if score <= 0:
                    continue
                excerpt = chunk_text_value[:240]
                if len(chunk_text_value) > 240:
                    excerpt += "..."
                results.append(
                    {
                        "document_id": document["id"],
                        "title": document["title"],
                        "source": document["source"],
                        "chunk_index": chunk.get("index", 0),
                        "score": score,
                        "text": chunk_text_value,
                        "excerpt": excerpt,
                    }
                )

        results.sort(
            key=lambda item: (
                -item["score"],
                item["title"].lower(),
                item["chunk_index"],
            )
        )
        return results[:top_k]
