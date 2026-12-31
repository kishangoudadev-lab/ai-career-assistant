from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from utils.documents import DocumentError, DocumentStore, chunk_text, extract_text


class DocumentTests(unittest.TestCase):
    def test_chunk_text_creates_bounded_overlapping_chunks(self) -> None:
        text = "Alpha beta gamma. " * 30
        chunks = chunk_text(text, chunk_size=80, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 80 for chunk in chunks))
        self.assertTrue(all(chunk.strip() for chunk in chunks))
        self.assertEqual(chunk_text("short", 80, 20), ["short"])
        self.assertEqual(chunk_text("   "), [])

        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=20, overlap=20)

    def test_extract_text_handles_text_and_rejects_bad_input(self) -> None:
        self.assertEqual(extract_text("notes.txt", b"hello world"), "hello world")
        self.assertEqual(extract_text("notes.md", b"# Title"), "# Title")

        with self.assertRaises(DocumentError):
            extract_text("notes.exe", b"binary")
        with self.assertRaises(DocumentError):
            extract_text("empty.txt", b"   ")
        with self.assertRaises(DocumentError):
            extract_text("big.txt", b"123456", max_bytes=5)

    def test_store_persists_and_search_ranks_relevant_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "documents.json"
            store = DocumentStore(path=path, chunk_size=120, chunk_overlap=20)
            resume = store.add_text(
                "Backend Resume",
                "Python FastAPI REST APIs MySQL. Built backend APIs with FastAPI and SQL.",
                source="resume.txt",
            )
            store.add_text(
                "Deployment Notes",
                "Docker and Kubernetes deployment notes for the platform.",
                source="notes.md",
            )

            self.assertEqual(store.count(), 2)
            results = store.search("FastAPI REST APIs")
            self.assertTrue(results)
            self.assertEqual(results[0]["document_id"], resume["id"])
            self.assertEqual(results[0]["source"], "resume.txt")
            self.assertLessEqual(len(results[0]["excerpt"]), 243)

            reloaded = DocumentStore(path=path, chunk_size=120, chunk_overlap=20)
            self.assertEqual(reloaded.count(), 2)
            self.assertTrue(reloaded.delete_document(resume["id"]))
            self.assertFalse(reloaded.delete_document("missing"))
            self.assertEqual(reloaded.count(), 1)

    def test_add_file_and_validation(self) -> None:
        store = DocumentStore(path=None)
        document = store.add_file("skills.md", b"Python\nFastAPI\nDocker")
        self.assertEqual(document["title"], "skills")
        self.assertEqual(document["source"], "skills.md")
        self.assertEqual(document["chunk_count"], 1)

        with self.assertRaises(DocumentError):
            store.add_file("bad.exe", b"x")
        with self.assertRaises(DocumentError):
            store.add_file("empty.txt", b"   ")
        with self.assertRaises(DocumentError):
            store.add_text("", "text")
        with self.assertRaises(DocumentError):
            DocumentStore(path=None, max_upload_bytes=4).add_file("big.txt", b"12345")
