from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from api.main import create_app
from chatbot import ChatBot
from llm import LLMError
from tests.fakes import FakeLLM
from utils.documents import DocumentStore


class ApiTests(unittest.TestCase):
    def make_client(
        self, llm: FakeLLM | None = None
    ) -> tuple[TestClient, ChatBot, FakeLLM]:
        fake = llm or FakeLLM(responses=["API answer"])
        service = ChatBot(
            llm=fake,
            document_store=DocumentStore(path=None, chunk_size=200, chunk_overlap=20),
        )
        return TestClient(create_app(service)), service, fake

    def test_health_and_tools(self) -> None:
        client, _, _ = self.make_client()
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertTrue(health.json()["llm_configured"])
        self.assertEqual(health.json()["model"], "fake-model")

        tools = client.get("/tools")
        self.assertEqual(tools.status_code, 200)
        names = {item["name"] for item in tools.json()["tools"]}
        self.assertEqual(
            names,
            {"chat", "document_search", "interview_preparation", "resume_analysis", "resume_match"},
        )

    def test_chat_and_input_validation(self) -> None:
        client, _, fake = self.make_client()
        response = client.post(
            "/chat",
            json={
                "message": "How do I prepare?",
                "history": [{"role": "user", "content": "I am a junior developer."}],
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "API answer")
        self.assertIn("I am a junior developer.", fake.calls[0])

        empty = client.post("/chat", json={"message": ""})
        self.assertEqual(empty.status_code, 422)

    def test_document_add_search_upload_list_delete(self) -> None:
        client, _, _ = self.make_client()
        created = client.post(
            "/documents",
            json={"title": "Resume", "text": "Python FastAPI REST API experience."},
        )
        self.assertEqual(created.status_code, 201)
        document_id = created.json()["id"]

        listed = client.get("/documents")
        self.assertEqual(len(listed.json()), 1)

        search = client.post("/documents/search", json={"query": "FastAPI"})
        self.assertEqual(search.status_code, 200)
        self.assertEqual(search.json()["results"][0]["title"], "Resume")

        upload = client.post(
            "/documents/upload",
            files={"file": ("notes.txt", b"Python Docker deployment notes", "text/plain")},
        )
        self.assertEqual(upload.status_code, 201)
        self.assertEqual(upload.json()["title"], "notes")

        deleted = client.delete(f"/documents/{document_id}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(client.delete("/documents/missing").status_code, 404)
        self.assertEqual(len(client.get("/documents").json()), 1)

        bad_upload = client.post(
            "/documents/upload",
            files={"file": ("bad.exe", b"binary", "application/octet-stream")},
        )
        self.assertEqual(bad_upload.status_code, 400)

    def test_resume_interview_and_agent_endpoints(self) -> None:
        client, _, _ = self.make_client(
            FakeLLM(responses=["Resume analysis.", "Interview guide.", "Agent chat."])
        )

        resume = client.post(
            "/resume/analyze",
            json={
                "resume": "Python FastAPI engineer.",
                "job_description": "Python FastAPI Docker engineer.",
            },
        )
        self.assertEqual(resume.status_code, 200)
        self.assertEqual(resume.json()["match"]["missing_skills"], ["Docker"])

        interview = client.post(
            "/interview/prepare",
            json={"role": "Backend Engineer", "skills": ["Python"], "count": 2},
        )
        self.assertEqual(interview.status_code, 200)
        self.assertEqual(len(interview.json()["questions"]), 2)

        agent = client.post(
            "/agent",
            json={"message": "Help me prepare for an interview", "role": "SDET", "count": 2},
        )
        self.assertEqual(agent.status_code, 200)
        self.assertEqual(agent.json()["tool_used"], "interview_preparation")

        agent_chat = client.post("/agent", json={"message": "Give me a career plan"})
        self.assertEqual(agent_chat.status_code, 200)
        self.assertEqual(agent_chat.json()["tool_used"], "chat")

    def test_missing_llm_returns_503_for_llm_routes(self) -> None:
        client, _, _ = self.make_client(FakeLLM(configured=False))

        chat = client.post("/chat", json={"message": "Hello"})
        self.assertEqual(chat.status_code, 503)
        self.assertIn("GEMINI_API_KEY", chat.json()["detail"])

        resume = client.post(
            "/resume/analyze", json={"resume": "Python", "job_description": "Python"}
        )
        self.assertEqual(resume.status_code, 503)

        interview = client.post(
            "/interview/prepare", json={"role": "QA Engineer", "count": 2}
        )
        self.assertEqual(interview.status_code, 200)
        self.assertEqual(interview.json()["mode"], "rules")

        client.post("/documents", json={"title": "Notes", "text": "FastAPI test notes."})
        search = client.post("/documents/search", json={"query": "FastAPI"})
        self.assertEqual(search.status_code, 200)
        self.assertTrue(search.json()["results"])

    def test_llm_failure_returns_502_and_bad_input_returns_400(self) -> None:
        client, _, _ = self.make_client(FakeLLM(error=LLMError("boom")))
        failed = client.post("/chat", json={"message": "Hello", "use_documents": False})
        self.assertEqual(failed.status_code, 502)

        whitespace_doc = client.post("/documents", json={"title": " ", "text": "text"})
        self.assertEqual(whitespace_doc.status_code, 400)

        invalid_search = client.post("/documents/search", json={"query": "x", "top_k": 0})
        self.assertEqual(invalid_search.status_code, 422)
