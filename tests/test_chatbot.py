from __future__ import annotations

import unittest

from chatbot import ChatBot
from llm import LLMError
from tests.fakes import FakeLLM
from utils.documents import DocumentStore


class ChatBotTests(unittest.TestCase):
    def make_bot(self, llm: FakeLLM | None = None) -> tuple[ChatBot, FakeLLM, DocumentStore]:
        fake = llm or FakeLLM(responses=["fake answer"])
        store = DocumentStore(path=None, chunk_size=200, chunk_overlap=20)
        return ChatBot(llm=fake, document_store=store), fake, store

    def test_chat_includes_history_and_uses_general_prompt(self) -> None:
        bot, fake, _ = self.make_bot(FakeLLM(responses=["general answer"]))
        result = bot.chat(
            "How should I prepare?",
            history=[
                {"role": "user", "content": "I have one year of backend experience."},
                {"role": "assistant", "content": "Focus on APIs and testing."},
            ],
            use_documents=False,
        )

        self.assertEqual(result, {"answer": "general answer", "sources": []})
        self.assertIn("User: I have one year", fake.calls[0])
        self.assertIn("Assistant: Focus on APIs", fake.calls[0])
        self.assertIn("How should I prepare?", fake.calls[0])

    def test_chat_uses_retrieved_documents_when_relevant(self) -> None:
        bot, fake, store = self.make_bot(FakeLLM(responses=["Use Python and FastAPI [1]."]))
        store.add_text(
            "Backend Resume",
            "Python FastAPI backend engineer with REST API experience.",
            source="resume.txt",
        )

        result = bot.chat("What backend skills are in my resume?", use_documents=True)

        self.assertEqual(result["answer"], "Use Python and FastAPI [1].")
        self.assertEqual(result["sources"][0]["title"], "Backend Resume")
        self.assertIn("[1] Backend Resume", fake.calls[0])
        self.assertIn("source: resume.txt", fake.calls[0])

    def test_answer_from_documents_returns_no_match_without_llm_call(self) -> None:
        bot, fake, _ = self.make_bot()
        result = bot.answer_from_documents("quantum banana deployment")
        self.assertIn("could not find", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(fake.calls, [])

    def test_resume_analysis_returns_match_and_llm_analysis(self) -> None:
        bot, fake, _ = self.make_bot(FakeLLM(responses=["Strong backend fit."]))
        result = bot.analyze_resume(
            "Python FastAPI engineer with REST API experience.",
            "Python FastAPI Docker engineer.",
        )

        self.assertEqual(result["analysis"], "Strong backend fit.")
        self.assertEqual(result["match"]["matched_skills"], ["FastAPI", "Python"])
        self.assertEqual(result["match"]["missing_skills"], ["Docker"])
        self.assertEqual(result["match"]["score"], 67)
        self.assertIn("Job Description:", fake.calls[0])

    def test_prepare_interview_uses_llm_or_rules_fallback(self) -> None:
        bot, fake, _ = self.make_bot(FakeLLM(responses=["Tailored interview guide."]))
        result = bot.prepare_interview("Backend Engineer", ["Python", "FastAPI"], 3)
        self.assertEqual(result["mode"], "llm")
        self.assertEqual(result["guide"], "Tailored interview guide.")
        self.assertEqual(len(result["questions"]), 3)
        self.assertIn("Python", result["questions"][0]["question"])
        self.assertTrue(result["tips"])

        fallback_bot, fallback_fake, _ = self.make_bot(FakeLLM(configured=False))
        fallback = fallback_bot.prepare_interview("QA Engineer", [], 2)
        self.assertEqual(fallback["mode"], "rules")
        self.assertEqual(fallback_fake.calls, [])
        self.assertIn("GEMINI_API_KEY", fallback["guide"])

    def test_agent_routes_to_registered_tools(self) -> None:
        bot, _, store = self.make_bot(FakeLLM(responses=["resume analysis", "general"]))

        resume_result = bot.agent_respond(
            "Analyze my resume for this job description",
            resume="Python FastAPI",
            job_description="Python FastAPI Docker",
        )
        self.assertEqual(resume_result["tool_used"], "resume_analysis")
        self.assertEqual(resume_result["data"]["missing_skills"], ["Docker"])

        interview_result = bot.agent_respond(
            "Help me prepare for an interview", role="SDET", skills=["Python"], count=2
        )
        self.assertEqual(interview_result["tool_used"], "interview_preparation")
        self.assertEqual(len(interview_result["data"]["questions"]), 2)

        store.add_text("Project Notes", "FastAPI service with Python tests.")
        document_result = bot.agent_respond("Search my uploaded document for FastAPI")
        self.assertEqual(document_result["tool_used"], "document_search")
        self.assertTrue(document_result["sources"])

        chat_result = bot.agent_respond("Give me one career goal for this year")
        self.assertEqual(chat_result["tool_used"], "chat")
        self.assertEqual(chat_result["answer"], "general")

    def test_validation_and_tool_errors(self) -> None:
        bot, _, _ = self.make_bot()
        with self.assertRaises(ValueError):
            bot.chat("   ")
        with self.assertRaises(ValueError):
            bot.analyze_resume("", "job")
        with self.assertRaises(ValueError):
            bot.prepare_interview("", count=3)
        with self.assertRaises(ValueError):
            bot.prepare_interview("Engineer", count=20)
        with self.assertRaises(ValueError):
            bot.tools.run("missing_tool")
        self.assertEqual(bot.respond("hello"), "fake answer")

        failing_bot, _, _ = self.make_bot(FakeLLM(error=LLMError("boom")))
        with self.assertRaises(LLMError):
            failing_bot.chat("hello", use_documents=False)
