from __future__ import annotations

from typing import Any

from config import Settings
from llm import LLM, LLMNotConfiguredError
from utils.documents import DocumentStore
from utils.prompt_manager import PromptManager
from utils.tools import (
    CareerToolbox,
    ToolRegistry,
    create_interview_questions,
    interview_tips,
    match_resume_to_job,
)

MAX_MESSAGE_CHARS = 8000


class ChatBot:
    def __init__(
        self,
        llm: Any | None = None,
        document_store: DocumentStore | None = None,
        prompt_manager: PromptManager | None = None,
        settings: Settings | None = None,
    ):
        self.name = "AI Career Assistant"
        self.settings = settings or Settings.from_env()
        self.prompt_manager = prompt_manager or PromptManager()
        self.llm = llm or LLM(
            api_key=self.settings.gemini_api_key,
            model=self.settings.gemini_model,
            system_instruction=self.prompt_manager.system_prompt(),
        )
        self.documents = document_store or DocumentStore(
            path=self.settings.documents_path,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            max_upload_bytes=self.settings.max_upload_bytes,
        )
        self.toolbox = CareerToolbox()
        self.tools = ToolRegistry()
        self._register_tools()

    def _register_tools(self) -> None:
        self.tools.register(
            "chat",
            self.chat,
            "Answer a general career or technical question.",
        )
        self.tools.register(
            "document_search",
            self.answer_from_documents,
            "Retrieve uploaded document context and answer with sources.",
        )
        self.tools.register(
            "resume_analysis",
            self.analyze_resume,
            "Analyze a resume against a job description.",
        )
        self.tools.register(
            "resume_match",
            match_resume_to_job,
            "Return a deterministic resume-to-job skill match.",
        )
        self.tools.register(
            "interview_preparation",
            self.prepare_interview,
            "Create interview questions and a preparation guide.",
        )

    def greet(self) -> None:
        print("=" * 50)
        print("Welcome to the AI Career Assistant!")
        print("=" * 50)

    @staticmethod
    def _validate_message(message: str) -> str:
        clean = (message or "").strip()
        if not clean:
            raise ValueError("Message must not be empty.")
        if len(clean) > MAX_MESSAGE_CHARS:
            raise ValueError(f"Message must be {MAX_MESSAGE_CHARS} characters or less.")
        return clean

    @staticmethod
    def _normalize_history(history: list[Any] | None) -> list[dict[str, str]]:
        normalized: list[dict[str, str]] = []
        for item in history or []:
            if hasattr(item, "model_dump"):
                item = item.model_dump()
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                normalized.append({"role": role, "content": content[:1500]})
        return normalized[-20:]

    def _build_chat_prompt(
        self, message: str, history: list[Any] | None = None
    ) -> str:
        normalized = self._normalize_history(history)
        if not normalized:
            return message
        lines = [f"{item['role'].title()}: {item['content']}" for item in normalized[-8:]]
        return "Conversation so far:\n" + "\n".join(lines) + f"\n\nUser: {message}\nAssistant:"

    def chat(
        self,
        message: str,
        history: list[Any] | None = None,
        use_documents: bool = True,
    ) -> dict[str, Any]:
        clean = self._validate_message(message)
        if use_documents and self.documents.count() > 0:
            rag = self.answer_from_documents(clean)
            if rag["sources"]:
                return rag
        answer = self.llm.generate(self._build_chat_prompt(clean, history))
        return {"answer": answer, "sources": []}

    def respond(self, user_input: str) -> str:
        return self.chat(user_input, use_documents=False)["answer"]

    def answer_from_documents(
        self, question: str, top_k: int | None = None
    ) -> dict[str, Any]:
        clean = self._validate_message(question)
        results = self.documents.search(
            clean, top_k=top_k or self.settings.max_context_chunks
        )
        if not results:
            return {
                "answer": "I could not find matching content in the uploaded documents.",
                "sources": [],
            }

        context_lines = []
        for index, result in enumerate(results, start=1):
            context_lines.append(
                f"[{index}] {result['title']} (source: {result['source']}, "
                f"chunk {result['chunk_index']}):\n{result['text'][:2000]}"
            )
        prompt = self.prompt_manager.format_prompt(
            "rag_answer.txt",
            question=clean,
            context="\n\n".join(context_lines),
        )
        answer = self.llm.generate(prompt)
        sources = [
            {
                "document_id": result["document_id"],
                "title": result["title"],
                "source": result["source"],
                "chunk_index": result["chunk_index"],
                "score": result["score"],
                "excerpt": result["excerpt"],
            }
            for result in results
        ]
        return {"answer": answer, "sources": sources}

    def analyze_resume(self, resume: str, job_description: str) -> dict[str, Any]:
        clean_resume = (resume or "").strip()
        clean_job = (job_description or "").strip()
        if not clean_resume:
            raise ValueError("Resume text must not be empty.")
        if not clean_job:
            raise ValueError("Job description must not be empty.")

        match = match_resume_to_job(clean_resume, clean_job)
        prompt = self.prompt_manager.format_prompt(
            "resume_analysis.txt",
            resume=clean_resume,
            job_description=clean_job,
        )
        analysis = self.llm.generate(prompt)
        return {"analysis": analysis, "match": match}

    def prepare_interview(
        self, role: str, skills: list[str] | None = None, count: int = 5
    ) -> dict[str, Any]:
        clean_role = (role or "").strip()
        if not clean_role:
            raise ValueError("Role must not be empty.")
        if len(clean_role) > 120:
            raise ValueError("Role must be 120 characters or less.")

        clean_skills = []
        for skill in skills or []:
            value = str(skill).strip()
            if value and value not in clean_skills:
                clean_skills.append(value[:60])
        clean_skills = clean_skills[:8]

        questions = create_interview_questions(clean_role, clean_skills, count)
        if getattr(self.llm, "is_configured", True):
            prompt = self.prompt_manager.format_prompt(
                "interview_questions.txt",
                role=clean_role,
                skills=", ".join(clean_skills) or "not provided",
                count=count,
            )
            guide = self.llm.generate(prompt)
            mode = "llm"
        else:
            guide = (
                "GEMINI_API_KEY is not set. Use the questions below and answer "
                "each one with a concrete example and a measurable result."
            )
            mode = "rules"

        return {
            "role": clean_role,
            "questions": questions,
            "guide": guide,
            "tips": interview_tips(),
            "mode": mode,
        }

    def agent_respond(
        self,
        message: str,
        history: list[Any] | None = None,
        resume: str | None = None,
        job_description: str | None = None,
        role: str | None = None,
        skills: list[str] | None = None,
        count: int = 5,
    ) -> dict[str, Any]:
        clean = self._validate_message(message)
        lower = clean.lower()

        if resume and job_description and any(
            word in lower for word in ("resume", "cv", "job description", "match")
        ):
            result = self.tools.run(
                "resume_analysis", resume=resume, job_description=job_description
            )
            return {
                "answer": result["analysis"],
                "tool_used": "resume_analysis",
                "sources": [],
                "data": result["match"],
            }

        if any(word in lower for word in ("interview", "mock interview", "prepare me for")):
            result = self.tools.run(
                "interview_preparation",
                role=role or "Software Engineer",
                skills=skills or [],
                count=count,
            )
            return {
                "answer": result["guide"],
                "tool_used": "interview_preparation",
                "sources": [],
                "data": {
                    "role": result["role"],
                    "questions": result["questions"],
                    "tips": result["tips"],
                    "mode": result["mode"],
                },
            }

        has_document_intent = any(
            word in lower
            for word in ("document", "uploaded", "my notes", "my files", "search my", "in my resume")
        )
        if has_document_intent or (self.documents.count() > 0 and "resume" in lower):
            result = self.tools.run("document_search", question=clean)
            return {
                "answer": result["answer"],
                "tool_used": "document_search",
                "sources": result["sources"],
                "data": None,
            }

        result = self.tools.run(
            "chat",
            message=clean,
            history=history or [],
            use_documents=bool(self.documents.count()),
        )
        return {
            "answer": result["answer"],
            "tool_used": "chat",
            "sources": result["sources"],
            "data": None,
        }

    def add_document_text(
        self, title: str, text: str, source: str | None = None
    ) -> dict[str, Any]:
        return self.documents.add_text(title, text, source=source)

    def add_document_file(self, filename: str, content: bytes) -> dict[str, Any]:
        return self.documents.add_file(filename, content)

    def list_documents(self) -> list[dict[str, Any]]:
        return self.documents.list_documents()

    def search_documents(
        self, query: str, top_k: int = 4, source: str | None = None
    ) -> list[dict[str, Any]]:
        return self.documents.search(query, top_k=top_k, source=source)

    def delete_document(self, document_id: str) -> bool:
        return self.documents.delete_document(document_id)
