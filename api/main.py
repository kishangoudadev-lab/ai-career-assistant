from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from chatbot import ChatBot
from llm import LLMError, LLMNotConfiguredError
from utils.documents import DocumentError


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    use_documents: bool = True


class SourceItem(BaseModel):
    document_id: str
    title: str
    source: str
    chunk_index: int
    score: int
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)


class ResumeRequest(BaseModel):
    resume: str = Field(min_length=1, max_length=50000)
    job_description: str = Field(min_length=1, max_length=50000)


class ResumeMatch(BaseModel):
    score: int
    matched_skills: list[str]
    missing_skills: list[str]
    resume_skills: list[str]
    job_skills: list[str]
    method: str


class ResumeResponse(BaseModel):
    analysis: str
    match: ResumeMatch


class InterviewRequest(BaseModel):
    role: str = Field(min_length=1, max_length=120)
    skills: list[str] = Field(default_factory=list, max_length=8)
    count: int = Field(default=5, ge=1, le=10)


class InterviewQuestion(BaseModel):
    category: str
    question: str


class InterviewResponse(BaseModel):
    role: str
    questions: list[InterviewQuestion]
    guide: str
    tips: list[str]
    mode: str


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    resume: str | None = Field(default=None, max_length=50000)
    job_description: str | None = Field(default=None, max_length=50000)
    role: str | None = Field(default=None, max_length=120)
    skills: list[str] = Field(default_factory=list, max_length=8)
    count: int = Field(default=5, ge=1, le=10)


class AgentResponse(BaseModel):
    answer: str
    tool_used: str
    sources: list[SourceItem] = Field(default_factory=list)
    data: dict[str, Any] | None = None


class DocumentTextRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=200000)
    source: str | None = Field(default=None, max_length=255)


class DocumentInfo(BaseModel):
    id: str
    title: str
    source: str
    created_at: str
    characters: int
    chunk_count: int


class DocumentSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)
    source: str | None = Field(default=None, max_length=255)


class SearchResult(BaseModel):
    document_id: str
    title: str
    source: str
    chunk_index: int
    score: int
    excerpt: str


class DocumentSearchResponse(BaseModel):
    results: list[SearchResult]


class DeleteResponse(BaseModel):
    message: str
    id: str


class HealthResponse(BaseModel):
    status: str
    llm_configured: bool
    model: str
    documents: int


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, LLMNotConfiguredError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, LLMError):
        return HTTPException(
            status_code=502,
            detail="The language model request failed. Check the server configuration.",
        )
    if isinstance(exc, (DocumentError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail="Unexpected server error.")


def create_app(service: ChatBot | None = None) -> FastAPI:
    app = FastAPI(
        title="AI Career Assistant",
        version="1.0.0",
        description="Career chat, resume analysis, document RAG, interview prep, and tools.",
    )
    bot = service or ChatBot()
    app.state.service = bot

    @app.get("/health", response_model=HealthResponse)
    def health_check() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_configured": bool(getattr(bot.llm, "is_configured", True)),
            "model": getattr(bot.llm, "model", "unknown"),
            "documents": bot.documents.count(),
        }

    @app.get("/tools")
    def list_tools() -> dict[str, Any]:
        return {"tools": bot.tools.list_tools()}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> dict[str, Any]:
        try:
            return bot.chat(
                request.message,
                history=[item.model_dump() for item in request.history],
                use_documents=request.use_documents,
            )
        except (LLMError, DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc

    @app.post("/resume/analyze", response_model=ResumeResponse)
    def analyze_resume(request: ResumeRequest) -> dict[str, Any]:
        try:
            return bot.analyze_resume(request.resume, request.job_description)
        except (LLMError, DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc

    @app.post("/interview/prepare", response_model=InterviewResponse)
    def prepare_interview(request: InterviewRequest) -> dict[str, Any]:
        try:
            return bot.prepare_interview(request.role, request.skills, request.count)
        except (LLMError, DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc

    @app.post("/agent", response_model=AgentResponse)
    def run_agent(request: AgentRequest) -> dict[str, Any]:
        try:
            return bot.agent_respond(
                request.message,
                history=[item.model_dump() for item in request.history],
                resume=request.resume,
                job_description=request.job_description,
                role=request.role,
                skills=request.skills,
                count=request.count,
            )
        except (LLMError, DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc

    @app.post("/documents", response_model=DocumentInfo, status_code=201)
    def add_document(request: DocumentTextRequest) -> dict[str, Any]:
        try:
            return bot.add_document_text(request.title, request.text, request.source)
        except (DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc

    @app.post("/documents/upload", response_model=DocumentInfo, status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            content = await file.read(bot.settings.max_upload_bytes + 1)
            if len(content) > bot.settings.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File is too large. Limit is {bot.settings.max_upload_bytes} bytes.",
                )
            return bot.add_document_file(file.filename or "upload.txt", content)
        except HTTPException:
            raise
        except (DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc
        finally:
            await file.close()

    @app.get("/documents", response_model=list[DocumentInfo])
    def list_documents() -> list[dict[str, Any]]:
        return bot.list_documents()

    @app.post("/documents/search", response_model=DocumentSearchResponse)
    def search_documents(request: DocumentSearchRequest) -> dict[str, Any]:
        try:
            results = bot.search_documents(request.query, request.top_k, request.source)
            fields = ("document_id", "title", "source", "chunk_index", "score", "excerpt")
            return {"results": [{field: item[field] for field in fields} for item in results]}
        except (DocumentError, ValueError) as exc:
            raise _http_error(exc) from exc

    @app.delete("/documents/{document_id}", response_model=DeleteResponse)
    def delete_document(document_id: str) -> dict[str, str]:
        if not bot.delete_document(document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"message": "Document deleted.", "id": document_id}

    return app


app = create_app()





