# AI Career Assistant

An AI career assistant built with FastAPI, Google Gemini, document retrieval, and a tool router.

## Features

- Career and technical chat with optional conversation history.
- Resume and job-description analysis with a deterministic skill match plus Gemini feedback.
- Document upload and lexical RAG over `.txt`, `.md`, `.pdf`, and `.docx` files.
- Interview preparation with structured questions, tips, and a Gemini guide.
- Agent endpoint that routes requests to registered tools.
- CLI chat with document, resume, and interview commands.
- JSON-backed document storage. Data survives process restarts.

## Architecture

```text
CLI (app.py) or FastAPI (api/main.py)
  -> ChatBot
     -> LLM client -> Google Gemini API
     -> DocumentStore -> local JSON + lexical retrieval
     -> ToolRegistry -> chat, resume, interview, and document tools
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` or the shell. Without a key, the app starts, document upload and search work, interview questions use the rule-based fallback, and LLM routes return HTTP 503 with a clear message.

Environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | none | Gemini API key |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Gemini model ID |
| `DOCUMENTS_PATH` | `data/documents.json` | Document store path; use `memory` to disable persistence |
| `MAX_UPLOAD_BYTES` | `2000000` | Upload and document size limit |

## Run the API

```bash
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API docs.

### Main endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service, model, and document status |
| `GET` | `/tools` | List registered agent tools |
| `POST` | `/chat` | Career chat with optional history and RAG |
| `POST` | `/resume/analyze` | Analyze a resume against a job description |
| `POST` | `/interview/prepare` | Build an interview kit |
| `POST` | `/agent` | Route a request through the tool registry |
| `POST` | `/documents` | Add text as a document |
| `POST` | `/documents/upload` | Upload a file |
| `GET` | `/documents` | List documents |
| `POST` | `/documents/search` | Search document chunks |
| `DELETE` | `/documents/{id}` | Delete a document |

Examples:

```bash
curl -sS http://127.0.0.1:8000/health

curl -sS -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"How do I prepare for a backend interview?"}'

curl -sS -X POST http://127.0.0.1:8000/resume/analyze \
  -H 'Content-Type: application/json' \
  -d '{"resume":"Python and FastAPI engineer.","job_description":"Python, FastAPI, Docker, and SQL."}'

curl -sS -X POST http://127.0.0.1:8000/documents/upload \
  -F 'file=@resume.txt'

curl -sS -X POST http://127.0.0.1:8000/documents/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"FastAPI experience"}'
```

## Run the CLI

```bash
python app.py
```

CLI commands:

```text
/upload <file>
/documents
/search <query>
/resume <resume_file> <job_file>
/interview <role>
/help
/exit
```

## Run the tests

```bash
python -m unittest discover -s tests -t . -v
```

The tests inject a fake LLM. They do not call Gemini or need an API key.

## Project layout

```text
api/main.py                 FastAPI routes and response models
app.py                      Interactive CLI
chatbot.py                  Chat, RAG, resume, interview, and agent routing
config.py                   Environment settings
llm.py                      Gemini client wrapper and errors
prompts/                    Prompt templates
utils/documents.py          File extraction, chunking, store, and search
utils/prompt_manager.py     Prompt loader
utils/tools.py              Skill matching, interview questions, tool registry
tests/                      Unit and API tests
```

## Current limits

- Retrieval uses lexical term matching, not embeddings or a vector database.
- The document store is a local JSON file and does not support multi-process locking.
- The agent router uses intent rules, not LLM function calling.
- PDF and DOCX extraction need `pypdf` and `python-docx` from `requirements.txt`.
