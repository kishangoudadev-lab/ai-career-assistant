# AI Career Assistant

An AI-powered career assistant built from scratch while learning and applying AI engineering concepts.

## Current Goal

Build a production-style GenAI application that can eventually:

- Answer career and technical questions
- Analyze resumes and job descriptions
- Use RAG over uploaded documents
- Use tools through AI agent capabilities
- Provide interview and job-preparation assistance

---

# Project Architecture

Current architecture:

```text
User
  ↓
app.py
  ↓
ChatBot
  ↓
LLM Client
  ↓
Google Gemini API
  ↓
AI Response