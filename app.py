from __future__ import annotations

import shlex
from pathlib import Path

from chatbot import ChatBot
from llm import LLMError
from utils.documents import DocumentError

EXIT_WORDS = {"exit", "quit", "bye", "/exit"}
HELP_TEXT = """Commands:
  /upload <file>                 Upload a .txt, .md, .pdf, or .docx document
  /documents                     List uploaded documents
  /search <query>                Search uploaded documents without an LLM call
  /resume <resume> <job_file>    Analyze a resume against a job description
  /interview <role>              Get interview questions and a guide
  /help                          Show this help
  /exit                          Exit
"""


def _read_text_file(path: str) -> str:
    return Path(path).expanduser().read_text(encoding="utf-8")


def _print_sources(sources: list[dict]) -> None:
    for index, source in enumerate(sources, start=1):
        print(f"  [{index}] {source['title']} ({source['source']}, chunk {source['chunk_index']})")


def main() -> None:
    bot = ChatBot()
    bot.greet()
    if not getattr(bot.llm, "is_configured", True):
        print("Note: GEMINI_API_KEY is not set. Chat and LLM analysis will be unavailable.")
    print("Type /help for commands.")

    history: list[dict[str, str]] = []
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nChatbot: Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in EXIT_WORDS:
            print("Chatbot: Goodbye!")
            break

        try:
            if user_input == "/help":
                print(HELP_TEXT)
                continue

            if user_input.startswith("/upload "):
                parts = shlex.split(user_input)
                if len(parts) != 2:
                    print("Use: /upload <file>")
                    continue
                path = Path(parts[1]).expanduser()
                document = bot.add_document_file(path.name, path.read_bytes())
                print(
                    f"Uploaded '{document['title']}' with {document['chunk_count']} chunks "
                    f"(id: {document['id']})."
                )
                continue

            if user_input == "/documents":
                documents = bot.list_documents()
                if not documents:
                    print("No documents uploaded.")
                for document in documents:
                    print(
                        f"- {document['id']} | {document['title']} | "
                        f"{document['chunk_count']} chunks | {document['source']}"
                    )
                continue

            if user_input.startswith("/search "):
                query = user_input[len("/search ") :].strip()
                results = bot.search_documents(query)
                if not results:
                    print("No matching document content.")
                for result in results:
                    print(
                        f"- {result['title']} (chunk {result['chunk_index']}, "
                        f"score {result['score']}): {result['excerpt']}"
                    )
                continue

            if user_input.startswith("/resume "):
                parts = shlex.split(user_input)
                if len(parts) != 3:
                    print("Use: /resume <resume_file> <job_file>")
                    continue
                result = bot.analyze_resume(
                    _read_text_file(parts[1]), _read_text_file(parts[2])
                )
                print(f"\nMatch score: {result['match']['score']}%")
                print("Matched:", ", ".join(result["match"]["matched_skills"]) or "none")
                print("Missing:", ", ".join(result["match"]["missing_skills"]) or "none")
                print("\nAnalysis:")
                print(result["analysis"])
                continue

            if user_input.startswith("/interview "):
                role = user_input[len("/interview ") :].strip()
                result = bot.prepare_interview(role)
                print(f"\nInterview guide ({result['mode']}):")
                print(result["guide"])
                print("\nQuestions:")
                for number, item in enumerate(result["questions"], start=1):
                    print(f"{number}. [{item['category']}] {item['question']}")
                continue

            result = bot.chat(user_input, history=history, use_documents=True)
            print(f"Chatbot: {result['answer']}")
            if result["sources"]:
                _print_sources(result["sources"])
            history.extend(
                [
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": result["answer"]},
                ]
            )
            history = history[-20:]
        except (LLMError, DocumentError, ValueError, OSError) as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
