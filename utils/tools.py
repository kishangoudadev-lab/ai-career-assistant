from __future__ import annotations

import re
from typing import Any, Callable

SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "AI": ("ai", "artificial intelligence", "genai", "llm"),
    "AWS": ("aws", "amazon web services"),
    "CI/CD": ("ci/cd", "continuous integration", "continuous delivery"),
    "Docker": ("docker",),
    "FastAPI": ("fastapi", "fast api"),
    "Java": ("java",),
    "JavaScript": ("javascript", "js", "typescript", "node.js"),
    "Kubernetes": ("kubernetes", "k8s"),
    "MySQL": ("mysql",),
    "PostgreSQL": ("postgresql", "postgres"),
    "Python": ("python",),
    "REST APIs": ("rest api", "rest apis", "restful api", "restful apis"),
    "React": ("react", "react.js"),
    "SQL": ("sql",),
    "Spring Boot": ("spring boot", "springboot"),
    "Testing": ("pytest", "unit test", "unit tests", "automation test", "selenium", "playwright"),
}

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
    "looking",
    "need",
    "not",
    "our",
    "that",
    "the",
    "this",
    "with",
    "work",
    "you",
    "your",
}


def _contains_phrase(text: str, phrase: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(phrase.lower())}(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def extract_skills(text: str) -> list[str]:
    found = []
    for skill, aliases in SKILL_ALIASES.items():
        if any(_contains_phrase(text, alias) for alias in aliases):
            found.append(skill)
    return sorted(found)


def _fallback_keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word for word in words if len(word) >= 4 and word not in STOPWORDS}


def match_resume_to_job(resume: str, job_description: str) -> dict[str, Any]:
    resume = (resume or "").strip()
    job_description = (job_description or "").strip()
    if not resume:
        raise ValueError("Resume text must not be empty.")
    if not job_description:
        raise ValueError("Job description must not be empty.")

    resume_skills = extract_skills(resume)
    job_skills = extract_skills(job_description)
    method = "skills"

    if job_skills:
        matched = sorted(set(job_skills) & set(resume_skills))
        missing = sorted(set(job_skills) - set(resume_skills))
    else:
        method = "keywords"
        resume_words = _fallback_keywords(resume)
        job_words = _fallback_keywords(job_description)
        matched = sorted(job_words & resume_words)[:12]
        missing = sorted(job_words - resume_words)[:12]

    total = len(matched) + len(missing)
    score = round(100 * len(matched) / total) if total else 0
    return {
        "score": score,
        "matched_skills": matched,
        "missing_skills": missing,
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "method": method,
    }


def create_interview_questions(
    role: str, skills: list[str] | None = None, count: int = 5
) -> list[dict[str, str]]:
    clean_role = (role or "").strip() or "Software Engineer"
    if count < 1 or count > 10:
        raise ValueError("count must be between 1 and 10.")

    clean_skills = [skill.strip() for skill in (skills or []) if skill and skill.strip()]
    pool: list[dict[str, str]] = []
    for skill in clean_skills[:5]:
        pool.append(
            {
                "category": "technical",
                "question": f"Explain a {skill} problem you solved and the trade-offs you chose.",
            }
        )

    pool.extend(
        [
            {
                "category": "role",
                "question": f"Walk through a project that shows you can succeed as a {clean_role}.",
            },
            {
                "category": "system design",
                "question": f"How would you design a reliable system for a common {clean_role} task?",
            },
            {
                "category": "debugging",
                "question": "How do you debug a failure that appears only in production?",
            },
            {
                "category": "testing",
                "question": "How do you decide what to test and where to place each test?",
            },
            {
                "category": "behavioral",
                "question": "Tell me about a time you missed a deadline. What did you change?",
            },
            {
                "category": "behavioral",
                "question": "Describe a disagreement with a teammate and how you resolved it.",
            },
            {
                "category": "career",
                "question": "What would you aim to deliver in your first 90 days in this role?",
            },
        ]
    )
    return pool[:count]


def interview_tips() -> list[str]:
    return [
        "Use STAR for behavioral answers: situation, task, action, result.",
        "Quantify results with time, cost, reliability, or user impact.",
        "Clarify requirements before you design or code.",
        "State your trade-offs and the reason for each choice.",
        "Admit gaps and explain how you would learn or verify the answer.",
    ]


class CareerToolbox:
    match_resume_to_job = staticmethod(match_resume_to_job)
    create_interview_questions = staticmethod(create_interview_questions)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    def register(self, name: str, func: Callable[..., Any], description: str) -> None:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Tool name must not be empty.")
        self._tools[clean_name] = {"func": func, "description": description.strip()}

    def run(self, name: str, **kwargs: Any) -> Any:
        if name not in self._tools:
            available = ", ".join(sorted(self._tools))
            raise ValueError(f"Unknown tool '{name}'. Available tools: {available}.")
        return self._tools[name]["func"](**kwargs)

    def list_tools(self) -> list[dict[str, str]]:
        return [
            {"name": name, "description": data["description"]}
            for name, data in sorted(self._tools.items())
        ]
