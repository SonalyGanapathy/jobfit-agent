"""Deterministic skill matching, scoring and the hallucination guardrail.

The LLM extracts skills; everything here is plain Python, so the score is
reproducible, explainable and unit-tested.
"""

from __future__ import annotations

import re

from app.schemas import JobRequirements, MatchScore, RejectedBullet, ResumeProfile

# Map common variants to one canonical name.
ALIASES: dict[str, str] = {
    "postgres": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "gen ai": "generative ai",
    "genai": "generative ai",
    "llms": "llm",
    "large language models": "llm",
    "large language model": "llm",
    "retrieval augmented generation": "rag",
    "retrieval-augmented generation": "rag",
    "ms azure": "azure",
    "microsoft azure": "azure",
    "aws cloud": "aws",
    "amazon web services": "aws",
    "gcp": "google cloud",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "python3": "python",
    "fast api": "fastapi",
    "rest api": "rest apis",
    "restful apis": "rest apis",
    "restful api": "rest apis",
    "ci/cd": "ci-cd",
    "ci cd": "ci-cd",
    "cicd": "ci-cd",
    "github actions": "ci-cd",
    "azure devops": "ci-cd",
    "openai": "openai api",
    "gpt-4": "openai api",
    "gpt-4o": "openai api",
    "vector db": "vector databases",
    "vector database": "vector databases",
    "pgvector": "vector databases",
    "pinecone": "vector databases",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "unit testing": "pytest",
}

# Weights for the overall score.
W_MUST, W_NICE, W_EXP = 0.70, 0.20, 0.10


def normalize(skill: str) -> str:
    s = re.sub(r"\s+", " ", skill.strip().lower())
    s = s.strip(" .,;:")
    return ALIASES.get(s, s)


def normalize_all(skills: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for skill in skills:
        if n := normalize(skill):
            seen[n] = None
    return list(seen)


def _coverage(required: list[str], have: set[str]) -> tuple[float, list[str], list[str]]:
    if not required:
        return 1.0, [], []
    matched = [s for s in required if s in have]
    missing = [s for s in required if s not in have]
    return len(matched) / len(required), matched, missing


def score_match(resume: ResumeProfile, job: JobRequirements) -> MatchScore:
    have = set(normalize_all(resume.skills))
    must = normalize_all(job.must_have)
    nice = [s for s in normalize_all(job.nice_to_have) if s not in must]

    must_cov, must_matched, must_missing = _coverage(must, have)
    nice_cov, nice_matched, nice_missing = _coverage(nice, have)

    exp_fit = 1.0 if job.min_years <= 0 else min(resume.years_experience / job.min_years, 1.0)

    score = round(100 * (W_MUST * must_cov + W_NICE * nice_cov + W_EXP * exp_fit))
    return MatchScore(
        score=score,
        must_have_coverage=round(must_cov, 2),
        nice_to_have_coverage=round(nice_cov, 2),
        experience_fit=round(exp_fit, 2),
        matched=must_matched + nice_matched,
        missing_must_have=must_missing,
        missing_nice_to_have=nice_missing,
    )


def _mentions(text: str, skill: str) -> bool:
    """Whole-word, case-insensitive match of a skill or any of its aliases."""
    variants = {skill} | {alias for alias, canon in ALIASES.items() if canon == skill}
    lowered = text.lower()
    return any(re.search(rf"(?<![\w-]){re.escape(v)}(?![\w-])", lowered) for v in variants if v)


def guard_bullets(
    bullets: list[str], resume: ResumeProfile, job: JobRequirements
) -> tuple[list[str], list[RejectedBullet]]:
    """Drop tailored bullets that claim a job skill the resume doesn't show.

    LLMs rewriting a resume "for the job" love to slip in the job's keywords.
    That is fabrication, so any bullet mentioning a job skill that is absent
    from the resume is rejected with a reason.
    """
    have = set(normalize_all(resume.skills))
    job_only = [s for s in normalize_all(job.must_have + job.nice_to_have) if s not in have]

    kept: list[str] = []
    rejected: list[RejectedBullet] = []
    for bullet in bullets:
        invented = [s for s in job_only if _mentions(bullet, s)]
        if invented:
            rejected.append(
                RejectedBullet(
                    bullet=bullet,
                    reason=f"Claims skills not found in the resume: {', '.join(invented)}",
                )
            )
        else:
            kept.append(bullet)
    return kept, rejected
