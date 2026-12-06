"""Test fixtures. A scripted fake LLM lets the whole workflow run offline,
instantly, and without any model or API key."""

from __future__ import annotations

from collections import Counter

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.main import create_app
from app.schemas import (
    InterviewPrep,
    InterviewQuestion,
    JobRequirements,
    LearningItem,
    LearningPlan,
    ResumeProfile,
    TailoredBullets,
)

RESUME = ResumeProfile(
    name="Ravi Kumar",
    years_experience=5,
    skills=["Python", "FastAPI", "Postgres", "Redis", "Docker", "LangChain", "OpenAI"],
    achievements=[
        "Built a FastAPI ticket summariser with the OpenAI API, cutting handling time by 35%",
        "Designed PostgreSQL schemas and Redis caching for 2M requests a day",
    ],
)

JOB = JobRequirements(
    title="Generative AI Engineer",
    min_years=4,
    must_have=["Python", "FastAPI", "LangChain", "RAG", "Vector Databases", "PostgreSQL"],
    nice_to_have=["Kubernetes", "Azure", "Docker"],
    responsibilities=["Build RAG pipelines", "Ship Python services"],
)

DRAFT_BULLETS = [
    "Built a FastAPI LLM service with LangChain and the OpenAI API, cutting handling time by 35%",
    "Scaled PostgreSQL and Redis to 2M requests a day",
    "Deployed RAG pipelines on Kubernetes",  # fabricated: resume has neither
]

INTERVIEW = InterviewPrep(
    questions=[
        InterviewQuestion(
            question="How would you design a RAG pipeline?",
            why_asked="Tests the missing RAG skill",
            answer_hint="Relate it to your LangChain summariser",
        )
    ]
)

LEARNING = LearningPlan(
    items=[
        LearningItem(
            skill="rag",
            why_it_matters="Core of the role",
            first_step="Build a small RAG demo over your own notes with LangChain",
        )
    ]
)


class FakeLLM:
    """Stands in for a chat model: returns canned structured output per schema."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: Counter[str] = Counter()
        self.responses = {
            ResumeProfile: RESUME,
            JobRequirements: JOB,
            TailoredBullets: TailoredBullets(bullets=DRAFT_BULLETS),
            InterviewPrep: INTERVIEW,
            LearningPlan: LEARNING,
        }

    def with_structured_output(self, schema):
        def respond(_prompt):
            self.calls[schema.__name__] += 1
            if self.fail:
                raise RuntimeError("model unavailable")
            return self.responses[schema]

        return RunnableLambda(respond)


RESUME_TEXT = "Ravi Kumar. Backend developer with 5 years of Python and FastAPI experience. " * 2
JD_TEXT = "Generative AI Engineer. Must have Python, FastAPI, LangChain, RAG and PostgreSQL. " * 2


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(llm):
    with TestClient(create_app(llm=llm)) as test_client:
        yield test_client
