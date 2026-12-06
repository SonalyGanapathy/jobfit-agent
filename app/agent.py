"""JobFit multi-agent workflow, built with LangGraph.

    START ─┬─> resume_analyst ─┐
           └─> job_analyst ────┴─> scorer ─┬─> resume_writer ─> guardrail ─┐
                                            ├─> interview_coach ───────────┼─> finalize ─> END
                                            └─> learning_advisor ──────────┘

- The two analysts run in parallel and extract structured facts.
- The scorer is deterministic Python (no LLM), so scores are reproducible.
- Three specialist agents then run in parallel on the match result.
- The guardrail removes tailored bullets that invent skills.
- Every node is timed, so the response includes a per-step trace.
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from app.schemas import (
    InterviewPrep,
    JobRequirements,
    LearningPlan,
    MatchScore,
    RejectedBullet,
    ResumeProfile,
    TailoredBullets,
)
from app.skills import guard_bullets, score_match


class FitState(TypedDict, total=False):
    resume_text: str
    job_description: str
    resume: ResumeProfile
    job: JobRequirements
    match: MatchScore
    draft_bullets: list[str]
    tailored_bullets: list[str]
    rejected_bullets: list[RejectedBullet]
    interview: InterviewPrep
    learning: LearningPlan
    trace: Annotated[list[dict], operator.add]


# ---------- Prompts ----------

RESUME_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a precise resume analyst. Extract only what the resume states. "
            "List every technical skill, tool, framework and cloud service mentioned anywhere. "
            "Copy experience bullets as written. Never invent anything.",
        ),
        ("human", "Resume:\n{resume_text}"),
    ]
)

JOB_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a technical recruiter. Split the job description's technical skills into "
            "must-have (required) and nice-to-have (preferred, bonus, plus). Use short skill names "
            "like 'Python', 'FastAPI', 'Kubernetes'. Don't list soft skills.",
        ),
        ("human", "Job description:\n{job_description}"),
    ]
)

WRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a resume writer. Rewrite the candidate's bullets to target this job: "
            "lead with outcomes, use the job's wording where it is TRUE for the candidate, "
            "keep every number. "
            "NEVER add a skill, tool or claim that is not in the original bullets or skills list. "
            "Return 4-6 bullets.",
        ),
        (
            "human",
            "Job: {title}\nJob responsibilities: {responsibilities}\n\n"
            "Candidate skills: {skills}\nOriginal bullets:\n{bullets}",
        ),
    ]
)

INTERVIEW_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an interview coach. Write 5 likely technical interview questions for "
            "this job. Focus on the candidate's matched skills to show depth, and include at "
            "least one question probing each of their top missing skills. Hints must use "
            "only the candidate's real experience.",
        ),
        (
            "human",
            "Job: {title}\nMatched skills: {matched}\nMissing skills: {missing}\n"
            "Candidate achievements:\n{bullets}",
        ),
    ]
)

LEARNING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a career mentor. For each missing skill (most important first, at most 5), "
            "explain why it matters for this job and give one concrete first step the "
            "candidate can do this week, building on what they already know.",
        ),
        ("human", "Job: {title}\nMissing skills: {missing}\nCandidate already knows: {skills}"),
    ]
)


def _bullets(resume: ResumeProfile) -> str:
    return "\n".join(f"- {b}" for b in resume.achievements) or "(none listed)"


def _timed(name: str, fn: Callable[[FitState], dict]) -> Callable[[FitState], dict]:
    def wrapper(state: FitState) -> dict:
        start = time.perf_counter()
        update = fn(state)
        ms = int((time.perf_counter() - start) * 1000)
        return {**update, "trace": [{"node": name, "ms": ms}]}

    return wrapper


def build_agent(llm: BaseChatModel):
    resume_analyst = RESUME_PROMPT | llm.with_structured_output(ResumeProfile)
    job_analyst = JOB_PROMPT | llm.with_structured_output(JobRequirements)
    writer = WRITER_PROMPT | llm.with_structured_output(TailoredBullets)
    coach = INTERVIEW_PROMPT | llm.with_structured_output(InterviewPrep)
    advisor = LEARNING_PROMPT | llm.with_structured_output(LearningPlan)

    def analyse_resume(state: FitState) -> dict:
        return {"resume": resume_analyst.invoke({"resume_text": state["resume_text"]})}

    def analyse_job(state: FitState) -> dict:
        return {"job": job_analyst.invoke({"job_description": state["job_description"]})}

    def score(state: FitState) -> dict:
        return {"match": score_match(state["resume"], state["job"])}

    def write_bullets(state: FitState) -> dict:
        resume, job = state["resume"], state["job"]
        result = writer.invoke(
            {
                "title": job.title,
                "responsibilities": "; ".join(job.responsibilities),
                "skills": ", ".join(resume.skills),
                "bullets": _bullets(resume),
            }
        )
        return {"draft_bullets": result.bullets}

    def guardrail(state: FitState) -> dict:
        kept, rejected = guard_bullets(state["draft_bullets"], state["resume"], state["job"])
        return {"tailored_bullets": kept, "rejected_bullets": rejected}

    def coach_interview(state: FitState) -> dict:
        match = state["match"]
        result = coach.invoke(
            {
                "title": state["job"].title,
                "matched": ", ".join(match.matched) or "none",
                "missing": ", ".join(match.missing_must_have + match.missing_nice_to_have)
                or "none",
                "bullets": _bullets(state["resume"]),
            }
        )
        return {"interview": result}

    def advise_learning(state: FitState) -> dict:
        match = state["match"]
        missing = match.missing_must_have + match.missing_nice_to_have
        if not missing:
            return {"learning": LearningPlan(items=[])}
        result = advisor.invoke(
            {
                "title": state["job"].title,
                "missing": ", ".join(missing),
                "skills": ", ".join(state["resume"].skills),
            }
        )
        return {"learning": result}

    def finalize(state: FitState) -> dict:
        return {}

    graph = StateGraph(FitState)
    for name, fn in [
        ("resume_analyst", analyse_resume),
        ("job_analyst", analyse_job),
        ("scorer", score),
        ("resume_writer", write_bullets),
        ("guardrail", guardrail),
        ("interview_coach", coach_interview),
        ("learning_advisor", advise_learning),
    ]:
        graph.add_node(name, _timed(name, fn))
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "resume_analyst")
    graph.add_edge(START, "job_analyst")
    graph.add_edge(["resume_analyst", "job_analyst"], "scorer")
    graph.add_edge("scorer", "resume_writer")
    graph.add_edge("scorer", "interview_coach")
    graph.add_edge("scorer", "learning_advisor")
    graph.add_edge("resume_writer", "guardrail")
    graph.add_edge(["guardrail", "interview_coach", "learning_advisor"], "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


def analyze(agent, resume_text: str, job_description: str) -> dict:
    """Run the workflow and shape the result for the API."""
    start = time.perf_counter()
    state = agent.invoke({"resume_text": resume_text, "job_description": job_description})
    return {
        "job_title": state["job"].title,
        "match": state["match"],
        "tailored_bullets": state["tailored_bullets"],
        "rejected_bullets": state["rejected_bullets"],
        "interview_questions": state["interview"].questions,
        "learning_plan": state["learning"].items,
        "trace": state["trace"],
        "total_ms": int((time.perf_counter() - start) * 1000),
    }
