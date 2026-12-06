"""Pydantic models: what each agent must return, and the API's request/response."""

from pydantic import BaseModel, Field

# ---------- Agent outputs (enforced with structured output) ----------


class ResumeProfile(BaseModel):
    """Facts extracted from a resume. Nothing may be inferred beyond the text."""

    name: str = Field(default="", description="Candidate name, if stated.")
    years_experience: float = Field(
        default=0, description="Total years of professional experience stated or implied by dates."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Every technical skill, tool, framework, language and cloud service mentioned.",
    )
    achievements: list[str] = Field(
        default_factory=list,
        description="Experience bullet points, copied as written, most impressive first.",
    )


class JobRequirements(BaseModel):
    title: str = Field(default="", description="Job title.")
    min_years: float = Field(default=0, description="Minimum years of experience required.")
    must_have: list[str] = Field(
        default_factory=list, description="Required technical skills and tools."
    )
    nice_to_have: list[str] = Field(
        default_factory=list, description="Preferred or bonus technical skills."
    )
    responsibilities: list[str] = Field(default_factory=list, description="Key duties.")


class TailoredBullets(BaseModel):
    bullets: list[str] = Field(
        description="Resume bullets rewritten to match the job, using ONLY facts from the resume."
    )


class InterviewQuestion(BaseModel):
    question: str
    why_asked: str = Field(description="What the interviewer is testing.")
    answer_hint: str = Field(description="How the candidate can answer from their own experience.")


class InterviewPrep(BaseModel):
    questions: list[InterviewQuestion]


class LearningItem(BaseModel):
    skill: str
    why_it_matters: str
    first_step: str = Field(description="One concrete thing to do this week.")


class LearningPlan(BaseModel):
    items: list[LearningItem]


# ---------- API ----------


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(min_length=50, max_length=30_000)
    job_description: str = Field(min_length=50, max_length=30_000)


class MatchScore(BaseModel):
    score: int = Field(description="Overall fit, 0-100.")
    must_have_coverage: float
    nice_to_have_coverage: float
    experience_fit: float
    matched: list[str]
    missing_must_have: list[str]
    missing_nice_to_have: list[str]


class RejectedBullet(BaseModel):
    bullet: str
    reason: str


class TraceStep(BaseModel):
    node: str
    ms: int


class AnalyzeResponse(BaseModel):
    job_title: str
    match: MatchScore
    tailored_bullets: list[str]
    rejected_bullets: list[RejectedBullet] = Field(
        description="Bullets the guardrail removed because they claimed skills not in the resume."
    )
    interview_questions: list[InterviewQuestion]
    learning_plan: list[LearningItem]
    trace: list[TraceStep]
    total_ms: int
