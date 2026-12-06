from app.agent import analyze, build_agent
from app.schemas import ResumeProfile
from tests.conftest import DRAFT_BULLETS, JD_TEXT, RESUME, RESUME_TEXT, FakeLLM

EXPECTED_NODES = {
    "resume_analyst",
    "job_analyst",
    "scorer",
    "resume_writer",
    "guardrail",
    "interview_coach",
    "learning_advisor",
}


def test_full_workflow_produces_every_section():
    result = analyze(build_agent(FakeLLM()), RESUME_TEXT, JD_TEXT)

    assert result["job_title"] == "Generative AI Engineer"
    assert result["interview_questions"][0].question.startswith("How would you design")
    assert result["learning_plan"][0].skill == "rag"
    assert {step["node"] for step in result["trace"]} == EXPECTED_NODES


def test_score_reflects_gaps():
    match = analyze(build_agent(FakeLLM()), RESUME_TEXT, JD_TEXT)["match"]

    # Must-have: 4/6 (missing RAG, vector databases). Nice-to-have: 1/3 (Docker).
    assert match.missing_must_have == ["rag", "vector databases"]
    assert match.missing_nice_to_have == ["kubernetes", "azure"]
    assert match.score == round(100 * (0.7 * 4 / 6 + 0.2 * 1 / 3 + 0.1 * 1))


def test_guardrail_removes_fabricated_bullet():
    result = analyze(build_agent(FakeLLM()), RESUME_TEXT, JD_TEXT)

    assert result["tailored_bullets"] == DRAFT_BULLETS[:2]
    assert len(result["rejected_bullets"]) == 1
    assert "rag" in result["rejected_bullets"][0].reason
    assert "kubernetes" in result["rejected_bullets"][0].reason


def test_each_agent_is_called_once():
    llm = FakeLLM()
    analyze(build_agent(llm), RESUME_TEXT, JD_TEXT)

    assert set(llm.calls.values()) == {1}
    assert len(llm.calls) == 5


def test_learning_advisor_skipped_when_no_gaps():
    llm = FakeLLM()
    strong = RESUME.model_copy(
        update={"skills": RESUME.skills + ["RAG", "Vector DB", "Kubernetes", "Azure"]}
    )
    llm.responses[ResumeProfile] = strong

    result = analyze(build_agent(llm), RESUME_TEXT, JD_TEXT)

    assert result["match"].score == 100
    assert result["learning_plan"] == []
    assert llm.calls["LearningPlan"] == 0
