from app import mcp_server
from app.agent import build_agent
from tests.conftest import JD_TEXT, RESUME_TEXT, FakeLLM


def test_score_skills_tool_needs_no_llm():
    result = mcp_server.score_skills(
        candidate_skills=["Python", "Postgres"],
        must_have=["Python", "PostgreSQL", "Kubernetes"],
        years_experience=5,
        min_years=3,
    )

    assert result["missing_must_have"] == ["kubernetes"]
    assert result["score"] == round(100 * (0.7 * 2 / 3 + 0.2 + 0.1))


def test_analyze_job_fit_tool_returns_plain_json(monkeypatch):
    monkeypatch.setattr(mcp_server, "_agent", lambda: build_agent(FakeLLM()))

    result = mcp_server.analyze_job_fit(RESUME_TEXT, JD_TEXT)

    assert result["job_title"] == "Generative AI Engineer"
    assert isinstance(result["match"], dict)
    assert isinstance(result["interview_questions"][0], dict)


async def test_tools_are_registered():
    names = {tool.name for tool in await mcp_server.server.list_tools()}

    assert names == {"analyze_job_fit", "score_skills"}
