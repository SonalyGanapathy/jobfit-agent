"""JobFit as an MCP server, so AI assistants (Claude Desktop, VS Code, etc.)
can call it as a tool.

Run:  python -m app.mcp_server
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from app.agent import analyze, build_agent
from app.config import get_settings
from app.llm import make_llm
from app.schemas import JobRequirements, ResumeProfile
from app.skills import score_match

server = MCPServer(
    name="jobfit",
    instructions="Analyse how well a resume fits a job description, and score skill overlap.",
)


@lru_cache
def _agent():
    return build_agent(make_llm(get_settings()))


@server.tool(description="Full analysis: fit score, gaps, tailored bullets, interview prep.")
def analyze_job_fit(resume_text: str, job_description: str) -> dict:
    result = analyze(_agent(), resume_text, job_description)
    return {
        "job_title": result["job_title"],
        "match": result["match"].model_dump(),
        "tailored_bullets": result["tailored_bullets"],
        "interview_questions": [q.model_dump() for q in result["interview_questions"]],
        "learning_plan": [i.model_dump() for i in result["learning_plan"]],
    }


@server.tool(description="Instant, deterministic skill-overlap score. No LLM call.")
def score_skills(
    candidate_skills: list[str],
    must_have: list[str],
    nice_to_have: list[str] | None = None,
    years_experience: float = 0,
    min_years: float = 0,
) -> dict:
    match = score_match(
        ResumeProfile(skills=candidate_skills, years_experience=years_experience),
        JobRequirements(must_have=must_have, nice_to_have=nice_to_have or [], min_years=min_years),
    )
    return match.model_dump()


if __name__ == "__main__":
    server.run()
