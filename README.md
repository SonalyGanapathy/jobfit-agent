# JobFit Agent

**A multi-agent system that tells you how well your resume fits a job, and what to do about it.** Five specialist agents built with LangGraph score the fit, find skill gaps, rewrite your resume bullets for the role, prepare likely interview questions and plan what to learn next. A guardrail removes any rewritten bullet that claims a skill you don't have.

[![CI](https://github.com/SonalyGanapathy/jobfit-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SonalyGanapathy/jobfit-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Stack:** Python · LangGraph · LangChain · Ollama (local LLM) · OpenAI (optional) · FastAPI · MCP · Streamlit · Docker · GitHub Actions

**Runs free and private by default.** The default model runs locally through Ollama, so there is no API key, no cost, and your resume never leaves your machine.

---

## What you get

| Output | How it's produced |
|---|---|
| **Fit score (0-100)** with matched and missing skills | Deterministic Python scoring: 70% must-have skills, 20% nice-to-have, 10% experience |
| **Tailored resume bullets** | Resume Writer agent, checked by the guardrail |
| **Interview questions** with answer hints from your real experience | Interview Coach agent |
| **Learning plan** with one concrete step per missing skill | Learning Advisor agent |
| **Per-agent timing trace** | Every node is timed |

## Architecture

```mermaid
flowchart LR
    START([Resume + job description]) --> RA[Resume Analyst]
    START --> JA[Job Analyst]
    RA --> SC[Scorer<br/>deterministic]
    JA --> SC
    SC --> RW[Resume Writer]
    SC --> IC[Interview Coach]
    SC --> LA[Learning Advisor]
    RW --> GR[Guardrail<br/>no invented skills]
    GR --> F([Result])
    IC --> F
    LA --> F
```

Design choices worth noting:

- **Parallel agents.** The two analysts run at the same time, and so do the three specialists. LangGraph joins the branches before the next step.
- **LLMs extract, code decides.** Agents return validated Pydantic models through structured output. The score itself is plain Python with skill normalisation (`Postgres` = `PostgreSQL`, `k8s` = `Kubernetes`), so it is reproducible and explainable.
- **Hallucination guardrail.** Rewriting a resume "for the job" tempts an LLM to slip in the job's keywords. Any bullet that mentions a required skill missing from the resume is removed and reported with the reason.
- **Provider-agnostic.** Switch between a local Ollama model and OpenAI with one environment variable.

## Quick start

### Option 1: Docker (everything included)

```bash
git clone https://github.com/SonalyGanapathy/jobfit-agent.git
cd jobfit-agent
docker compose up --build
```

The first start downloads the `qwen2.5:7b` model (about 4.7 GB). Then open:

- UI: http://localhost:8501 (click **Load example** to try it)
- API docs: http://localhost:8000/docs

### Option 2: Local Python

1. Install [Ollama](https://ollama.com/download) and pull a model:
   ```bash
   ollama pull qwen2.5:7b
   ```
2. Install and run:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements-dev.txt
   uvicorn app.main:app --reload
   streamlit run ui/streamlit_app.py
   ```

A 7B model needs roughly 8 GB of free RAM. On a smaller machine, set `OLLAMA_MODEL=qwen2.5:3b`.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/analyze` | JSON body with `resume_text` and `job_description` |
| `POST` | `/analyze/upload` | Multipart: `resume` file (PDF, DOCX, TXT, MD) and `job_description` |
| `GET` | `/health` | Status, provider and model |

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d @request.json
```

Abridged response:

```json
{
  "job_title": "Generative AI Engineer",
  "match": {
    "score": 63,
    "matched": ["python", "fastapi", "langchain", "postgresql", "docker"],
    "missing_must_have": ["rag", "vector databases"],
    "missing_nice_to_have": ["kubernetes", "azure"]
  },
  "tailored_bullets": ["Built a FastAPI LLM service with LangChain and the OpenAI API, ..."],
  "rejected_bullets": [
    {"bullet": "Deployed RAG pipelines on Kubernetes",
     "reason": "Claims skills not found in the resume: rag, kubernetes"}
  ],
  "interview_questions": [{"question": "...", "why_asked": "...", "answer_hint": "..."}],
  "learning_plan": [{"skill": "rag", "why_it_matters": "...", "first_step": "..."}],
  "trace": [{"node": "resume_analyst", "ms": 4210}, "..."],
  "total_ms": 18450
}
```

## Use it from an AI assistant (MCP)

JobFit also runs as a [Model Context Protocol](https://modelcontextprotocol.io) server with two tools:

- `analyze_job_fit(resume_text, job_description)`: the full multi-agent analysis
- `score_skills(candidate_skills, must_have, ...)`: an instant skill-overlap score with no LLM call

Add it to an MCP client such as Claude Desktop:

```json
{
  "mcpServers": {
    "jobfit": {
      "command": "python",
      "args": ["-m", "app.mcp_server"],
      "cwd": "/path/to/jobfit-agent"
    }
  }
}
```

## Testing

```bash
pytest --cov
```

34 tests cover skill normalisation, scoring weights, the guardrail, the full agent graph, every API endpoint, file parsing and the MCP tools. They use a scripted fake LLM, so they run in about a second with no model or API key, and CI runs them on Python 3.11 and 3.12.

## Configuration

Set these in a `.env` file (see `.env.example`). `.env` is git-ignored, so keys are never committed.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` (local, free) or `openai` |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Any Ollama model with tool calling |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OPENAI_API_KEY` | | Only when `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model |

## Project structure

```
app/
  agent.py        LangGraph workflow: 5 agents, scorer, guardrail, timing
  skills.py       Skill normalisation, scoring and the guardrail
  schemas.py      Structured outputs and API models
  documents.py    PDF, DOCX and text resume parsing
  llm.py          Ollama / OpenAI provider factory
  main.py         FastAPI app
  mcp_server.py   MCP server
ui/               Streamlit interface
examples/         Sample resume and job description (fictional)
tests/            34 offline tests
```

## Roadmap

- Batch mode: rank one resume against many job descriptions
- Cover letter agent with the same guardrail
- Semantic skill matching with embeddings for unseen synonyms

## License

MIT
