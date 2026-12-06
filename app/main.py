"""JobFit Agent API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from app.agent import analyze, build_agent
from app.config import get_settings
from app.documents import DocumentError, extract_text
from app.llm import make_llm
from app.schemas import AnalyzeRequest, AnalyzeResponse

logger = logging.getLogger("jobfit")


def create_app(llm=None) -> FastAPI:
    """Build the app. Tests pass a fake LLM; production builds one from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        logging.basicConfig(
            level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        app.state.settings = settings
        app.state.agent = build_agent(llm or make_llm(settings))
        logger.info("JobFit started with provider: %s", settings.llm_provider)
        yield

    app = FastAPI(
        title="JobFit Agent",
        version="1.0.0",
        description="Multi-agent resume and job description matcher: fit score, skill gaps, "
        "tailored resume bullets, interview prep and a learning plan.",
        lifespan=lifespan,
    )

    def run(request: Request, resume_text: str, job_description: str) -> AnalyzeResponse:
        try:
            result = analyze(request.app.state.agent, resume_text, job_description)
        except Exception as exc:
            logger.exception("Analysis failed")
            raise HTTPException(502, f"The language model failed: {exc}") from exc
        logger.info(
            "Analysed '%s': score %d in %d ms",
            result["job_title"],
            result["match"].score,
            result["total_ms"],
        )
        return AnalyzeResponse(**result)

    @app.get("/health", tags=["system"])
    def health(request: Request) -> dict:
        settings = request.app.state.settings
        model = (
            settings.ollama_model if settings.llm_provider == "ollama" else settings.openai_model
        )
        return {"status": "ok", "provider": settings.llm_provider, "model": model}

    @app.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"])
    def analyze_text(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        return run(request, body.resume_text, body.job_description)

    @app.post("/analyze/upload", response_model=AnalyzeResponse, tags=["analysis"])
    def analyze_upload(
        request: Request,
        resume: UploadFile = File(..., description="Resume as PDF, DOCX, TXT or MD"),
        job_description: str = Form(..., min_length=50),
    ) -> AnalyzeResponse:
        data = resume.file.read()
        limit = request.app.state.settings.max_upload_mb * 1024 * 1024
        if len(data) > limit:
            raise HTTPException(413, "Resume file is too large.")
        try:
            text = extract_text(resume.filename or "resume.txt", data)
        except DocumentError as exc:
            raise HTTPException(422, str(exc)) from exc
        return run(request, text, job_description)

    return app


app = create_app()
