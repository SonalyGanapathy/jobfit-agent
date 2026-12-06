from io import BytesIO

from docx import Document

from app.main import create_app
from tests.conftest import JD_TEXT, RESUME_TEXT, FakeLLM


def test_health(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["provider"] in {"ollama", "openai"}


def test_analyze_text(client):
    response = client.post(
        "/analyze", json={"resume_text": RESUME_TEXT, "job_description": JD_TEXT}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["job_title"] == "Generative AI Engineer"
    assert 0 <= body["match"]["score"] <= 100
    assert len(body["tailored_bullets"]) == 2
    assert len(body["rejected_bullets"]) == 1
    assert len(body["trace"]) == 7
    assert body["total_ms"] >= 0


def test_short_input_is_rejected(client):
    response = client.post(
        "/analyze", json={"resume_text": "too short", "job_description": JD_TEXT}
    )

    assert response.status_code == 422


def test_upload_docx_resume(client):
    doc = Document()
    doc.add_paragraph(RESUME_TEXT)
    buffer = BytesIO()
    doc.save(buffer)

    response = client.post(
        "/analyze/upload",
        files={"resume": ("resume.docx", buffer.getvalue(), "application/octet-stream")},
        data={"job_description": JD_TEXT},
    )

    assert response.status_code == 200
    assert response.json()["match"]["score"] > 0


def test_upload_rejects_unsupported_file(client):
    response = client.post(
        "/analyze/upload",
        files={"resume": ("resume.xlsx", b"x" * 100, "application/octet-stream")},
        data={"job_description": JD_TEXT},
    )

    assert response.status_code == 422
    assert "Unsupported file type" in response.json()["detail"]


def test_model_failure_returns_502():
    from fastapi.testclient import TestClient

    with TestClient(create_app(llm=FakeLLM(fail=True))) as client:
        response = client.post(
            "/analyze", json={"resume_text": RESUME_TEXT, "job_description": JD_TEXT}
        )

    assert response.status_code == 502
    assert "model unavailable" in response.json()["detail"]
