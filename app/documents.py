"""Extract plain text from an uploaded resume (PDF, DOCX, TXT or Markdown)."""

from io import BytesIO
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


class DocumentError(ValueError):
    pass


def extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise DocumentError(f"Unsupported file type '{ext}'. Use PDF, DOCX, TXT or MD.")

    try:
        if ext == ".pdf":
            from pypdf import PdfReader

            text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)
        elif ext == ".docx":
            from docx import Document

            text = "\n".join(p.text for p in Document(BytesIO(data)).paragraphs)
        else:
            text = data.decode("utf-8", errors="replace")
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Could not read '{filename}': {exc}") from exc

    text = text.strip()
    if len(text) < 50:
        raise DocumentError(f"'{filename}' has too little text. Is it a scanned image?")
    return text
