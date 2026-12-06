from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.documents import DocumentError, extract_text

LONG_TEXT = "Experienced Python developer with FastAPI and PostgreSQL skills. " * 3


def test_text_and_markdown():
    assert extract_text("cv.md", LONG_TEXT.encode()) == LONG_TEXT.strip()


def test_unsupported_type():
    with pytest.raises(DocumentError, match="Unsupported"):
        extract_text("cv.png", b"data")


def test_scanned_pdf_with_no_text_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentError, match="too little text"):
        extract_text("cv.pdf", buffer.getvalue())


def test_corrupt_file():
    with pytest.raises(DocumentError, match="Could not read"):
        extract_text("cv.docx", b"not really a docx")
