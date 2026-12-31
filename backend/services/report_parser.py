"""PDF and TXT radiology report text extraction helper."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


def extract_text_from_report_bytes(filename: str, content: bytes) -> str:
    """Extract readable text from an uploaded PDF or TXT radiology report."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(BytesIO(content))
        pages = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(txt.strip())
        return "\n\n".join(pages).strip()

    if ext in {".txt", ".md", ".csv", ".text", ""}:
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return content.decode(enc).strip()
            except UnicodeDecodeError:
                continue
        return content.decode("utf-8", errors="ignore").strip()

    raise ValueError(f"Unsupported report file type '{ext}'. Please upload a .pdf or .txt file.")
