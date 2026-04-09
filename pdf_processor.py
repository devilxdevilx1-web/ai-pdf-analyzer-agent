"""
pdf_processor.py
─────────────────────────────────────────────────────
Extracts clean text from PDF files.
Uses pdfplumber as primary, PyPDF2 as fallback.
No external API. Fully local.
"""

import re
import logging
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Main extraction entry point
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_path: str) -> Dict:
    """
    Extract text from a PDF file page by page.

    Returns:
        {
          "full_text": str,
          "pages": [{"page_num": int, "text": str, "char_count": int}, ...],
          "metadata": {title, author, num_pages, filename},
          "total_words": int,
          "total_chars": int,
        }
    """
    try:
        return _extract_pdfplumber(file_path)
    except Exception as e:
        logger.warning(f"pdfplumber failed ({e}), trying PyPDF2...")
        return _extract_pypdf2(file_path)


def _extract_pdfplumber(file_path: str) -> Dict:
    import pdfplumber

    pages_data: List[Dict] = []
    text_parts: List[str] = []

    with pdfplumber.open(file_path) as pdf:
        meta = pdf.metadata or {}
        metadata = {
            "filename": Path(file_path).name,
            "num_pages": len(pdf.pages),
            "title": meta.get("Title", ""),
            "author": meta.get("Author", ""),
            "subject": meta.get("Subject", ""),
        }

        for i, page in enumerate(pdf.pages):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            pages_data.append({
                "page_num": i + 1,
                "text": cleaned,
                "char_count": len(cleaned),
            })
            if cleaned.strip():
                text_parts.append(f"[Page {i+1}]\n{cleaned}")

    full_text = "\n\n".join(text_parts)
    return _wrap_result(full_text, pages_data, metadata)


def _extract_pypdf2(file_path: str) -> Dict:
    import PyPDF2

    pages_data: List[Dict] = []
    text_parts: List[str] = []

    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        info = reader.metadata or {}
        metadata = {
            "filename": Path(file_path).name,
            "num_pages": len(reader.pages),
            "title": info.get("/Title", ""),
            "author": info.get("/Author", ""),
            "subject": "",
        }

        for i, page in enumerate(reader.pages):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            pages_data.append({
                "page_num": i + 1,
                "text": cleaned,
                "char_count": len(cleaned),
            })
            if cleaned.strip():
                text_parts.append(f"[Page {i+1}]\n{cleaned}")

    full_text = "\n\n".join(text_parts)
    return _wrap_result(full_text, pages_data, metadata)


def _wrap_result(full_text: str, pages: List[Dict], metadata: Dict) -> Dict:
    return {
        "full_text": full_text,
        "pages": pages,
        "metadata": metadata,
        "total_chars": len(full_text),
        "total_words": len(full_text.split()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Text cleaning
# ─────────────────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Normalize extracted PDF text."""
    if not text:
        return ""

    # Reconnect words split across lines with a hyphen
    text = re.sub(r"-\n(\w)", r"\1", text)

    # Join soft-wrapped lines (single newline not followed by another newline)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Collapse runs of spaces
    text = re.sub(r" {2,}", " ", text)

    # Collapse runs of blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove non-printable characters except newlines and tabs
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]", "", text)

    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Stats helper
# ─────────────────────────────────────────────────────────────────────────────

def get_text_stats(result: Dict) -> Dict:
    pages = result["pages"]
    readable = [p for p in pages if p["char_count"] > 50]
    return {
        "filename": result["metadata"].get("filename", ""),
        "title": result["metadata"].get("title", ""),
        "author": result["metadata"].get("author", ""),
        "total_pages": result["metadata"].get("num_pages", 0),
        "readable_pages": len(readable),
        "total_words": result["total_words"],
        "total_chars": result["total_chars"],
        "avg_words_per_page": result["total_words"] // max(len(readable), 1),
    }