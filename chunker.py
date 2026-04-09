"""
chunker.py
─────────────────────────────────────────────────────
Splits document text into overlapping, sentence-aware chunks
suitable for embedding + retrieval (RAG).
No external API. Fully local.
"""

import re
from typing import List, Dict


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def chunk_document(
    pages: List[Dict],
    chunk_size: int = 600,
    overlap: int = 120,
    min_chunk_len: int = 80,
) -> List[Dict]:
    """
    Chunk an entire document page-by-page, preserving page metadata.

    Args:
        pages:       List of {"page_num": int, "text": str} from pdf_processor.
        chunk_size:  Target chunk size in characters.
        overlap:     Overlap between consecutive chunks (chars).
        min_chunk_len: Discard chunks shorter than this.

    Returns:
        List of chunk dicts with:
          - text, chunk_index, page_num, word_count
    """
    all_chunks: List[Dict] = []

    for page in pages:
        text = page.get("text", "").strip()
        if not text:
            continue

        page_chunks = _chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            min_chunk_len=min_chunk_len,
        )

        for chunk in page_chunks:
            chunk["page_num"] = page.get("page_num", 0)
            chunk["chunk_index"] = len(all_chunks)
            all_chunks.append(chunk)

    return all_chunks


def chunk_full_text(
    text: str,
    chunk_size: int = 600,
    overlap: int = 120,
    min_chunk_len: int = 80,
) -> List[Dict]:
    """Chunk a single raw string (no page info)."""
    chunks = _chunk_text(text, chunk_size, overlap, min_chunk_len)
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
        c.setdefault("page_num", 0)
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Core chunking logic
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
    min_chunk_len: int,
) -> List[Dict]:
    """
    Sentence-boundary-aware sliding window chunker.

    Strategy:
      1. Split text into sentences.
      2. Greedily accumulate sentences until chunk_size is reached.
      3. Slide back by `overlap` characters, continuing from there.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: List[Dict] = []
    start_idx = 0  # index into sentences[]

    while start_idx < len(sentences):
        chunk_sentences: List[str] = []
        current_len = 0

        i = start_idx
        while i < len(sentences):
            s = sentences[i]
            if current_len + len(s) > chunk_size and chunk_sentences:
                break
            chunk_sentences.append(s)
            current_len += len(s) + 1  # +1 for space
            i += 1

        chunk_text = " ".join(chunk_sentences).strip()

        if len(chunk_text) >= min_chunk_len:
            chunks.append({
                "text": chunk_text,
                "word_count": len(chunk_text.split()),
            })

        # Advance start by enough sentences to create overlap
        # Move forward at least 1 sentence to avoid infinite loop
        overlap_budget = overlap
        advance = 0
        for s in chunk_sentences:
            if overlap_budget <= 0:
                break
            overlap_budget -= len(s)
            advance += 1

        start_idx += max(1, advance)

    return chunks


def _split_sentences(text: str) -> List[str]:
    """
    Lightweight sentence splitter (no NLTK required).
    Splits on [.!?] followed by whitespace, then handles
    very long fragments by splitting on newlines or semicolons.
    """
    # Split on sentence-ending punctuation
    raw_sents = re.split(r'(?<=[.!?])\s+', text)

    result: List[str] = []
    for part in raw_sents:
        if len(part) > 900:
            # Break overly long "sentences" further
            sub_parts = re.split(r'(?:[\n;]|\s{2,})', part)
            result.extend(s.strip() for s in sub_parts if s.strip())
        else:
            if part.strip():
                result.append(part.strip())

    return result