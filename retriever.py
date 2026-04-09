"""
retriever.py
─────────────────────────────────────────────────────
Builds a local FAISS vector index from document chunks.
Uses SentenceTransformers (all-MiniLM-L6-v2) for embeddings.
Falls back to numpy cosine similarity if FAISS is not installed.
Zero API calls. Fully offline.
"""

import logging
import numpy as np
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# ── Model cache: loaded once per process ─────────────────────────────────────
_MODEL_CACHE: Dict[str, object] = {}


def _get_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load and cache a SentenceTransformer model."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model '{model_name}' (first time may take a moment)…")
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


# ─────────────────────────────────────────────────────────────────────────────
# VectorRetriever
# ─────────────────────────────────────────────────────────────────────────────

class VectorRetriever:
    """
    Embeds document chunks and performs nearest-neighbour search.

    Usage:
        r = VectorRetriever()
        r.build_index(chunks)          # list[dict] from chunker
        results = r.search("query", top_k=5)
        context = r.get_context("query", top_k=6)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.chunks: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self._faiss_index = None

    # ── Index building ────────────────────────────────────────────────────────

    def build_index(self, chunks: List[Dict], batch_size: int = 64) -> None:
        """
        Encode all chunks and build a FAISS inner-product index
        (equivalent to cosine similarity on L2-normalised vectors).
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        self.model = _get_model(self.model_name)
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        logger.info(f"Encoding {len(texts)} chunks …")
        self.embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalise → cosine via inner product
        ).astype(np.float32)

        # Try FAISS
        try:
            import faiss
            dim = self.embeddings.shape[1]
            self._faiss_index = faiss.IndexFlatIP(dim)
            self._faiss_index.add(self.embeddings)
            logger.info(f"FAISS index ready ({self._faiss_index.ntotal} vectors, dim={dim}).")
        except ImportError:
            logger.warning("faiss-cpu not installed — using numpy cosine similarity fallback.")
            self._faiss_index = None

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 6) -> List[Dict]:
        """
        Return top_k chunks most semantically similar to `query`.
        Each result is a copy of the chunk dict + a `score` field (0–1).
        """
        if self.model is None or self.embeddings is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        k = min(top_k, len(self.chunks))

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_emb, k)
            pairs = [(float(scores[0][j]), int(indices[0][j])) for j in range(k) if indices[0][j] >= 0]
        else:
            # Numpy fallback
            sims = (self.embeddings @ q_emb.T).flatten()
            top_idx = np.argsort(sims)[::-1][:k]
            pairs = [(float(sims[i]), int(i)) for i in top_idx]

        results = []
        for score, idx in pairs:
            chunk = dict(self.chunks[idx])
            chunk["score"] = score
            results.append(chunk)

        return results

    # ── Context builder ───────────────────────────────────────────────────────

    def get_context(
        self,
        query: str,
        top_k: int = 6,
        max_chars: int = 4000,
    ) -> str:
        """
        Build a context string from the top_k relevant chunks.
        Deduplicates near-identical passages.
        """
        results = self.search(query, top_k=top_k)
        seen_prefixes: set = set()
        parts: List[str] = []
        total = 0

        for chunk in results:
            text = chunk["text"].strip()
            prefix = text[:80]
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)

            page = chunk.get("page_num", "?")
            entry = f"[Page {page}]\n{text}"

            if total + len(entry) > max_chars:
                break

            parts.append(entry)
            total += len(entry)

        return "\n\n---\n\n".join(parts) if parts else "No relevant content found."

    # ── Utility ───────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self.embeddings is not None and len(self.chunks) > 0

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)