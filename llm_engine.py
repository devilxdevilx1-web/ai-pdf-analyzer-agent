"""
llm_engine.py
─────────────────────────────────────────────────────
Local LLM inference — zero paid API, fully offline.

Priority order:
  1. Ollama  (llama3 / mistral / phi3 via local server)
  2. HuggingFace transformers pipeline (FLAN-T5-large, no GPU needed)
  3. Rule-based extractor fallback (always works, no model needed)

The rest of the codebase imports `ask_llm(prompt, max_tokens)` and
`ask_llm_json(prompt, schema_hint)` — implementation details are hidden here.
"""

import re
import logging
import textwrap
from typing import Optional

logger = logging.getLogger(__name__)

# ── Internal state ────────────────────────────────────────────────────────────
_backend: Optional[str] = None          # "ollama" | "transformers" | "rules"
_pipeline = None                        # HF pipeline object (lazy)
_ollama_model: str = "llama3"           # change to "mistral" or "phi3" if preferred


# ─────────────────────────────────────────────────────────────────────────────
# Backend detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_backend() -> str:
    """
    Try Ollama first, then HuggingFace transformers, then rules.
    Result is cached so detection runs only once.
    """
    global _backend

    if _backend is not None:
        return _backend

    # ── 1. Ollama ─────────────────────────────────────────────────────────────
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            global _ollama_model
            # Pick first available from preference list
            for pref in ["llama3", "llama3:8b", "mistral", "phi3", "gemma", "llama2"]:
                for m in models:
                    if pref in m.lower():
                        _ollama_model = m
                        _backend = "ollama"
                        logger.info(f"LLM backend: Ollama ({_ollama_model})")
                        return _backend
            if models:
                _ollama_model = models[0]["name"] if isinstance(models[0], dict) else models[0]
                _backend = "ollama"
                logger.info(f"LLM backend: Ollama ({_ollama_model})")
                return _backend
    except Exception:
        pass

    # ── 2. HuggingFace transformers ───────────────────────────────────────────
    try:
        import transformers  # noqa — just check it's installed
        _backend = "transformers"
        logger.info("LLM backend: HuggingFace transformers (FLAN-T5-large)")
        return _backend
    except ImportError:
        pass

    # ── 3. Rule-based fallback ────────────────────────────────────────────────
    _backend = "rules"
    logger.warning("No LLM backend found. Using rule-based extractor (limited quality).")
    return _backend


def get_backend_info() -> str:
    b = _detect_backend()
    if b == "ollama":
        return f"🟢 Ollama ({_ollama_model})"
    if b == "transformers":
        return "🟡 HuggingFace FLAN-T5-large (local)"
    return "🔴 Rule-based extractor (no LLM installed)"


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def ask_llm(prompt: str, max_tokens: int = 800, system: str = "") -> str:
    """
    Send a prompt to the best available local LLM.
    Returns the text response.
    """
    backend = _detect_backend()

    if backend == "ollama":
        return _ollama_generate(prompt, system=system, max_tokens=max_tokens)
    if backend == "transformers":
        return _hf_generate(prompt, max_new_tokens=min(max_tokens, 512))
    return _rules_generate(prompt)


def ask_llm_structured(prompt: str, max_tokens: int = 1200) -> str:
    """
    Like ask_llm but hints the model to return structured / markdown output.
    """
    structured_prompt = (
        prompt
        + "\n\nIMPORTANT: Format your answer using markdown with clear headers (##) "
        "and bullet points. Be thorough and well-structured."
    )
    return ask_llm(structured_prompt, max_tokens=max_tokens)


# ─────────────────────────────────────────────────────────────────────────────
# Backend implementations
# ─────────────────────────────────────────────────────────────────────────────

# ── Ollama ────────────────────────────────────────────────────────────────────

def _ollama_generate(prompt: str, system: str = "", max_tokens: int = 800) -> str:
    import requests, json

    payload = {
        "model": _ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
        },
    }
    if system:
        payload["system"] = system

    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            timeout=180,
        )
        r.raise_for_status()
        return r.json().get("response", "").strip()
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        return _hf_generate(prompt)  # cascade to next backend


# ── HuggingFace transformers ──────────────────────────────────────────────────

def _get_hf_pipeline():
    global _pipeline
    if _pipeline is None:
        from transformers import pipeline
        logger.info("Loading FLAN-T5-large … (one-time download ~780 MB)")
        _pipeline = pipeline(
            "text2text-generation",
            model="google/flan-t5-large",
            device=-1,       # CPU
            max_new_tokens=512,
        )
    return _pipeline


def _hf_generate(prompt: str, max_new_tokens: int = 512) -> str:
    try:
        pipe = _get_hf_pipeline()
        # FLAN-T5 works best with instruction-style prompts
        truncated = prompt[:3000]   # T5 has 512-token context limit
        result = pipe(truncated, max_new_tokens=max_new_tokens, do_sample=False)
        return result[0]["generated_text"].strip()
    except Exception as e:
        logger.error(f"HF pipeline error: {e}")
        return _rules_generate(prompt)


# ── Rule-based fallback ───────────────────────────────────────────────────────

def _rules_generate(prompt: str) -> str:
    """
    Pure-Python extractive fallback.
    Doesn't "generate" — extracts and formats key sentences from context.
    """
    # Extract context block if present (between triple-backticks or after "Context:")
    context_match = re.search(
        r"(?:Context|Document)[:\s]+(.+?)(?:Question|Query|Task|$)",
        prompt,
        re.DOTALL | re.IGNORECASE,
    )
    text = context_match.group(1).strip() if context_match else prompt

    # Get key sentences (top 6 by length as proxy for information density)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 40]
    top = sorted(sentences, key=len, reverse=True)[:6]

    if not top:
        return "Could not extract a meaningful answer from the document."

    lines = ["**Extracted from document:**"]
    for s in top[:5]:
        lines.append(f"- {textwrap.shorten(s, 200)}")
    lines.append("\n_Note: Install Ollama or `transformers` for full AI-generated answers._")
    return "\n".join(lines)