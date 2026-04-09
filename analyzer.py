"""
analyzer.py
─────────────────────────────────────────────────────
All analysis tasks: summaries, concept breakdown, deep reasoning, chat QA.
Uses llm_engine.py — fully local, zero paid API.
"""

import re
from typing import List, Dict, Optional
from llm_engine import ask_llm, ask_llm_structured


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _truncate(text: str, max_chars: int = 8000) -> str:
    """Trim text for LLMs with limited context windows."""
    return text[:max_chars] if len(text) > max_chars else text


# ─────────────────────────────────────────────────────────────────────────────
# Summaries
# ─────────────────────────────────────────────────────────────────────────────

def generate_short_summary(full_text: str, metadata: Dict) -> str:
    title = metadata.get("title") or "this document"
    excerpt = _truncate(full_text, 5000)

    prompt = f"""You are an expert document analyst.

Document: {title}

Content:
{excerpt}

Write a SHORT summary (3–5 sentences) that captures:
- The core purpose
- The main argument or finding
- The key takeaway a reader should remember

Be precise. Do not invent information not in the text."""

    return ask_llm(prompt, max_tokens=300)


def generate_detailed_summary(full_text: str, metadata: Dict) -> str:
    title = metadata.get("title") or "this document"
    excerpt = _truncate(full_text, 10000)

    prompt = f"""You are an expert document analyst.

Document: {title}

Content:
{excerpt}

Write a DETAILED SUMMARY with these sections:

## Main Purpose & Scope
What this document is about and who it is for.

## Key Arguments & Claims
The major points made in the document.

## Evidence & Support
How the claims are backed (data, examples, citations).

## Conclusions & Outcomes
What the document concludes or recommends.

## Target Audience
Who would benefit most from reading this.

Use markdown. Be thorough. Do not invent information."""

    return ask_llm_structured(prompt, max_tokens=900)


def generate_section_breakdown(full_text: str) -> str:
    excerpt = _truncate(full_text, 9000)

    prompt = f"""You are an expert document analyst.

Document content:
{excerpt}

Identify the major SECTIONS or CHAPTERS in this document.
For each section, write:

## Section: [Section Name or Inferred Topic]
[2–3 sentence summary of what that section covers]

If sections are not explicitly labelled, infer logical groupings from the content.
List at least 4 sections. Use only information from the document."""

    return ask_llm_structured(prompt, max_tokens=800)


# ─────────────────────────────────────────────────────────────────────────────
# Concept breakdown
# ─────────────────────────────────────────────────────────────────────────────

def generate_concept_breakdown(full_text: str, context: str = "") -> str:
    source = _truncate(context if context else full_text, 8000)

    prompt = f"""You are a technical educator and concept analyst.

Document content:
{source}

Identify and explain ALL major concepts in this document.
For EACH concept write:

### Concept: [Name]
- **What**: Clear definition in 1–2 sentences.
- **Why**: Why this concept matters or exists.
- **How**: How it works or is applied.
- **Where Used**: Real-world domains or applications.
- **Alternatives**: Other approaches or competing concepts.
- **Real-World Example**: A concrete, specific example.

Cover at least 5 concepts. Use only information from the document.
Do not invent facts."""

    return ask_llm_structured(prompt, max_tokens=1200)


# ─────────────────────────────────────────────────────────────────────────────
# Deep reasoning
# ─────────────────────────────────────────────────────────────────────────────

def generate_deep_reasoning(full_text: str, context: str = "") -> str:
    source = _truncate(context if context else full_text, 8000)

    prompt = f"""You are a Socratic tutor and systems thinker.

Document content:
{source}

Provide a DEEP REASONING ANALYSIS:

## 🔗 Cause & Effect Analysis
Trace the key cause-and-effect chains the document explains.
Format as: Cause → Effect → Consequence

## 🪜 Step-by-Step Logic
Break down the central logical progression: how does the document
build its argument from premise to conclusion?

## 🛠️ Explain Like I'm Building It
If a developer/practitioner wanted to implement or apply the ideas,
what exact steps would they follow and why?

## ⚠️ Critical Assumptions
What assumptions does the document rely on? What could go wrong?

## 💡 Non-Obvious Insights
What subtle or counter-intuitive things would a careful reader notice?

Use only information from the document. Be specific, not vague."""

    return ask_llm_structured(prompt, max_tokens=1200)


# ─────────────────────────────────────────────────────────────────────────────
# Chat / Ask Anything (RAG answer)
# ─────────────────────────────────────────────────────────────────────────────

def answer_question(
    question: str,
    context: str,
    chat_history: Optional[List[Dict]] = None,
) -> str:
    """
    Answer a user question using retrieved document context.
    Includes recent chat history for multi-turn coherence.
    """
    # Build a short conversation history string
    history_str = ""
    if chat_history:
        recent = chat_history[-6:]  # last 3 turns
        lines = []
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content'][:300]}")
        history_str = "\nRecent conversation:\n" + "\n".join(lines) + "\n"

    prompt = f"""You are an intelligent document assistant. Answer ONLY from the document context below.
If the answer is not in the context, say clearly: "This information is not covered in the document."
{history_str}
Document context:
{context}

Question: {question}

Instructions:
- Answer directly and specifically.
- Quote or reference relevant parts of the document when useful.
- If uncertain, say so.
- Do not invent information."""

    return ask_llm(prompt, max_tokens=600)