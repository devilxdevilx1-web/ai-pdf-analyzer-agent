"""
mcq_generator.py
─────────────────────────────────────────────────────
Generates MCQs from document text using the local LLM.
Falls back to an extractive rule-based generator if the LLM
output cannot be parsed as JSON.
Zero paid API. Fully local.
"""

import re
import json
import logging
import random
from typing import List, Dict, Optional
from llm_engine import ask_llm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_mcqs(
    full_text: str,
    num_questions: int = 20,
    difficulty_split: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    """
    Generate MCQs across difficulty levels.

    Returns list of dicts:
      { id, question, options: {A,B,C,D}, answer, explanation, difficulty }
    """
    if difficulty_split is None:
        easy  = max(1, int(num_questions * 0.30))
        hard  = max(1, int(num_questions * 0.30))
        medium = num_questions - easy - hard
        difficulty_split = {"easy": easy, "medium": medium, "hard": hard}

    all_mcqs: List[Dict] = []

    for difficulty, count in difficulty_split.items():
        if count <= 0:
            continue
        batch = _generate_batch(full_text, count, difficulty)
        all_mcqs.extend(batch)

    # Assign sequential IDs
    for i, q in enumerate(all_mcqs, start=1):
        q["id"] = i

    return all_mcqs


# ─────────────────────────────────────────────────────────────────────────────
# LLM-based generation
# ─────────────────────────────────────────────────────────────────────────────

_DIFFICULTY_GUIDANCE = {
    "easy": (
        "Test direct facts, key definitions, and basic concepts. "
        "Distractors should be plausible but clearly wrong with careful reading."
    ),
    "medium": (
        "Test understanding of relationships, processes, and cause-effect. "
        "Distractors require reasoning to eliminate — not just recall."
    ),
    "hard": (
        "Test synthesis, inference, and evaluation. "
        "All four options should seem reasonable; only one is correct. "
        "Questions should integrate multiple ideas from the document."
    ),
}


def _generate_batch(text: str, count: int, difficulty: str) -> List[Dict]:
    excerpt = text[:9000]
    guidance = _DIFFICULTY_GUIDANCE.get(difficulty, "")

    prompt = f"""You are an expert exam question writer.

Document content:
{excerpt}

Generate exactly {count} {difficulty.upper()} difficulty multiple-choice questions.
Difficulty guidance: {guidance}

Rules:
- Every question must have exactly 4 options: A, B, C, D
- Only one option is correct
- Base all questions strictly on the document — no invented facts
- Spread questions across different parts of the document
- Explanations must say WHY the correct answer is right AND why distractors are wrong

Respond with ONLY a valid JSON array. No preamble, no markdown fences.
Each element must follow this exact structure:
{{
  "question": "Question text here?",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
  "answer": "B",
  "explanation": "B is correct because ... A is wrong because ... C is wrong because ...",
  "difficulty": "{difficulty}"
}}"""

    raw = ask_llm(prompt, max_tokens=2500)
    parsed = _parse_json_mcqs(raw, difficulty)

    if len(parsed) < count:
        logger.warning(
            f"LLM returned {len(parsed)}/{count} {difficulty} MCQs. "
            "Filling remainder with rule-based generator."
        )
        extra = _rule_based_mcqs(text, count - len(parsed), difficulty)
        parsed.extend(extra)

    return parsed[:count]


# ─────────────────────────────────────────────────────────────────────────────
# JSON parsing with robust cleanup
# ─────────────────────────────────────────────────────────────────────────────

def _parse_json_mcqs(raw: str, difficulty: str) -> List[Dict]:
    """Parse LLM output as JSON array of MCQ objects."""
    # Strip markdown fences
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    # Try direct parse
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return _validate_mcqs(data, difficulty)
    except json.JSONDecodeError:
        pass

    # Extract JSON array substring
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            return _validate_mcqs(data, difficulty)
        except Exception:
            pass

    # Try to extract individual JSON objects
    objects = re.findall(r"\{[^{}]+\}", raw, re.DOTALL)
    items = []
    for obj_str in objects:
        try:
            items.append(json.loads(obj_str))
        except Exception:
            pass

    if items:
        return _validate_mcqs(items, difficulty)

    logger.error(f"Could not parse MCQ JSON for difficulty={difficulty}")
    return []


def _validate_mcqs(data: List[Dict], difficulty: str) -> List[Dict]:
    valid = []
    for item in data:
        if not isinstance(item, dict):
            continue
        if not item.get("question"):
            continue
        opts = item.get("options", {})
        if not all(k in opts for k in ["A", "B", "C", "D"]):
            continue
        ans = item.get("answer", "")
        if ans not in ["A", "B", "C", "D"]:
            continue
        item.setdefault("explanation", "See document for details.")
        item["difficulty"] = difficulty
        valid.append(item)
    return valid


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based fallback MCQ generator (no LLM required)
# ─────────────────────────────────────────────────────────────────────────────

def _rule_based_mcqs(text: str, count: int, difficulty: str) -> List[Dict]:
    """
    Extract factual sentences and turn them into fill-in-the-blank MCQs.
    Used as a fallback when the LLM cannot generate enough questions.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    # Pick informative sentences (contain "is", "are", "was", numbers, etc.)
    candidates = [
        s.strip() for s in sentences
        if len(s.strip()) > 60
        and re.search(r'\b(is|are|was|were|can|will|should|must|has|have|means|refers|defined|used|called|known)\b', s, re.I)
    ]
    random.shuffle(candidates)

    mcqs = []
    for sent in candidates[:count * 2]:  # process more than needed
        q = _sentence_to_mcq(sent, difficulty)
        if q:
            mcqs.append(q)
        if len(mcqs) >= count:
            break

    return mcqs


def _sentence_to_mcq(sentence: str, difficulty: str) -> Optional[Dict]:
    """Convert a single sentence into a simple MCQ by masking a key phrase."""
    # Find a noun phrase or important term to mask
    # Strategy: mask the last noun group or a specific keyword
    words = sentence.split()
    if len(words) < 8:
        return None

    # Find a word to mask (prefer nouns / capitalised words)
    mask_idx = None
    for i in range(len(words) - 1, 4, -1):
        w = words[i].strip(".,;:\"'()")
        if len(w) > 4 and w[0].isupper() or re.match(r'^[A-Za-z]{5,}$', w):
            mask_idx = i
            break

    if mask_idx is None:
        mask_idx = len(words) // 2

    correct_word = words[mask_idx].strip(".,;:\"'()")
    if len(correct_word) < 3:
        return None

    masked = words.copy()
    masked[mask_idx] = "_______"
    question = "Fill in the blank: " + " ".join(masked)

    # Generate distractor words (nearby words in the sentence)
    pool = [
        w.strip(".,;:\"'()") for w in words
        if len(w.strip(".,;:\"'()")) > 3 and w.strip(".,;:\"'()") != correct_word
    ]
    distractors = list(dict.fromkeys(pool))[:3]
    while len(distractors) < 3:
        distractors.append(f"Option {len(distractors)+1}")

    random.shuffle(distractors)
    options = {"A": correct_word, "B": distractors[0], "C": distractors[1], "D": distractors[2]}

    # Shuffle so answer isn't always A
    keys = list(options.keys())
    random.shuffle(keys)
    shuffled = {k: options[old_k] for k, old_k in zip(["A","B","C","D"], keys)}
    answer_key = [k for k, v in shuffled.items() if v == correct_word][0]

    return {
        "question": question,
        "options": shuffled,
        "answer": answer_key,
        "explanation": f"The correct answer is '{correct_word}'. Original sentence: {sentence}",
        "difficulty": difficulty,
    }