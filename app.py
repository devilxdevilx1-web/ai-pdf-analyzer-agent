# app.py (ADVANCED AI TUTOR)

import streamlit as st
import subprocess
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader


st.set_page_config(page_title="AI Engineer Tutor", layout="wide")


# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ===============================
# PDF
# ===============================
def extract_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text, chunk_size=400, overlap=80):
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunks.append(text[i:i+chunk_size])
    return chunks


# ===============================
# EMBEDDINGS
# ===============================
@st.cache_resource
def create_embeddings(_model, chunks):
    return _model.encode(chunks)


# ===============================
# SEARCH
# ===============================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def semantic_search(model, query, chunks, embeddings, top_k=5):
    query_embedding = model.encode([query])[0]

    scores = []
    for i, emb in enumerate(embeddings):
        score = cosine_similarity(query_embedding, emb)
        scores.append((score, chunks[i]))

    scores.sort(reverse=True, key=lambda x: x[0])
    return [chunk for score, chunk in scores[:top_k]]


# ===============================
# LLM
# ===============================
def ask_llama(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return result.stdout.strip()


# ===============================
# 🔥 SUPER PROMPT (CORE UPGRADE)
# ===============================
def build_engineer_prompt(query, context):
    return f"""
You are an elite software engineer and teacher.

Use ONLY the provided material.

Explain the topic in this structure:

1. Definition (simple)
2. Why it exists (problem it solves)
3. How it works (step-by-step)
4. Code example (clean Python code)
5. What happens if it does NOT exist
6. Real-world usage
7. Alternatives (compare briefly)

Material:
{context}

Question:
{query}

Answer in structured format:
"""


# ===============================
# SIDEBAR
# ===============================
st.sidebar.title("📚 Upload Knowledge")

files = st.sidebar.file_uploader(
    "Upload PDFs",
    type="pdf",
    accept_multiple_files=True
)


# ===============================
# STATE
# ===============================
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "chat" not in st.session_state:
    st.session_state.chat = []


# ===============================
# PROCESS FILES
# ===============================
if files:
    st.session_state.chunks = []

    for file in files:
        text = extract_text(file)
        chunks = chunk_text(text)
        st.session_state.chunks.extend(chunks)

    st.sidebar.success("✅ Knowledge Ready")


# ===============================
# LOAD MODEL
# ===============================
model = load_model()

if st.session_state.chunks:
    embeddings = create_embeddings(model, st.session_state.chunks)
else:
    embeddings = []


# ===============================
# UI
# ===============================
st.title("🧠 AI Engineer Tutor")
st.caption("Deep learning from your PDFs")


# Show history
for q, a in st.session_state.chat:
    st.chat_message("user").write(q)
    st.chat_message("assistant").write(a)


# Input
query = st.chat_input("Ask deeply...")

if query:
    st.chat_message("user").write(query)

    if not st.session_state.chunks:
        answer = "⚠️ Upload PDFs first"
    else:
        relevant = semantic_search(
            model,
            query,
            st.session_state.chunks,
            embeddings
        )

        context = "\n\n".join(relevant)

        prompt = build_engineer_prompt(query, context)

        answer = ask_llama(prompt)

    st.chat_message("assistant").write(answer)

    st.session_state.chat.append((query, answer))