# agent.py (WITH MEMORY)

import subprocess
import numpy as np
from sentence_transformers import SentenceTransformer


# ===============================
# LOAD MODEL
# ===============================
def load_model():
    print("🔄 Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("✅ Model ready!\n")
    return model


# ===============================
# LOAD CHUNKS
# ===============================
def load_chunks():
    chunks = []

    with open("chunks.txt", "r") as f:
        content = f.read()

    for chunk in content.split("---"):
        cleaned = chunk.strip()
        if len(cleaned) > 50:
            chunks.append(cleaned)

    print(f"📚 Loaded {len(chunks)} chunks\n")
    return chunks


# ===============================
# EMBEDDINGS
# ===============================
def create_embeddings(model, chunks):
    print("📊 Creating embeddings...")
    embeddings = model.encode(chunks)
    print("✅ Done!\n")
    return embeddings


# ===============================
# SIMILARITY
# ===============================
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# ===============================
# SEARCH
# ===============================
def semantic_search(model, query, chunks, embeddings, top_k=3):
    query_embedding = model.encode([query])[0]

    scores = []

    for i, emb in enumerate(embeddings):
        score = cosine_similarity(query_embedding, emb)
        scores.append((score, chunks[i]))

    scores.sort(reverse=True, key=lambda x: x[0])

    return [chunk for score, chunk in scores[:top_k]]


# ===============================
# LLM CALL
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
# MEMORY SYSTEM
# ===============================
chat_history = []


def build_prompt(query, context):
    history_text = ""

    for q, a in chat_history[-3:]:  # last 3 conversations
        history_text += f"User: {q}\nAI: {a}\n\n"

    return f"""
You are an intelligent AI assistant.

Use conversation history + context to answer.

If not found, say: Not in knowledge base.

Conversation History:
{history_text}

Context:
{context}

User Question:
{query}

Answer clearly:
"""


# ===============================
# MAIN LOOP
# ===============================
def run_agent():
    print("\n🔥 MEMORY AI AGENT STARTED 🔥\n")

    model = load_model()
    chunks = load_chunks()
    embeddings = create_embeddings(model, chunks)

    while True:
        query = input("🧑 You: ")

        if query.lower() == "exit":
            print("\n👋 Goodbye!\n")
            break

        relevant_chunks = semantic_search(model, query, chunks, embeddings)
        context = "\n\n".join(relevant_chunks)

        prompt = build_prompt(query, context)

        answer = ask_llama(prompt)

        print("\n🤖 AI:\n")
        print(answer)
        print("\n" + "-"*50 + "\n")

        # store memory
        chat_history.append((query, answer))


# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    run_agent()