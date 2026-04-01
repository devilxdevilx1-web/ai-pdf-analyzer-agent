# chunker.py

def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)

    return chunks


def main():
    try:
        # 📄 Read extracted text
        with open("output.txt", "r") as f:
            data = f.read()

        # 🧠 Create chunks
        chunks = chunk_text(data)

        print("✅ Total chunks created:", len(chunks))

        # 🔍 Show first 2 chunks
        print("\n🧠 First chunk:\n")
        print(chunks[0])

        if len(chunks) > 1:
            print("\n🧠 Second chunk:\n")
            print(chunks[1])

        # 💾 Save chunks to file (IMPORTANT for next step)
        with open("chunks.txt", "w") as f:
            for i, chunk in enumerate(chunks):
                f.write(f"--- Chunk {i} ---\n")
                f.write(chunk + "\n\n")

        print("\n💾 Chunks saved to chunks.txt")

    except FileNotFoundError:
        print("❌ ERROR: output.txt not found. Run ingest.py first.")


if __name__ == "__main__":
    main()