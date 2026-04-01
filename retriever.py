# retriever.py

def load_chunks():
    chunks = []

    with open("chunks.txt", "r") as f:
        content = f.read()

    split_chunks = content.split("--- Chunk")

    for chunk in split_chunks:
        if chunk.strip():
            chunks.append(chunk.strip())

    return chunks


def simple_search(query, chunks):
    results = []

    for chunk in chunks:
        score = 0

        for word in query.lower().split():
            if word in chunk.lower():
                score += 1

        results.append((score, chunk))

    # sort by score
    results.sort(reverse=True, key=lambda x: x[0])

    return results[:3]


def main():
    chunks = load_chunks()

    query = input("🔍 Ask something: ")

    results = simple_search(query, chunks)

    print("\n🧠 Top Results:\n")

    for score, chunk in results:
        print(f"Score: {score}")
        print(chunk[:500])
        print("\n" + "="*50 + "\n")


if __name__ == "__main__":
    main()