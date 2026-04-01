# updater.py

from pypdf import PdfReader

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return text


def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(text), step):
        chunks.append(text[i:i+chunk_size])

    return chunks


def update_knowledge(pdf_file):
    text = extract_text(pdf_file)
    chunks = chunk_text(text)

    with open("chunks.txt", "a") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"--- New Chunk ---\n{chunk}\n\n")

    print("✅ Knowledge updated!")


if __name__ == "__main__":
    file = input("Enter PDF name: ")
    update_knowledge(file)