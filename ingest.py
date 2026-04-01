from pypdf import PdfReader

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return text


# 👇 change this to your PDF name
pdf_file = "sample.pdf"

content = extract_text(pdf_file)

with open("output.txt", "w") as f:
    f.write(content)

print("✅ Text extracted to output.txt")