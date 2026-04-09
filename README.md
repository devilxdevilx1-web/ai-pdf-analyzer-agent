<div align="center">

# 🧠 AI PDF Analyzer Agent

### *Transform any PDF into structured intelligence — summaries, MCQs, deep explanations, and live chat, all powered by Claude AI.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Claude AI](https://img.shields.io/badge/Claude_AI-Anthropic-CC785C?style=for-the-badge&logo=anthropic&logoColor=white)](https://anthropic.com)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)]()

<br/>

> **Stop reading PDFs. Start understanding them.**  
> Upload any document and let AI do the heavy lifting — deep analysis, smart summaries, auto-generated MCQs, and a chat interface that knows your document better than you do.

</div>

---

## ✨ Features

- 📄 **PDF Upload & Parsing** — Seamlessly ingest single or multi-page PDFs with automatic text extraction
- 🔍 **Deep Analysis Engine** — Goes beyond surface-level reading; identifies key themes, arguments, and relationships
- 📝 **Smart Summarization** — Claude-powered summaries that are concise, accurate, and contextually aware
- 🧪 **MCQ Generator** — Automatically generates multiple-choice questions with correct answers and explanations for any topic in the document
- 💡 **Concept Explainer** — For any concept in the PDF, get structured breakdowns: *What it is → Why it matters → How it works → Alternatives → Real-world examples*
- 💬 **Chat with PDF (RAG)** — Ask any question about your document and get grounded, cited answers using Retrieval-Augmented Generation
- ⚡ **Claude API Integration** — Powered by `claude-sonnet-4-20250514` for state-of-the-art reasoning and language understanding
- 🧱 **Modular Architecture** — Clean separation between PDF processing, LLM engine, and UI layers for easy extension

---

## 🎬 Demo

> 📸 *Screenshots and demo GIF coming soon*

```
[ Upload PDF ] → [ Select Mode: Summary / MCQ / Explain / Chat ] → [ Get AI-Powered Output ]
```

| Mode | Input | Output |
|------|-------|--------|
| Summary | Research paper | 3-paragraph executive summary |
| MCQ | Chapter content | 10 questions with options + answers |
| Explain | "transformer architecture" | What / Why / How / Alternatives / Examples |
| Chat | Any question | Grounded answer with document citations |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **LLM** | [Anthropic Claude](https://anthropic.com) (`claude-sonnet-4-20250514`) |
| **RAG Framework** | [LangChain](https://langchain.com) |
| **Vector Store** | [FAISS](https://github.com/facebookresearch/faiss) |
| **Embeddings** | OpenAI / HuggingFace Sentence Transformers |
| **PDF Parsing** | [PyMuPDF](https://pymupdf.readthedocs.io/) (`fitz`) |
| **Backend** | Python 3.10+ |
| **UI** | [Streamlit](https://streamlit.io) |
| **Environment** | `python-dotenv` |

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- An [Anthropic API key](https://console.anthropic.com/)

### 1. Clone the Repository
```bash
git clone https://github.com/devilxdevilx1-web/ai-pdf-analyzer-agent.git
cd ai-pdf-analyzer-agent
```

### 2. Create a Virtual Environment
```bash
python -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
```bash
cp .env.example .env
```
Open `.env` and add your API key:
```env
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

### 5. Run the App
```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`

---

## 📖 Usage Instructions

### Step 1 — Upload a PDF
Navigate to the sidebar and upload any `.pdf` file. The system will parse and index it automatically.

### Step 2 — Choose an Analysis Mode

| Mode | How to Use |
|------|------------|
| **Summary** | Click "Generate Summary" for a structured overview |
| **MCQ** | Specify topic or page range → click "Generate MCQs" |
| **Explain Concept** | Type a concept name → get a full structured explanation |
| **Chat with PDF** | Type any question in the chat box — RAG retrieves relevant chunks before answering |

### Step 3 — Export or Copy Results
All outputs can be copied directly or exported as `.txt` / `.md` files.

---

## 📁 Project Structure

```
ai-pdf-analyzer-agent/
│
├── app.py                   # Streamlit UI entry point
├── llm_engine.py            # Claude API integration (summaries, MCQs, explanations)
├── pdf_processor.py         # PDF parsing and text chunking
├── rag_engine.py            # RAG pipeline (FAISS + LangChain retriever)
├── prompts/
│   ├── summary_prompt.py    # Prompt templates for summarization
│   ├── mcq_prompt.py        # Prompt templates for MCQ generation
│   └── explain_prompt.py    # Prompt templates for concept explanation
├── utils/
│   └── helpers.py           # Utility functions
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .gitignore
└── README.md
```

---

## 🔮 Future Improvements

- [ ] **Multi-PDF Support** — Cross-document analysis and comparison
- [ ] **Flashcard Export** — Export MCQs to Anki-compatible format
- [ ] **Voice Interface** — Text-to-speech output for summaries
- [ ] **Citation Highlighting** — Highlight exact PDF passages used in answers
- [ ] **Fine-tuned Embeddings** — Domain-specific embeddings for medical/legal PDFs
- [ ] **User Authentication** — Save sessions and document history
- [ ] **API Endpoint** — REST API for programmatic access
- [ ] **Docker Support** — One-command deployment via Docker Compose

---

## 🤝 Contributing

Contributions are welcome! Please open an issue first to discuss what you'd like to change.

```bash
# Fork the repo, then:
git checkout -b feature/your-feature-name
git commit -m "feat: add your feature"
git push origin feature/your-feature-name
# Open a Pull Request
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

<div align="center">

**devilxdevilx1-web**

[![GitHub](https://img.shields.io/badge/GitHub-devilxdevilx1--web-181717?style=for-the-badge&logo=github)](https://github.com/devilxdevilx1-web)

*Built with curiosity, caffeine, and Claude AI ☕🤖*

---

⭐ **If this project helped you, please give it a star!** ⭐

</div>
