# DocChat — Local PDF Q&A (`docchat`)

A privacy-first **Streamlit + LangChain + FAISS + Ollama** document assistant that indexes local PDF files (including included smart-farming research papers) and answers questions offline using local embeddings and LLMs.

---

## Architecture

![Architecture](docs/architecture.svg)

---

## Use Case & How It Works

1. **Document Ingestion (`main.py` — `DocumentProcessor`)**: Loads PDFs from `pdfs/` or `document_storage/` using `PyPDFLoader` / `pypdf` and splits them with `RecursiveCharacterTextSplitter`.
2. **Local Vector Store**: Embeds chunks with `OllamaEmbeddings` (`deepseek-embedding:latest`) and indexes them in `FAISS`.
3. **Interactive Chat (`streamlit.py`)**: Retrieves relevant chunks and prompts `OllamaLLM` locally with zero external API calls.

---

## Tech Stack

- Python 3.8+, `streamlit`, `langchain`, `langchain-community`, `langchain-text-splitters`, `langchain-ollama`, `faiss-cpu`, `PyPDF2`, `pypdf`, Ollama

---

## Setup & Usage

```bash
git clone https://github.com/Royson-salis-18/docchat.git
cd docchat
pip install -r requirements.txt

# Ensure Ollama is running locally with an embedding and chat model pulled:
ollama pull deepseek-embedding:latest

streamlit run streamlit.py
```
