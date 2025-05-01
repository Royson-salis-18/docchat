# DocChat - Interactive Document Q&A System

An application that allows users to ask questions about their PDF documents using local language models.

## Features

- PDF document processing and semantic search
- Interactive chat interface to ask questions about documents
- Uses local LLMs via Ollama for document analysis
- Privacy-focused (no data sent to external APIs)
- Customizable document processing settings

## Requirements

- Python 3.8+
- [Ollama](https://github.com/ollama/ollama) installed locally
- The following models pulled in Ollama:
  - `deepseek-embedding:latest` (or another embedding model)
  - `deepseek-r1:latest` (or another LLM)

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/docchat.git
   cd docchat
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Make sure Ollama is running:
   ```bash
   ollama serve
   ```

4. Download required models:
   ```bash
   ollama pull deepseek-embedding:latest
   ollama pull deepseek-r1:latest
   ```

## Usage

1. Run the application:
   ```bash
   streamlit run app.py
   ```

2. Open your browser at `http://localhost:8501`

3. Upload a PDF document and start asking questions!

## Configuration

Advanced settings are available in the sidebar:
- **Chunk Size**: Controls the size of document segments (default: 2000)
- **Chunk Overlap**: Controls overlap between segments (default: 200)
- **Results to Retrieve**: Number of document chunks to use for answers (default: 4)

## Project Structure

- `app.py`: Main Streamlit application interface
- `doc_processor.py`: Document processing and Q&A logic
- `document_storage/`: Directory for storing uploaded documents

## License

MIT License - Copyright (c) 2025 Royson Salis

## Acknowledgments

This project was inspired by similar PDF chat implementations but has been completely rewritten with substantial improvements and architectural changes including:
- Object-oriented design pattern
- Enhanced error handling and logging
- Improved user interface with advanced settings
- More robust document processing pipeline