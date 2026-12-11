# Policy Q&A

A local Streamlit application for extracting answers from policy PDF documents.

## Features

- Upload and index PDF documents
- Chunk PDF text for document search
- Retrieve relevant passages with NumPy and BM25-based matching
- Display answers with source page references
- Decline unsupported questions instead of guessing

## Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run the Application

```powershell
streamlit run app.py
```

Open the URL shown by Streamlit, usually `http://localhost:8501`.

## Evaluation

Run the built-in evaluation:

```powershell
python evaluate.py
```

## Project Structure

- `app.py` - Streamlit web interface
- `ingest.py` - PDF extraction, chunking, and indexing
- `retrieve.py` - Passage retrieval and ranking
- `answer.py` - Extractive answer generation
- `config.py` - Application settings
- `evaluate.py` - Evaluation script
- `docs/` - PDF documents
- `eval/` - Evaluation questions
- `index/` - Generated document indexes
