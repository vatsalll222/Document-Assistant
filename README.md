# 📄 Local RAG Document Assistant

Ask questions about your PDFs in plain English. Everything runs **locally** on your computer: no API keys, no paid services, and your documents never leave your machine.

The app uses **Retrieval-Augmented Generation (RAG)**: it finds the most relevant passages in your PDFs, gives only those to a local LLM, and returns an answer with **source citations (PDF name and page number)**. If the answer isn't in your documents, it says so.

## Features

- Upload one or many PDFs
- Text extraction and cleaning with page-level metadata
- Configurable chunk size and overlap (recursive character splitting)
- Local embeddings via Ollama (`nomic-embed-text`)
- FAISS vector index with save/load to disk
- Local answer generation with Llama 3.2 3B
- Citations with filename and page number
- "Not found" handling to reduce hallucinations
- Streamlit chat UI with session chat history
- Processing status, error messages, clear chat, and reset documents
- Offline unit tests (no Ollama required)

## Architecture

```mermaid
flowchart LR
    A[PDF Upload] --> B[Text Extraction<br/>pypdf]
    B --> C[Text Cleaning]
    C --> D[Chunking<br/>RecursiveCharacterTextSplitter]
    D --> E[Embeddings<br/>nomic-embed-text]
    E --> F[(FAISS Index)]
    Q[User Question] --> G[Embed Question]
    G --> H[Similarity Search]
    F --> H
    H --> I[Build Context + Prompt]
    I --> J[Llama 3.2 3B<br/>via Ollama]
    J --> K[Answer + Citations]
```

## Project structure

| File | Responsibility |
|------|----------------|
| `app.py` | Streamlit interface: upload, settings, chat, citations, reset buttons |
| `document_processor.py` | Save uploads, extract text per page, clean text, split into chunks |
| `vector_store.py` | Create embeddings, build/search/save/load/clear the FAISS index |
| `rag_pipeline.py` | Retrieve chunks, build the prompt, call the LLM, attach citations |
| `tests/test_pipeline.py` | Offline unit tests using fake embeddings |
| `data/uploads/` | Uploaded PDFs are stored here (git-ignored) |
| `vectorstore/` | Saved FAISS index (git-ignored) |

## Prerequisites

- Python 3.11
- [Ollama](https://ollama.com/download)
- About 8 GB RAM (16 GB is more comfortable)

## Installation

```bash
# 1. Download the models (Ollama must be installed and running)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually http://localhost:8501), upload PDFs in the sidebar, click **Process documents**, then ask questions.

## Run the tests

```bash
python -m unittest discover tests -v
```

## How it works

1. **Extract**: `pypdf` reads each page and keeps the filename and page number.
2. **Chunk**: pages are split into overlapping pieces (default 1000 characters, 200 overlap) so each piece holds one idea and no sentence is lost at a boundary.
3. **Embed**: each chunk becomes a vector (list of numbers) representing its meaning.
4. **Index**: vectors are stored in FAISS for fast nearest-neighbour search.
5. **Retrieve**: the question is embedded and the closest chunks are fetched.
6. **Generate**: the chunks and the question go to Llama 3.2 with strict instructions to answer only from the context.
7. **Cite**: the pages the chunks came from are shown under the answer.

## Limitations

- Scanned (image-only) PDFs are not supported, because there is no OCR step.
- A 3B model can still make mistakes; always check the cited pages.
- Answer quality depends on chunk settings and PDF text quality (tables and multi-column layouts can extract poorly).
- Each question is answered independently (no conversational memory yet).

## Future improvements

- Hybrid search (BM25 + vector)
- Cross-encoder reranking
- Conversational memory
- Retrieval evaluation (Precision@K, Recall@K)
- Better chunking strategies
- Document-level filtering
- OCR for scanned PDFs

