# MiMo Knowledge Engine — Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface                        │
│              (CLI / Web UI / API)                        │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│                    RAG Engine                            │
│  ┌──────────┐  ┌──────────┐  ┌───────────────────────┐  │
│  │ Document  │  │  Text    │  │    Vector Store       │  │
│  │  Loader   │→ │ Chunker  │→ │  (FAISS + MiniLM)     │  │
│  └──────────┘  └──────────┘  └───────────┬───────────┘  │
│                                          │              │
│  ┌───────────────────────────────────────▼───────────┐  │
│  │              Retrieval + Context Builder           │  │
│  └───────────────────────────────┬───────────────────┘  │
│                                  │                      │
│  ┌───────────────────────────────▼───────────────────┐  │
│  │           MiMo LLM (v2 Pro / Flash)               │  │
│  │         Answer Generation + Citations              │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## Data Flow

### Indexing Pipeline
1. **Document Loading** — Parse PDF/TXT/MD/HTML into plain text
2. **Chunking** — Split into 512-char chunks with 64-char overlap
3. **Embedding** — Convert chunks to 384-dim vectors via MiniLM
4. **Storage** — Add vectors to FAISS index, metadata to JSON

### Query Pipeline
1. **Query Embedding** — Convert user question to vector
2. **Similarity Search** — Find top-K nearest chunks via FAISS
3. **Context Assembly** — Format chunks with source labels
4. **LLM Generation** — MiMo generates answer with [Source N] citations
5. **Response** — Return answer + source metadata to user

## Components

### DocumentLoader
- Supports PDF (PyPDF2), TXT, Markdown, HTML (BeautifulSoup)
- Extracts metadata: filename, source path, size, timestamp
- Generates deterministic document IDs via MD5 hash

### TextChunker
- Paragraph-first splitting with character-size fallback
- Configurable chunk size (default 512) and overlap (default 64)
- Preserves document metadata through chunking

### VectorStore
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2, 384 dim)
- **Index**: FAISS IndexFlatIP (inner product = cosine similarity after normalization)
- **Persistence**: FAISS binary index + JSON metadata
- **Lazy loading**: Model loaded on first use

### MiMoClient
- OpenAI-compatible API client
- Supports streaming and non-streaming modes
- Built-in utilities: summarize, translate, extract entities, generate questions
- Health check endpoint

### RAGEngine
- Orchestrates the full RAG pipeline
- Manages document indexing, search, and Q&A
- Generates structured responses with citations
- Configurable via environment variables

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM | Xiaomi MiMo v2 Pro |
| Embeddings | sentence-transformers (MiniLM-L6-v2) |
| Vector DB | FAISS (CPU) |
| PDF parsing | PyPDF2 |
| HTML parsing | BeautifulSoup4 |
| Web UI | Gradio |
| CLI | Rich |
| API Client | OpenAI SDK |
