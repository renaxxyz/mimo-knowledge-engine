# 🧠 MiMo Knowledge Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![MiMo API](https://img.shields.io/badge/MiMo-v2--Pro-orange.svg)](https://api.xiaomimimo.com)

RAG-based knowledge base powered by **Xiaomi MiMo API**. Index documents, perform semantic search, and get AI-powered Q&A with source citations.

## 🚀 Overview

MiMo Knowledge Engine combines the power of Xiaomi's MiMo v2 Pro language model with Retrieval-Augmented Generation (RAG) to create an intelligent document Q&A system. Upload your documents, and the system will index them into a vector database, allowing you to ask natural language questions and receive accurate answers with citations pointing to the original source material.

## ✨ Features

- 📄 **Multi-format Support** — Index PDF, TXT, Markdown, HTML documents
- 🔍 **Semantic Search** — Vector-based similarity search using FAISS + MiniLM embeddings
- 💬 **Q&A with Citations** — Ask questions, get answers with `[Source N]` references
- 📊 **Smart Chunking** — Configurable document chunking with overlap for context preservation
- 🖥️ **Dual Interface** — CLI for power users + Web UI (Gradio) for visual interaction
- 🤖 **MiMo Integration** — Powered by Xiaomi MiMo v2 Pro for high-quality reasoning
- 📚 **Source Attribution** — Every answer cites its source documents with relevance scores
- ⚡ **Fast Retrieval** — FAISS-powered sub-second similarity search
- 🔧 **Configurable** — Adjust chunk sizes, overlap, top-K results, and more
- 💾 **Persistent Storage** — FAISS index and metadata saved to disk

## 🏗️ Architecture

```
Documents → Document Loader → Text Chunker → Embeddings (MiniLM) → FAISS Vector Store
                                                                            ↓
User Query → Embed Query → Semantic Search → Context Assembly → MiMo LLM → Answer + Citations
```

### Components

| Component | Technology | Purpose |
|-----------|------------|---------|
| LLM | Xiaomi MiMo v2 Pro | Answer generation with reasoning |
| Embeddings | sentence-transformers (MiniLM-L6-v2) | Text → 384-dim vectors |
| Vector DB | FAISS (Facebook AI Similarity Search) | Efficient similarity search |
| PDF Parser | PyPDF2 | Extract text from PDF files |
| HTML Parser | BeautifulSoup4 | Clean HTML to plain text |
| Web UI | Gradio | Interactive web interface |
| CLI | Rich | Beautiful terminal output |

## 📦 Installation

```bash
git clone https://github.com/renaxxyz/mimo-knowledge-engine.git
cd mimo-knowledge-engine
pip install -r requirements.txt
```

## 🔧 Configuration

### Option 1: Environment Variables
```bash
export MIMO_API_KEY="your-mimo-api-key"
export MIMO_BASE_URL="https://api.xiaomimimo.com/v1"
export MIMO_MODEL="mimo-v2-pro"
```

### Option 2: .env File
```bash
cp .env.example .env
# Edit .env with your credentials
```

### Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `MIMO_API_KEY` | `sk-mimo` | Your MiMo API key |
| `MIMO_BASE_URL` | `https://api.xiaomimimo.com/v1` | MiMo API endpoint |
| `MIMO_MODEL` | `mimo-v2-pro` | Model name (pro or flash) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K` | `5` | Number of search results |

## 💻 Usage

### CLI Commands

```bash
# Index documents from a directory
python3 cli.py index ./data/docs/

# Ask a question
python3 cli.py ask "What is RAG and how does it work?"

# Semantic search
python3 cli.py search "neural network architecture"

# Interactive chat mode
python3 cli.py chat

# View statistics
python3 cli.py stats

# Clear knowledge base
python3 cli.py clear
```

### Python API

```python
from src.core.rag_engine import RAGEngine
from src.core.mimo_client import MiMoClient

# RAG Engine
engine = RAGEngine()
engine.index_directory("./documents/")
result = engine.ask("What is machine learning?")
print(result["answer"])
print(result["sources"])

# Direct MiMo Client
client = MiMoClient()
summary = client.summarize("Long text...", max_length=100)
entities = client.extract_entities("Apple Inc. was founded by Steve Jobs.")
translated = client.translate("Hello!", target_language="Japanese")
```

### Web UI

```bash
python3 web_app.py
# Open http://localhost:7860
```

Features:
- 💬 **Chat Tab** — Ask questions with source citations
- 📥 **Index Tab** — Upload and index documents
- 🔍 **Search Tab** — Semantic search across documents
- 📊 **Stats Tab** — Knowledge base statistics

## 📚 API Reference

See [docs/API.md](docs/API.md) for detailed API documentation.

## 🏛️ Architecture Details

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for system architecture.

## 📖 Usage Guide

See [docs/USAGE.md](docs/USAGE.md) for detailed usage instructions.

## 🧪 Testing

```bash
python3 tests/test_core.py
```

## 📁 Project Structure

```
mimo-knowledge-engine/
├── README.md                    # This file
├── LICENSE                      # MIT License
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── .env.example                 # Configuration template
├── cli.py                       # CLI interface
├── web_app.py                   # Gradio web UI
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── document_loader.py   # Multi-format document loader
│   │   ├── chunker.py           # Text chunking with overlap
│   │   ├── vector_store.py      # FAISS vector storage
│   │   ├── rag_engine.py        # RAG pipeline orchestrator
│   │   └── mimo_client.py       # MiMo API client wrapper
│   └── utils/
│       ├── __init__.py
│       └── config.py            # Configuration management
├── data/
│   ├── docs/                    # Sample documents
│   ├── embeddings/              # Cached embeddings
│   └── db/                      # FAISS index storage
├── docs/
│   ├── API.md                   # API reference
│   ├── ARCHITECTURE.md          # System architecture
│   └── USAGE.md                 # Usage guide
├── tests/
│   └── test_core.py             # Core tests
└── examples/
    ├── basic_usage.py           # Basic RAG usage
    └── mimo_client_demo.py      # MiMo API examples
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Xiaomi MiMo Team** — For the powerful MiMo v2 Pro API
- **Facebook Research** — For FAISS vector similarity search
- **sentence-transformers** — For high-quality embedding models
- **Gradio** — For the intuitive web UI framework

---

**Built with ❤️ using Xiaomi MiMo API**
