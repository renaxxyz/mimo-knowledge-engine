# MiMo Knowledge Engine — Usage Guide

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API
```bash
# Option A: Environment variables
export MIMO_API_KEY="your-api-key"
export MIMO_BASE_URL="https://api.xiaomimimo.com/v1"

# Option B: .env file
cp .env.example .env
# Edit .env with your credentials
```

### 3. Index Documents
```bash
# CLI
python3 cli.py index ./data/docs/

# Python
from src.core.rag_engine import RAGEngine
engine = RAGEngine()
engine.index_directory("./my-documents/")
```

### 4. Ask Questions
```bash
# CLI
python3 cli.py ask "What is RAG?"

# Python
result = engine.ask("What is RAG?")
print(result["answer"])
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `python3 cli.py index <path>` | Index file or directory |
| `python3 cli.py ask <question>` | Ask a question |
| `python3 cli.py search <query>` | Semantic search |
| `python3 cli.py chat` | Interactive chat mode |
| `python3 cli.py stats` | Show KB statistics |
| `python3 cli.py clear` | Clear knowledge base |

## Web UI

```bash
python3 web_app.py
# Open http://localhost:7860
```

Features:
- 💬 Chat tab — Ask questions with source citations
- 📥 Index tab — Upload and index documents
- 🔍 Search tab — Semantic search
- 📊 Stats tab — Knowledge base statistics

## Advanced Usage

### Custom Embedding Model
```python
store = VectorStore(embedding_model="BAAI/bge-small-en-v1.5")
```

### Adjust Chunk Parameters
```python
chunker = TextChunker(chunk_size=1024, overlap=128)
```

### Programmatic API
```python
from src.core.mimo_client import MiMoClient

client = MiMoClient()
summary = client.summarize("Long text...")
entities = client.extract_entities("Text with entities...")
translated = client.translate("Hello", target_language="Chinese")
```
