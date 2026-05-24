# MiMo Knowledge Engine — API Reference

## Core Classes

### `RAGEngine`
Main orchestrator for the RAG pipeline.

```python
from src.core.rag_engine import RAGEngine

engine = RAGEngine()

# Index documents
engine.index_file("path/to/document.pdf")
engine.index_directory("path/to/docs/")

# Ask questions with citations
result = engine.ask("What is machine learning?")
print(result["answer"])     # LLM answer with [Source N] citations
print(result["sources"])    # List of source documents

# Search without generation
results = engine.search("neural network", top_k=5)

# Knowledge base management
engine.load_existing()  # Load from disk
engine.clear()          # Clear all data
engine.stats()          # Get statistics
```

### `MiMoClient`
Direct wrapper for Xiaomi MiMo API.

```python
from src.core.mimo_client import MiMoClient

client = MiMoClient(
    api_key="your-key",
    base_url="https://api.xiaomimimo.com/v1",
    model="mimo-v2-pro"
)

# Chat completion
response = client.chat([
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"}
])

# Analysis
result = client.analyze("Some text", task="summarize")

# Utilities
summary = client.summarize(long_text, max_length=100)
entities = client.extract_entities(text)
translated = client.translate(text, target_language="French")
questions = client.generate_questions(text, count=5)
health = client.health_check()
```

### `DocumentLoader`
Load documents from files and directories.

```python
from src.core.document_loader import DocumentLoader

# Single file
doc = DocumentLoader.load_file("document.pdf")
print(doc.content, doc.metadata)

# Directory
docs = DocumentLoader.load_directory("./documents/")
```

**Supported formats:** `.txt`, `.md`, `.html`, `.htm`, `.pdf`

### `TextChunker`
Split documents into overlapping chunks.

```python
from src.core.chunker import TextChunker

chunker = TextChunker(chunk_size=512, overlap=64)
chunks = chunker.chunk_document(document)

for chunk in chunks:
    print(chunk.chunk_id, len(chunk.text))
```

### `VectorStore`
FAISS-based vector storage with sentence-transformers.

```python
from src.core.vector_store import VectorStore

store = VectorStore(embedding_model="all-MiniLM-L6-v2")

# Add chunks
store.add_chunks(chunks)

# Search
results = store.search("query", top_k=5)
for metadata, score in results:
    print(f"{score:.4f}: {metadata['text'][:100]}")

# Persistence
store.save()
store.load()
store.clear()
store.stats()
```

## Configuration

All configuration via environment variables or `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `MIMO_API_KEY` | `sk-mimo` | MiMo API key |
| `MIMO_BASE_URL` | `https://api.xiaomimimo.com/v1` | API endpoint |
| `MIMO_MODEL` | `mimo-v2-pro` | Model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K` | `5` | Default search results |
