# RAG: Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) is a technique that enhances large language models (LLMs) by retrieving relevant documents from a knowledge base before generating a response.

## How RAG Works

1. **Document Indexing**: Documents are split into chunks and converted to vector embeddings
2. **Retrieval**: When a query comes in, it's embedded and the most similar document chunks are retrieved
3. **Generation**: The retrieved context is injected into the LLM prompt along with the query
4. **Response**: The LLM generates an answer grounded in the retrieved information

## Benefits of RAG

- **Reduces hallucination** — LLM answers are grounded in real documents
- **Up-to-date knowledge** — Add new documents without retraining
- **Source attribution** — Can cite which documents informed the answer
- **Cost-effective** — No need to fine-tune large models
- **Domain-specific** — Build specialized knowledge bases for any field

## Key Components

### Vector Database
Stores document embeddings for efficient similarity search:
- FAISS (Facebook AI Similarity Search)
- ChromaDB
- Pinecone
- Weaviate
- Milvus

### Embedding Models
Convert text to dense vector representations:
- all-MiniLM-L6-v2 (fast, good quality)
- text-embedding-ada-002 (OpenAI)
- BGE models (BAAI)
- E5 models (Microsoft)

### Chunking Strategies
- Fixed-size chunks with overlap
- Semantic chunking (by paragraph/section)
- Recursive character splitting
- Document-aware chunking (respect structure)

## RAG vs Fine-tuning

| Aspect | RAG | Fine-tuning |
|--------|-----|-------------|
| Knowledge update | Instant (add docs) | Requires retraining |
| Cost | Low | High |
| Hallucination | Lower (grounded) | Can still hallucinate |
| Domain expertise | Good with good docs | Excellent with enough data |
| Latency | Slightly higher | Lower |
