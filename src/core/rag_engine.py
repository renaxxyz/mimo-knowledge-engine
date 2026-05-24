"""RAG Engine — orchestrates retrieval + generation with MiMo."""
from typing import List, Dict, Any, Optional
from openai import OpenAI

from ..utils.config import Config
from .document_loader import DocumentLoader, Document
from .chunker import TextChunker, Chunk
from .vector_store import VectorStore


class RAGEngine:
    """Main RAG pipeline: index → retrieve → generate with citations."""

    SYSTEM_PROMPT = """You are MiMo Knowledge Engine — an AI assistant that answers questions based on provided context documents.

RULES:
1. Answer ONLY based on the provided context. If the context doesn't contain the answer, say "I don't have enough information in the knowledge base to answer this."
2. Always cite your sources using [Source N] notation where N matches the source number.
3. Be concise but thorough.
4. If multiple sources are relevant, cite all of them.
5. Answer in the same language as the question."""

    def __init__(self):
        self.vector_store = VectorStore()
        self.chunker = TextChunker(
            chunk_size=Config.CHUNK_SIZE,
            overlap=Config.CHUNK_OVERLAP
        )
        self.client = OpenAI(
            api_key=Config.MIMO_API_KEY,
            base_url=Config.MIMO_BASE_URL
        )

    def index_file(self, file_path: str) -> Dict[str, Any]:
        """Index a single file."""
        doc = DocumentLoader.load_file(file_path)
        return self._index_documents([doc])

    def index_directory(self, dir_path: str) -> Dict[str, Any]:
        """Index all files in a directory."""
        docs = DocumentLoader.load_directory(dir_path)
        if not docs:
            return {"status": "empty", "message": "No documents found"}
        return self._index_documents(docs)

    def _index_documents(self, documents: List[Document]) -> Dict[str, Any]:
        """Process and index documents."""
        chunks = self.chunker.chunk_documents(documents)
        self.vector_store.add_chunks(chunks)
        self.vector_store.save()

        return {
            "status": "success",
            "documents": len(documents),
            "chunks": len(chunks),
            "sources": [d.metadata.get("filename", "unknown") for d in documents],
        }

    def ask(self, question: str, top_k: int = None) -> Dict[str, Any]:
        """Ask a question and get an answer with citations."""
        # Retrieve relevant chunks
        results = self.vector_store.search(question, top_k=top_k)

        if not results:
            return {
                "answer": "The knowledge base is empty. Please index some documents first.",
                "sources": [],
                "query": question,
            }

        # Build context with source labels
        context_parts = []
        sources = []
        seen_texts = set()

        for i, (meta, score) in enumerate(results, 1):
            text = meta["text"]
            if text in seen_texts:
                continue
            seen_texts.add(text)

            source_label = f"[Source {i}]"
            source_info = f"({meta.get('filename', 'unknown')}, chunk {meta.get('chunk_index', '?')})"
            context_parts.append(f"{source_label} {source_info}\n{text}")

            sources.append({
                "label": source_label,
                "filename": meta.get("filename", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "relevance_score": round(score, 4),
                "excerpt": text[:200] + "..." if len(text) > 200 else text,
            })

        context = "\n\n---\n\n".join(context_parts)

        # Generate answer with MiMo
        user_prompt = f"""Context documents:
{context}

Question: {question}

Answer the question based on the context above. Cite sources using [Source N] notation."""

        try:
            response = self.client.chat.completions.create(
                model=Config.MIMO_MODEL,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1024,
            )
            answer = response.choices[0].message.content
        except Exception as e:
            answer = f"Error calling MiMo API: {e}"

        return {
            "answer": answer,
            "sources": sources,
            "query": question,
        }

    def search(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """Search for similar chunks without generation."""
        results = self.vector_store.search(query, top_k=top_k)
        return [
            {
                "text": meta["text"][:300],
                "filename": meta.get("filename", "unknown"),
                "score": round(score, 4),
            }
            for meta, score in results
        ]

    def load_existing(self) -> bool:
        """Load existing vector store from disk."""
        return self.vector_store.load()

    def clear(self):
        """Clear the knowledge base."""
        self.vector_store.clear()

    def stats(self) -> Dict[str, Any]:
        """Get knowledge base statistics."""
        return self.vector_store.stats()
