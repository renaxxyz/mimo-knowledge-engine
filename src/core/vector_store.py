"""Vector store — FAISS-based embedding storage and retrieval."""
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import faiss
from sentence_transformers import SentenceTransformer

from ..utils.config import Config
from .chunker import Chunk


class VectorStore:
    """FAISS vector store with sentence-transformers embeddings."""

    def __init__(self, embedding_model: str = None):
        self.embedding_model_name = embedding_model or Config.EMBEDDING_MODEL
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.metadata: List[Dict[str, Any]] = []
        self.dimension = Config.EMBEDDING_DIM

    def _load_model(self):
        """Lazy-load the embedding model."""
        if self.model is None:
            print(f"📦 Loading embedding model: {self.embedding_model_name}")
            self.model = SentenceTransformer(self.embedding_model_name)
            self.dimension = self.model.get_embedding_dimension()
            print(f"✅ Embedding model loaded (dim={self.dimension})")

    def _ensure_index(self):
        """Create FAISS index if not exists."""
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine after normalization)

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to normalized embeddings."""
        self._load_model()
        embeddings = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.array(embeddings, dtype="float32")

    def add_chunks(self, chunks: List[Chunk]):
        """Add chunks to the vector store."""
        self._load_model()
        self._ensure_index()

        texts = [c.text for c in chunks]
        embeddings = self.encode(texts)

        self.index.add(embeddings)

        for chunk in chunks:
            self.metadata.append({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source": chunk.metadata.get("source", ""),
                "filename": chunk.metadata.get("filename", ""),
                "chunk_index": chunk.metadata.get("chunk_index", 0),
            })

        print(f"✅ Added {len(chunks)} chunks to vector store (total: {self.index.ntotal})")

    def search(self, query: str, top_k: int = None) -> List[Tuple[Dict[str, Any], float]]:
        """Search for similar chunks. Returns list of (metadata, score)."""
        self._load_model()
        self._ensure_index()

        if self.index.ntotal == 0:
            return []

        top_k = top_k or Config.TOP_K
        top_k = min(top_k, self.index.ntotal)

        query_embedding = self.encode([query])
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for missing results
                results.append((self.metadata[idx], float(score)))

        return results

    def save(self):
        """Persist index and metadata to disk."""
        Config.ensure_dirs()

        if self.index is not None:
            faiss.write_index(self.index, str(Config.FAISS_INDEX_PATH))
            print(f"💾 FAISS index saved ({self.index.ntotal} vectors)")

        with open(Config.METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
            print(f"💾 Metadata saved ({len(self.metadata)} entries)")

    def load(self) -> bool:
        """Load index and metadata from disk."""
        if not Config.FAISS_INDEX_PATH.exists():
            return False

        self._load_model()
        self.index = faiss.read_index(str(Config.FAISS_INDEX_PATH))

        if Config.METADATA_PATH.exists():
            with open(Config.METADATA_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        print(f"📂 Loaded vector store ({self.index.ntotal} vectors, {len(self.metadata)} entries)")
        return True

    def clear(self):
        """Clear the vector store."""
        self.index = None
        self.metadata = []
        if Config.FAISS_INDEX_PATH.exists():
            Config.FAISS_INDEX_PATH.unlink()
        if Config.METADATA_PATH.exists():
            Config.METADATA_PATH.unlink()
        print("🗑️ Vector store cleared")

    def stats(self) -> Dict[str, Any]:
        """Get store statistics."""
        sources = set()
        for m in self.metadata:
            sources.add(m.get("filename", "unknown"))

        return {
            "total_chunks": self.index.ntotal if self.index else 0,
            "total_documents": len(sources),
            "sources": list(sources),
            "embedding_model": self.embedding_model_name,
            "dimension": self.dimension,
        }
