"""Text chunker — split documents into overlapping chunks."""
from typing import List, Dict, Any
from .document_loader import Document


class Chunk:
    """Represents a text chunk with metadata."""

    def __init__(self, text: str, metadata: Dict[str, Any], chunk_index: int):
        self.text = text
        self.metadata = {**metadata, "chunk_index": chunk_index}
        self.chunk_id = f"{metadata.get('doc_id', 'unknown')}_{chunk_index}"

    def __repr__(self):
        return f"Chunk(id={self.chunk_id}, len={len(self.text)})"


class TextChunker:
    """Split text into overlapping chunks for embedding."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """Split a document into chunks."""
        text = doc.content.strip()
        if not text:
            return []

        # Split by paragraphs first, then by sentences if needed
        chunks = []
        current_text = ""
        chunk_index = 0

        paragraphs = text.split("\n\n")

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If adding this paragraph exceeds chunk size, save current and start new
            if len(current_text) + len(para) > self.chunk_size and current_text:
                chunks.append(Chunk(
                    text=current_text.strip(),
                    metadata={**doc.metadata, "doc_id": doc.doc_id},
                    chunk_index=chunk_index
                ))
                chunk_index += 1
                # Keep overlap from end of previous chunk
                words = current_text.split()
                overlap_text = " ".join(words[-self.overlap:]) if len(words) > self.overlap else ""
                current_text = overlap_text + " " + para
            else:
                current_text = (current_text + "\n\n" + para).strip() if current_text else para

        # Don't forget the last chunk
        if current_text.strip():
            chunks.append(Chunk(
                text=current_text.strip(),
                metadata={**doc.metadata, "doc_id": doc.doc_id},
                chunk_index=chunk_index
            ))

        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Chunk multiple documents."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks
