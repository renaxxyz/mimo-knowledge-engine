"""Tests for MiMo Knowledge Engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.document_loader import DocumentLoader, Document
from src.core.chunker import TextChunker, Chunk
from src.core.mimo_client import MiMoClient


def test_document_loader():
    """Test document loading."""
    print("🧪 Testing DocumentLoader...")

    # Test loading a real file
    doc = DocumentLoader.load_file("data/docs/machine_learning_basics.md")
    assert isinstance(doc, Document)
    assert len(doc.content) > 0
    assert doc.metadata["filename"] == "machine_learning_basics.md"
    print(f"  ✅ Loaded: {doc.doc_id} ({len(doc.content)} chars)")

    # Test loading directory
    docs = DocumentLoader.load_directory("data/docs/")
    assert len(docs) >= 3
    print(f"  ✅ Directory: {len(docs)} documents loaded")


def test_text_chunker():
    """Test text chunking."""
    print("\n🧪 Testing TextChunker...")

    chunker = TextChunker(chunk_size=200, overlap=50)
    doc = Document(
        content="First paragraph with enough text to be meaningful.\n\nSecond paragraph continues here with more content.\n\nThird paragraph adds even more information about the topic.\n\nFourth paragraph concludes the document with final thoughts.",
        metadata={"source": "test", "filename": "test.txt", "doc_id": "test001"},
    )

    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)
    print(f"  ✅ Chunked into {len(chunks)} chunks")
    for i, c in enumerate(chunks):
        print(f"     Chunk {i}: {len(c.text)} chars — {c.text[:50]}...")


def test_mimo_client():
    """Test MiMo API client initialization."""
    print("\n🧪 Testing MiMoClient...")

    client = MiMoClient()
    assert client.model == "mimo-v2-pro"
    assert client.base_url == "https://api.xiaomimimo.com/v1"
    print(f"  ✅ Client initialized: model={client.model}, url={client.base_url}")


def test_chunk_ids():
    """Test that chunk IDs are unique."""
    print("\n🧪 Testing Chunk IDs...")

    chunker = TextChunker(chunk_size=100, overlap=20)
    doc = Document(
        content="A" * 500 + "\n\n" + "B" * 500,
        metadata={"source": "test", "filename": "test.txt", "doc_id": "test002"},
    )

    chunks = chunker.chunk_document(doc)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs should be unique"
    print(f"  ✅ {len(chunks)} unique chunk IDs")


if __name__ == "__main__":
    print("=" * 50)
    print("🧠 MiMo Knowledge Engine — Test Suite")
    print("=" * 50)

    test_document_loader()
    test_text_chunker()
    test_mimo_client()
    test_chunk_ids()

    print("\n" + "=" * 50)
    print("✅ All tests passed!")
    print("=" * 50)
