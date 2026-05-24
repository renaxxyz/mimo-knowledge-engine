#!/usr/bin/env python3
"""Example: Index documents and ask questions using MiMo Knowledge Engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.rag_engine import RAGEngine


def main():
    # Initialize engine
    engine = RAGEngine()

    # Index sample documents
    print("📥 Indexing documents...")
    result = engine.index_directory("data/docs/")
    print(f"   Indexed: {result}\n")

    # Ask questions
    questions = [
        "What is RAG and how does it work?",
        "What are the main types of machine learning?",
        "What is MiMo and what can it do?",
    ]

    for q in questions:
        print(f"\n❓ Question: {q}")
        print("-" * 40)

        result = engine.ask(q)
        print(f"💬 Answer: {result['answer'][:300]}...")
        print(f"📚 Sources: {len(result['sources'])} references")

        for src in result["sources"][:3]:
            print(f"   - {src['label']} {src['filename']} (score: {src['relevance_score']})")


if __name__ == "__main__":
    main()
