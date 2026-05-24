#!/usr/bin/env python3
"""Example: Programmatic API usage of MiMo Knowledge Engine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.mimo_client import MiMoClient


def main():
    """Demonstrate MiMo Client capabilities."""
    client = MiMoClient()

    print("🧠 MiMo Client API Examples")
    print("=" * 50)

    # 1. Health check
    print("\n1️⃣ Health Check:")
    health = client.health_check()
    print(f"   Status: {health['status']}")
    print(f"   Model: {health['model']}")

    # 2. Chat
    print("\n2️⃣ Chat Completion:")
    response = client.chat([
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Explain quantum computing in 3 sentences."},
    ])
    print(f"   Response: {response[:200]}")

    # 3. Summarize
    print("\n3️⃣ Text Summarization:")
    long_text = """
    Machine learning is a branch of artificial intelligence that focuses on building
    applications that learn from data and improve their accuracy over time without
    being programmed to do so. In data science, an algorithm is a sequence of
    statistical processing steps. In machine learning, algorithms are trained to
    find patterns and features in massive amounts of data in order to make decisions
    and predictions based on new data.
    """
    summary = client.summarize(long_text, max_length=30)
    print(f"   Summary: {summary[:200]}")

    # 4. Entity extraction
    print("\n4️⃣ Entity Extraction:")
    entities = client.extract_entities(
        "Apple Inc. was founded by Steve Jobs in Cupertino, California on April 1, 1976."
    )
    print(f"   Entities: {entities[:200]}")

    # 5. Translation
    print("\n5️⃣ Translation:")
    translated = client.translate("Hello, how are you?", target_language="Japanese")
    print(f"   Japanese: {translated[:100]}")

    print("\n" + "=" * 50)
    print("✅ All examples completed!")


if __name__ == "__main__":
    main()
