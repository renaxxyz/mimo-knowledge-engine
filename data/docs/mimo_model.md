# Xiaomi MiMo Model

MiMo is Xiaomi's large language model series designed for advanced reasoning and code generation tasks.

## MiMo v2.5 Pro

The latest version of MiMo features:
- Enhanced reasoning capabilities
- Improved code generation
- Better instruction following
- Support for multiple languages
- Context window up to 128K tokens

## Architecture

MiMo uses a Transformer-based architecture with:
- Multi-head attention mechanism
- Rotary Position Embeddings (RoPE)
- Group Query Attention (GQA)
- RMSNorm for training stability

## Use Cases

1. **Code Generation** — Write, debug, and explain code
2. **Data Analysis** — Process and analyze structured data
3. **Knowledge Q&A** — Answer questions from documents
4. **Creative Writing** — Generate stories, articles, marketing copy
5. **Translation** — Multi-language translation
6. **Summarization** — Condense long documents

## API Usage

MiMo is accessible via OpenAI-compatible API:

```python
from openai import OpenAI

client = OpenAI(
    api_key="your-key",
    base_url="http://127.0.0.1:20128/v1"
)

response = client.chat.completions.create(
    model="xiaomi-tokenplan/mimo-v2.5-pro",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
)
```
