#!/usr/bin/env python3
"""MiMo Knowledge Engine — Web UI (Gradio)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
from src.core.rag_engine import RAGEngine
from src.utils.config import Config

Config.ensure_dirs()
engine = RAGEngine()
engine.load_existing()


def index_files(files):
    """Index uploaded files."""
    if not files:
        return "❌ No files uploaded"

    results = []
    for file in files:
        try:
            result = engine.index_file(file.name)
            results.append(f"✅ {Path(file.name).name}: {result['chunks']} chunks")
        except Exception as e:
            results.append(f"❌ {Path(file.name).name}: {e}")

    return "\n".join(results)


def ask_question(question, history):
    """Ask a question and return answer with sources."""
    if not question.strip():
        return history, ""

    result = engine.ask(question)

    # Format answer with sources
    answer = result["answer"]
    if result["sources"]:
        answer += "\n\n---\n**📚 Sources:**\n"
        for src in result["sources"]:
            answer += f"- {src['label']} {src['filename']} (score: {src['relevance_score']})\n"

    history.append((question, answer))
    return history, ""


def search_docs(query):
    """Search documents."""
    if not query.strip():
        return "Enter a search query"

    results = engine.search(query, top_k=10)
    if not results:
        return "No results found"

    output = []
    for i, r in enumerate(results, 1):
        output.append(f"**[{i}] {r['filename']}** (score: {r['score']})")
        output.append(f"{r['text']}\n")

    return "\n".join(output)


def get_stats():
    """Get knowledge base stats."""
    stats = engine.stats()
    return (
        f"📊 **Knowledge Base Statistics**\n\n"
        f"- Total Chunks: {stats['total_chunks']}\n"
        f"- Total Documents: {stats['total_documents']}\n"
        f"- Embedding Model: {stats['embedding_model']}\n"
        f"- Dimension: {stats['dimension']}\n"
        f"- Sources: {', '.join(stats['sources'][:10]) if stats['sources'] else 'None'}"
    )


def clear_kb():
    """Clear knowledge base."""
    engine.clear()
    return "🗑️ Knowledge base cleared!"


# Build Gradio UI
with gr.Blocks(
    title="🧠 MiMo Knowledge Engine",
    theme=gr.themes.Soft(),
    css="""
    .container { max-width: 900px; margin: auto; }
    .header { text-align: center; margin-bottom: 20px; }
    """
) as app:

    gr.Markdown(
        "# 🧠 MiMo Knowledge Engine\n"
        "*RAG-based Knowledge Base powered by Xiaomi MiMo*",
        elem_classes="header"
    )

    with gr.Tabs():
        # Tab 1: Chat
        with gr.Tab("💬 Chat"):
            chatbot = gr.Chatbot(height=400)
            with gr.Row():
                msg = gr.Textbox(
                    placeholder="Ask a question about your documents...",
                    scale=4,
                    show_label=False
                )
                ask_btn = gr.Button("Send", variant="primary", scale=1)

            ask_btn.click(ask_question, [msg, chatbot], [chatbot, msg])
            msg.submit(ask_question, [msg, chatbot], [chatbot, msg])

        # Tab 2: Index Documents
        with gr.Tab("📥 Index"):
            gr.Markdown("### Upload Documents\nSupport: PDF, TXT, Markdown, HTML")
            file_upload = gr.File(
                file_count="multiple",
                file_types=[".pdf", ".txt", ".md", ".html", ".htm"]
            )
            index_btn = gr.Button("📥 Index Files", variant="primary")
            index_output = gr.Textbox(label="Result", lines=5)
            index_btn.click(index_files, [file_upload], [index_output])

        # Tab 3: Search
        with gr.Tab("🔍 Search"):
            search_input = gr.Textbox(label="Search Query")
            search_btn = gr.Button("🔍 Search", variant="primary")
            search_output = gr.Markdown()
            search_btn.click(search_docs, [search_input], [search_output])

        # Tab 4: Stats
        with gr.Tab("📊 Stats"):
            stats_btn = gr.Button("📊 Refresh Stats")
            stats_output = gr.Markdown()
            stats_btn.click(get_stats, [], [stats_output])
            clear_btn = gr.Button("🗑️ Clear Knowledge Base", variant="stop")
            clear_output = gr.Textbox(label="Result")
            clear_btn.click(clear_kb, [], [clear_output])


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
