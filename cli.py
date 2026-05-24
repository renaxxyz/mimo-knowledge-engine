#!/usr/bin/env python3
"""MiMo Knowledge Engine — CLI Interface."""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich import box

from src.core.rag_engine import RAGEngine
from src.utils.config import Config

console = Console()

BANNER = """
🧠 MiMo Knowledge Engine v1.0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RAG-based Knowledge Base powered by Xiaomi MiMo
"""


def init_engine() -> RAGEngine:
    """Initialize RAG engine and load existing index."""
    Config.ensure_dirs()
    engine = RAGEngine()
    if engine.load_existing():
        stats = engine.stats()
        console.print(f"📂 Loaded existing knowledge base: {stats['total_chunks']} chunks from {stats['total_documents']} documents\n")
    return engine


def cmd_index(engine: RAGEngine, path: str):
    """Index documents from a file or directory."""
    target = Path(path)
    if not target.exists():
        console.print(f"[red]❌ Path not found: {path}[/red]")
        return

    console.print(f"\n📥 Indexing: {path}\n")

    if target.is_file():
        result = engine.index_file(path)
    else:
        result = engine.index_directory(path)

    if result["status"] == "success":
        console.print(Panel(
            f"✅ Indexed [bold]{result['documents']}[/bold] documents → [bold]{result['chunks']}[/bold] chunks\n"
            f"📄 Sources: {', '.join(result['sources'])}",
            title="Index Complete",
            border_style="green"
        ))
    else:
        console.print(f"[yellow]⚠️ {result.get('message', 'No documents indexed')}[/yellow]")


def cmd_ask(engine: RAGEngine, question: str):
    """Ask a question to the knowledge base."""
    console.print(f"\n🔍 Searching knowledge base...\n")

    result = engine.ask(question)

    # Display answer
    console.print(Panel(
        Markdown(result["answer"]),
        title="💬 Answer",
        border_style="blue"
    ))

    # Display sources
    if result["sources"]:
        table = Table(title="📚 Sources", box=box.ROUNDED)
        table.add_column("Label", style="cyan", width=10)
        table.add_column("File", style="green")
        table.add_column("Score", style="yellow", justify="right")
        table.add_column("Excerpt", style="dim", max_width=50)

        for src in result["sources"]:
            table.add_row(
                src["label"],
                src["filename"],
                str(src["relevance_score"]),
                src["excerpt"][:80] + "..."
            )

        console.print(table)


def cmd_search(engine: RAGEngine, query: str):
    """Search for similar chunks."""
    results = engine.search(query)

    if not results:
        console.print("[yellow]No results found or knowledge base is empty.[/yellow]")
        return

    table = Table(title=f"🔍 Search Results: '{query}'", box=box.ROUNDED)
    table.add_column("#", style="cyan", width=3)
    table.add_column("File", style="green")
    table.add_column("Score", style="yellow", justify="right")
    table.add_column("Excerpt", style="dim", max_width=60)

    for i, r in enumerate(results, 1):
        table.add_row(str(i), r["filename"], str(r["score"]), r["text"][:100])

    console.print(table)


def cmd_chat(engine: RAGEngine):
    """Interactive chat mode."""
    console.print(Panel(
        "[bold cyan]Interactive Chat Mode[/bold cyan]\n"
        "Ask questions about your indexed documents.\n"
        "Type [bold]'quit'[/bold] to exit, [bold]'stats'[/bold] for info.",
        border_style="cyan"
    ))

    while True:
        try:
            question = Prompt.ask("\n[bold green]You[/bold green]")
        except (KeyboardInterrupt, EOFError):
            break

        if question.lower() in ("quit", "exit", "q"):
            break
        if question.lower() == "stats":
            stats = engine.stats()
            console.print(f"📊 Chunks: {stats['total_chunks']}, Documents: {stats['total_documents']}")
            continue
        if not question.strip():
            continue

        cmd_ask(engine, question)


def cmd_stats(engine: RAGEngine):
    """Show knowledge base statistics."""
    stats = engine.stats()

    table = Table(title="📊 Knowledge Base Stats", box=box.DOUBLE_EDGE)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Chunks", str(stats["total_chunks"]))
    table.add_row("Total Documents", str(stats["total_documents"]))
    table.add_row("Embedding Model", stats["embedding_model"])
    table.add_row("Embedding Dimension", str(stats["dimension"]))
    if stats["sources"]:
        table.add_row("Sources", ", ".join(stats["sources"][:10]))

    console.print(table)


def cmd_clear(engine: RAGEngine):
    """Clear the knowledge base."""
    engine.clear()
    console.print("[green]✅ Knowledge base cleared.[/green]")


def main():
    """Main CLI entry point."""
    console.print(BANNER)

    if len(sys.argv) < 2:
        console.print("[bold]Usage:[/bold]")
        console.print("  python cli.py index <path>    — Index documents")
        console.print("  python cli.py ask <question>  — Ask a question")
        console.print("  python cli.py search <query>  — Search documents")
        console.print("  python cli.py chat            — Interactive mode")
        console.print("  python cli.py stats           — Show statistics")
        console.print("  python cli.py clear            — Clear knowledge base")
        return

    engine = init_engine()
    command = sys.argv[1].lower()

    if command == "index":
        if len(sys.argv) < 3:
            console.print("[red]Usage: python cli.py index <path>[/red]")
            return
        cmd_index(engine, sys.argv[2])

    elif command == "ask":
        if len(sys.argv) < 3:
            console.print("[red]Usage: python cli.py ask <question>[/red]")
            return
        cmd_ask(engine, " ".join(sys.argv[2:]))

    elif command == "search":
        if len(sys.argv) < 3:
            console.print("[red]Usage: python cli.py search <query>[/red]")
            return
        cmd_search(engine, " ".join(sys.argv[2:]))

    elif command == "chat":
        cmd_chat(engine)

    elif command == "stats":
        cmd_stats(engine)

    elif command == "clear":
        cmd_clear(engine)

    else:
        console.print(f"[red]Unknown command: {command}[/red]")


if __name__ == "__main__":
    main()
