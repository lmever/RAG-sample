from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from rag.chunking.chunker import build_chunks
from rag.config import ConfigLoader
from rag.ingestion.pipeline import ingest_documents
from rag.logging_setup import setup_logging
from rag.retrieval.hybrid_retriever import HybridRetriever
from rag.retrieval.indexer import build_indices, index_status


def _force_utf8() -> None:
    # Windows consoles default to GBK/cp936, which mangles Chinese output.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


_force_utf8()

app = typer.Typer(help="Enterprise RAG core pipeline")
index_app = typer.Typer(help="Index operations")
app.add_typer(index_app, name="index")
console = Console()


@app.callback()
def main(config_path: str = typer.Option("config.yaml", help="Path to config.yaml")) -> None:
    ConfigLoader(config_path)
    setup_logging()


@app.command()
def ingest(
    path: Optional[Path] = typer.Option(None, help="Raw PDF/DOCX directory"),
    reset: bool = typer.Option(False, help="Reprocess already ingested documents"),
) -> None:
    config = ConfigLoader()
    cleaned = ingest_documents(raw_dir=path, reset=reset, config=config)
    chunks = build_chunks(config=config)
    console.print(f"[green]Ingested {len(cleaned)} documents and wrote {len(chunks)} chunks.[/green]")


@index_app.command("build")
def index_build() -> None:
    build_indices(ConfigLoader())
    console.print("[green]Indexes built.[/green]")


@index_app.command("status")
def status() -> None:
    data = index_status(ConfigLoader())
    table = Table(title="RAG Index Status")
    table.add_column("Item")
    table.add_column("Value")
    for key, value in data.items():
        table.add_row(key, str(value))
    console.print(table)


@index_app.command("search")
def search(query: str, top_k: int = typer.Option(5, help="Number of results")) -> None:
    retriever = HybridRetriever(ConfigLoader()).load()
    results = retriever.retrieve(query, top_k=top_k)
    for idx, result in enumerate(results, start=1):
        console.print(f"[bold][{idx}] score={result.score:.4f} source={result.metadata.get('source')} page={result.metadata.get('page')}[/bold]")
        console.print(result.text[:500] + ("..." if len(result.text) > 500 else ""))
        console.print()


@app.command()
def ask(
    question: str,
    session: str = typer.Option("default", help="Conversation session id"),
    show_sources: bool = typer.Option(True, help="Print source list"),
) -> None:
    """Single-shot question (non-interactive, script friendly)."""
    from rag.agent.graph import ask as run_ask

    result = run_ask(question, session_id=session)
    console.print(Markdown(result["answer"]))
    if show_sources and result.get("sources"):
        console.print("\n[dim]Sources:[/dim]")
        for idx, source in enumerate(result["sources"], start=1):
            page = f" p.{source['page']}" if source.get("page") else ""
            console.print(f"[dim][{idx}] {source.get('source')}{page}[/dim]")


@app.command()
def chat(session: str = typer.Option("default", help="Conversation session id")) -> None:
    from rag.agent.graph import ask

    console.print("[bold green]Enterprise RAG chat[/bold green] (/exit to quit, /reset to reset session label)")
    current_session = session
    while True:
        question = console.input(f"[bold cyan]{current_session}>[/bold cyan] ").strip()
        if question in {"/exit", "exit", "quit"}:
            break
        if question == "/reset":
            current_session = "default"
            console.print("Session reset to default.")
            continue
        if not question:
            continue
        try:
            result = ask(question, session_id=current_session)
            console.print(Markdown(result["answer"]))
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/red]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI server."""
    from rag.api.server import run

    console.print(f"[green]Starting RAG API on http://{host}:{port}[/green]")
    run(host=host, port=port)


@app.command()
def evaluate(
    dataset: Optional[Path] = typer.Option(None, help="Gold QA JSONL path"),
    k: int = typer.Option(5, help="Recall@k cutoff"),
    no_judge: bool = typer.Option(False, help="Skip LLM faithfulness judge (no API calls)"),
) -> None:
    """Run retrieval + faithfulness evaluation."""
    from rag.evaluation.runner import run_evaluation

    summary = run_evaluation(
        dataset_path=dataset, k=k, use_judge=not no_judge, config=ConfigLoader()
    )
    table = Table(title="RAG Evaluation Summary")
    table.add_column("Metric")
    table.add_column("Score")
    table.add_row("Samples", str(summary.n))
    table.add_row(f"Recall@{summary.k}", f"{summary.recall_at_k:.3f}")
    table.add_row("MRR", f"{summary.mrr:.3f}")
    table.add_row("Faithfulness", f"{summary.faithfulness:.3f}")
    table.add_row("Refusal accuracy", f"{summary.refusal_accuracy:.3f}")
    console.print(table)


@app.command()
def inspect_config() -> None:
    console.print(json.dumps(ConfigLoader().as_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
