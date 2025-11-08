#!/usr/bin/env python3
"""Main entry point for KVKK RAG Pipeline.

This script provides a command-line interface for running the RAG pipeline
with different configurations and modes.
"""

import argparse
from pathlib import Path
from rich.console import Console

from src.config import ExperimentConfig
from src.pipeline import RAGPipeline, run_experiment_from_config
from src.llm import check_ollama_status

console = Console()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="KVKK RAG Pipeline - Experiment with different RAG configurations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  python main.py

  # Run with custom configuration
  python main.py --config experiments/my_config.yaml

  # Run evaluation only
  python main.py --evaluate-only

  # Interactive mode
  python main.py --interactive

  # Compare embeddings
  python main.py --compare-embeddings

  # Check Ollama status
  python main.py --check-ollama
        """
    )

    parser.add_argument(
        '--config',
        type=Path,
        default=Path('experiments/default_config.yaml'),
        help='Path to configuration YAML file (default: experiments/default_config.yaml)'
    )

    parser.add_argument(
        '--rebuild-vector-store',
        action='store_true',
        help='Force rebuild vector store even if it exists'
    )

    parser.add_argument(
        '--evaluate-only',
        action='store_true',
        help='Run evaluation only (skip pipeline setup if possible)'
    )

    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Enter interactive query mode after setup'
    )

    parser.add_argument(
        '--compare-embeddings',
        action='store_true',
        help='Compare different embedding models and quantizations'
    )

    parser.add_argument(
        '--check-ollama',
        action='store_true',
        help='Check Ollama installation and available models'
    )

    args = parser.parse_args()

    # Check Ollama status
    if args.check_ollama:
        check_ollama_status()
        return

    # Verify config file exists
    if not args.config.exists():
        console.print(f"[red]Configuration file not found: {args.config}[/red]")
        console.print("[yellow]Creating default configuration...[/yellow]\n")

        from src.config import DEFAULT_CONFIG
        args.config.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_CONFIG.to_yaml(args.config)

        console.print(f"[green]  ✓ Created {args.config}[/green]")
        console.print(f"\n[yellow]Please review the configuration and add PDF files to the 'data' directory[/yellow]\n")
        return

    # Run embedding comparison
    if args.compare_embeddings:
        from src.embeddings import EmbeddingManager
        from src.config import EmbeddingModel
        from src.document_processing import DocumentLoader

        console.print("\n[bold]Comparing Embedding Models[/bold]\n")

        # Load documents
        loader = DocumentLoader(data_dir=Path("data"))
        documents = loader.load_all_documents()

        if not documents:
            console.print("[red]No documents found. Please add PDF files to 'data' directory.[/red]")
            return

        # Get sample texts
        sample_texts = [doc.page_content[:500] for doc in documents[:20]]

        # Compare multilingual model
        console.print("[cyan]Testing Multilingual E5 Base...[/cyan]")
        EmbeddingManager.compare_quantization_levels(
            EmbeddingModel.MULTILINGUAL_E5_BASE.value,
            sample_texts,
        )

        return

    # Load configuration
    config = ExperimentConfig.from_yaml(args.config)

    # Create pipeline
    pipeline = RAGPipeline(config)

    # Run pipeline
    try:
        pipeline.run_full_pipeline(force_rebuild_vector_store=args.rebuild_vector_store)

        # Run evaluation
        if not args.evaluate_only:
            console.print("\n" + "="*70)
            console.print("[bold cyan]Running Evaluation[/bold cyan]")
            console.print("="*70 + "\n")

        results = pipeline.evaluate()

        # Run baseline if enabled
        if config.baseline.enabled and not args.evaluate_only:
            pipeline.run_baseline_comparison()

        # Interactive mode
        if args.interactive:
            pipeline.interactive_mode()

        console.print("\n[bold green]✓ Pipeline execution complete![/bold green]\n")

    except KeyboardInterrupt:
        console.print("\n\n[yellow]Interrupted by user[/yellow]\n")
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]\n")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
