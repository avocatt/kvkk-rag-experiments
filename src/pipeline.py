"""Main RAG pipeline orchestrator.

This module provides the main pipeline that ties all components together
and makes it easy to run experiments with different configurations.
"""

from pathlib import Path
from typing import Optional
from rich.console import Console

from .config import ExperimentConfig
from .document_processing import DocumentLoader, DocumentChunker
from .embeddings import EmbeddingManager
from .vector_stores import VectorStoreManager
from .retrieval import RetrievalManager
from .llm import LLMManager, check_ollama_status
from .evaluation import RAGEvaluator

console = Console()


class RAGPipeline:
    """Main RAG pipeline orchestrator.

    This class coordinates all components of the RAG pipeline
    and provides a simple interface for running experiments.

    Attributes:
        config: Experiment configuration
        document_loader: Document loader instance
        document_chunker: Document chunker instance
        embeddings: Embeddings instance
        vector_store_manager: Vector store manager instance
        llm_manager: LLM manager instance
        retrieval_manager: Retrieval manager instance
        evaluator: Evaluator instance
    """

    def __init__(self, config: ExperimentConfig):
        """Initialize RAG pipeline.

        Args:
            config: Experiment configuration
        """
        self.config = config

        console.print(f"\n[bold cyan]Initializing RAG Pipeline: {config.experiment_name}[/bold cyan]")
        if config.description:
            console.print(f"[dim]{config.description}[/dim]")
        console.print()

        # Initialize components (lazy loading)
        self.document_loader = None
        self.document_chunker = None
        self.embeddings = None
        self.vector_store_manager = None
        self.llm_manager = None
        self.retrieval_manager = None
        self.evaluator = None

        # Data storage
        self.documents = None
        self.chunks = None

    def setup_document_processing(self) -> None:
        """Set up document loading and chunking."""
        console.print("[bold]Step 1: Document Processing[/bold]\n")

        # Load documents
        self.document_loader = DocumentLoader(
            data_dir=self.config.document.data_dir,
            file_pattern=self.config.document.file_pattern,
        )
        self.documents = self.document_loader.load_all_documents()

        if not self.documents:
            console.print("[red]Error: No documents loaded![/red]")
            raise ValueError("No documents to process")

        self.document_loader.print_stats(self.documents)

        # Chunk documents
        self.document_chunker = DocumentChunker(self.config.chunking)
        self.chunks = self.document_chunker.chunk_documents(self.documents)
        self.document_chunker.print_stats(self.chunks)

    def setup_embeddings(self) -> None:
        """Set up embedding model."""
        console.print("[bold]Step 2: Embeddings[/bold]\n")

        self.embeddings = EmbeddingManager.create_embeddings(self.config.embedding)

        # Print model info
        info = EmbeddingManager.get_model_info(self.config.embedding)
        console.print(f"[green]  Model: {info['model_name']}[/green]")
        console.print(f"[green]  Dimension: {info['embedding_dimension']}[/green]")
        console.print(f"[green]  Quantization: {info['quantization']}[/green]\n")

    def setup_vector_store(self, force_rebuild: bool = False) -> None:
        """Set up vector store.

        Args:
            force_rebuild: Whether to force rebuild the vector store
        """
        console.print("[bold]Step 3: Vector Store[/bold]\n")

        if self.embeddings is None:
            raise ValueError("Embeddings not initialized. Call setup_embeddings() first.")

        if self.chunks is None:
            raise ValueError("Documents not chunked. Call setup_document_processing() first.")

        self.vector_store_manager = VectorStoreManager(
            self.config.vector_store,
            self.embeddings,
        )

        # Try to load existing vector store
        if not force_rebuild:
            try:
                self.vector_store_manager.load_vector_store()
                console.print("[green]  ✓ Loaded existing vector store[/green]\n")
                return
            except FileNotFoundError:
                console.print("[yellow]  No existing vector store found, creating new one...[/yellow]\n")

        # Create new vector store
        self.vector_store_manager.create_vector_store(self.chunks, persist=True)
        self.vector_store_manager.print_stats()

    def setup_llm(self) -> None:
        """Set up LLM."""
        console.print("[bold]Step 4: LLM[/bold]\n")

        # Check Ollama status
        if not check_ollama_status():
            console.print("[red]Ollama is not available. Please start Ollama first.[/red]")
            raise RuntimeError("Ollama not available")

        self.llm_manager = LLMManager(self.config.llm)

    def setup_retrieval(self) -> None:
        """Set up retrieval strategy."""
        console.print("[bold]Step 5: Retrieval[/bold]\n")

        if self.vector_store_manager is None:
            raise ValueError("Vector store not initialized. Call setup_vector_store() first.")

        self.retrieval_manager = RetrievalManager(
            self.config.retrieval,
            self.vector_store_manager,
            self.llm_manager,
        )

    def setup_evaluation(self) -> None:
        """Set up evaluation framework."""
        self.evaluator = RAGEvaluator(
            output_dir=self.config.evaluation.output_dir,
        )

    def run_full_pipeline(self, force_rebuild_vector_store: bool = False) -> None:
        """Run complete pipeline setup.

        Args:
            force_rebuild_vector_store: Whether to force rebuild vector store
        """
        console.print("\n" + "="*70)
        console.print("[bold cyan]Running Full RAG Pipeline Setup[/bold cyan]")
        console.print("="*70 + "\n")

        self.setup_document_processing()
        self.setup_embeddings()
        self.setup_vector_store(force_rebuild=force_rebuild_vector_store)
        self.setup_llm()
        self.setup_retrieval()
        self.setup_evaluation()

        console.print("[bold green]✓ Pipeline setup complete![/bold green]\n")

    def query(self, question: str) -> str:
        """Query the RAG system.

        Args:
            question: User question

        Returns:
            Generated answer
        """
        if self.retrieval_manager is None or self.llm_manager is None:
            raise ValueError("Pipeline not fully initialized. Call run_full_pipeline() first.")

        console.print(f"\n[bold]Query:[/bold] {question}\n")

        # Retrieve context
        context = self.retrieval_manager.get_context_string(question)

        # Generate answer
        answer = self.llm_manager.generate_with_context(question, context)

        console.print(f"[bold]Answer:[/bold]\n{answer}\n")

        return answer

    def evaluate(self) -> dict:
        """Run evaluation on test questions.

        Returns:
            Evaluation results
        """
        if self.evaluator is None:
            self.setup_evaluation()

        # Load test questions
        test_questions = self.evaluator.load_test_questions(
            self.config.evaluation.test_questions_file
        )

        if not test_questions:
            console.print("[yellow]No test questions available for evaluation[/yellow]")
            return {}

        # Run evaluation
        results = self.evaluator.evaluate_end_to_end(
            self.llm_manager,
            self.retrieval_manager,
            test_questions,
            self.config.experiment_name,
        )

        return results

    def run_baseline_comparison(self) -> Optional[dict]:
        """Run baseline (non-RAG) comparison if enabled.

        Returns:
            Baseline evaluation results or None if not enabled
        """
        if not self.config.baseline.enabled:
            console.print("[yellow]Baseline comparison not enabled[/yellow]")
            return None

        if not self.config.baseline.full_context:
            console.print("[yellow]Full context baseline not implemented[/yellow]")
            return None

        console.print("\n[bold]Running Baseline (Non-RAG) Comparison[/bold]\n")

        # Create full document context
        full_document = "\n\n".join([doc.page_content for doc in self.documents])

        console.print(f"[dim]Full document length: {len(full_document)} characters[/dim]\n")

        # Load test questions
        test_questions = self.evaluator.load_test_questions(
            self.config.evaluation.test_questions_file
        )

        # Run baseline evaluation
        baseline_results = self.evaluator.evaluate_generation(
            self.llm_manager,
            self.retrieval_manager,
            test_questions,
            baseline=True,
            full_document=full_document,
        )

        return baseline_results

    def interactive_mode(self) -> None:
        """Run pipeline in interactive query mode."""
        console.print("\n[bold cyan]Entering Interactive Mode[/bold cyan]")
        console.print("[dim]Type 'exit' or 'quit' to stop[/dim]\n")

        while True:
            try:
                question = input("\n[Question] > ")

                if question.lower() in ['exit', 'quit', 'q']:
                    console.print("\n[yellow]Exiting interactive mode[/yellow]\n")
                    break

                if not question.strip():
                    continue

                answer = self.query(question)

            except KeyboardInterrupt:
                console.print("\n\n[yellow]Interrupted by user[/yellow]\n")
                break
            except Exception as e:
                console.print(f"\n[red]Error: {e}[/red]\n")


def run_experiment_from_config(config_path: Path) -> RAGPipeline:
    """Run experiment from configuration file.

    Args:
        config_path: Path to configuration YAML file

    Returns:
        Initialized RAGPipeline instance
    """
    # Load configuration
    config = ExperimentConfig.from_yaml(config_path)

    # Create and run pipeline
    pipeline = RAGPipeline(config)
    pipeline.run_full_pipeline()

    return pipeline


if __name__ == "__main__":
    # Example usage
    config_path = Path("experiments/default_config.yaml")

    if not config_path.exists():
        console.print(f"[red]Configuration file not found: {config_path}[/red]")
        console.print("[yellow]Creating default configuration...[/yellow]")

        from .config import DEFAULT_CONFIG
        DEFAULT_CONFIG.to_yaml(config_path)

        console.print(f"[green]  ✓ Created {config_path}[/green]")
        console.print(f"[yellow]Please add PDF files to the 'data' directory and run again[/yellow]")
    else:
        # Run pipeline
        pipeline = run_experiment_from_config(config_path)

        # Run evaluation
        pipeline.evaluate()

        # Optionally run baseline comparison
        if pipeline.config.baseline.enabled:
            pipeline.run_baseline_comparison()

        # Enter interactive mode
        pipeline.interactive_mode()
