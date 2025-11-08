"""Embedding models with quantization support.

This module provides embedding models with support for different
quantization levels (FP32, FP16, INT8) to explore speed vs quality tradeoffs.
"""

import time
from typing import List, Optional
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.embeddings.base import Embeddings
from rich.console import Console

from ..config import EmbeddingConfig, QuantizationLevel

console = Console()


class QuantizedEmbeddings(Embeddings):
    """Custom embedding class with quantization support.

    This class wraps SentenceTransformer models and adds support for
    different quantization levels to experiment with speed/quality tradeoffs.

    Attributes:
        config: Embedding configuration
        model: The underlying SentenceTransformer model
        device: Device to run model on (cpu/cuda)
    """

    def __init__(self, config: EmbeddingConfig):
        """Initialize quantized embeddings.

        Args:
            config: Embedding configuration
        """
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        console.print(f"\n[blue]Loading embedding model: {config.model_name.value}[/blue]")
        console.print(f"  Quantization: {config.quantization.value}")
        console.print(f"  Device: {self.device}")

        # Load model
        self.model = SentenceTransformer(config.model_name.value, device=self.device)

        # Apply quantization
        self._apply_quantization()

        console.print(f"[green]  ✓ Model loaded successfully[/green]\n")

    def _apply_quantization(self) -> None:
        """Apply quantization to the model based on config."""
        if self.config.quantization == QuantizationLevel.FP32:
            # Already in FP32 by default
            pass

        elif self.config.quantization == QuantizationLevel.FP16:
            # Convert to half precision
            self.model = self.model.half()
            console.print(f"  [yellow]Applied FP16 quantization[/yellow]")

        elif self.config.quantization == QuantizationLevel.INT8:
            # Apply dynamic quantization
            try:
                # Quantize linear layers to INT8
                self.model = torch.quantization.quantize_dynamic(
                    self.model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
                console.print(f"  [yellow]Applied INT8 quantization[/yellow]")
            except Exception as e:
                console.print(f"  [red]Warning: INT8 quantization failed: {e}[/red]")
                console.print(f"  [yellow]Falling back to FP32[/yellow]")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors
        """
        start_time = time.time()

        # Encode with batching
        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )

        elapsed = time.time() - start_time

        console.print(f"[dim]  Embedded {len(texts)} texts in {elapsed:.2f}s ({len(texts)/elapsed:.1f} texts/sec)[/dim]")

        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query.

        Args:
            text: Query text to embed

        Returns:
            Embedding vector
        """
        # Use the same encoding for queries
        embedding = self.model.encode(
            [text],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )[0]

        return embedding.tolist()

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embedding vectors.

        Returns:
            Embedding dimension
        """
        return self.model.get_sentence_embedding_dimension()


class EmbeddingManager:
    """Manager class for embedding models.

    This class provides utilities for working with different embedding
    models and comparing their performance.
    """

    @staticmethod
    def create_embeddings(config: EmbeddingConfig) -> QuantizedEmbeddings:
        """Create embedding model from configuration.

        Args:
            config: Embedding configuration

        Returns:
            QuantizedEmbeddings instance
        """
        return QuantizedEmbeddings(config)

    @staticmethod
    def get_model_info(config: EmbeddingConfig) -> dict:
        """Get information about an embedding model.

        Args:
            config: Embedding configuration

        Returns:
            Dictionary with model information
        """
        embeddings = EmbeddingManager.create_embeddings(config)

        # Get a sample embedding to measure size
        sample_text = "This is a sample text for measuring embedding properties."
        sample_embedding = embeddings.embed_query(sample_text)

        info = {
            'model_name': config.model_name.value,
            'quantization': config.quantization.value,
            'embedding_dimension': len(sample_embedding),
            'normalize_embeddings': config.normalize_embeddings,
            'batch_size': config.batch_size,
            'max_length': config.max_length,
            'device': embeddings.device,
        }

        return info

    @staticmethod
    def benchmark_embeddings(
        config: EmbeddingConfig,
        test_texts: List[str],
        num_runs: int = 3,
    ) -> dict:
        """Benchmark embedding performance.

        Args:
            config: Embedding configuration
            test_texts: List of texts to use for benchmarking
            num_runs: Number of runs for averaging

        Returns:
            Dictionary with benchmark results
        """
        console.print(f"\n[bold]Benchmarking {config.model_name.value} with {config.quantization.value}...[/bold]")

        embeddings = EmbeddingManager.create_embeddings(config)

        # Warm-up run
        _ = embeddings.embed_documents(test_texts[:10])

        # Benchmark runs
        times = []
        memory_usage = []

        for run in range(num_runs):
            start_time = time.time()

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                start_mem = torch.cuda.memory_allocated()

            _ = embeddings.embed_documents(test_texts)

            elapsed = time.time() - start_time
            times.append(elapsed)

            if torch.cuda.is_available():
                end_mem = torch.cuda.memory_allocated()
                memory_usage.append((end_mem - start_mem) / 1024**2)  # MB

        avg_time = np.mean(times)
        std_time = np.std(times)
        throughput = len(test_texts) / avg_time

        results = {
            'model_name': config.model_name.value,
            'quantization': config.quantization.value,
            'num_texts': len(test_texts),
            'num_runs': num_runs,
            'avg_time_seconds': avg_time,
            'std_time_seconds': std_time,
            'throughput_texts_per_sec': throughput,
            'times': times,
        }

        if memory_usage:
            results['avg_memory_mb'] = np.mean(memory_usage)
            results['memory_usage'] = memory_usage

        console.print(f"  Avg time: {avg_time:.2f}s ± {std_time:.2f}s")
        console.print(f"  Throughput: {throughput:.1f} texts/sec")

        if memory_usage:
            console.print(f"  Avg memory: {np.mean(memory_usage):.1f} MB")

        return results

    @staticmethod
    def compare_quantization_levels(
        model_name: str,
        test_texts: List[str],
        batch_size: int = 32,
    ) -> dict:
        """Compare different quantization levels for a model.

        Args:
            model_name: Name of the embedding model
            test_texts: List of texts to use for benchmarking
            batch_size: Batch size for embedding

        Returns:
            Dictionary with comparison results
        """
        from ..config import EmbeddingModel

        console.print(f"\n[bold]Comparing quantization levels for {model_name}...[/bold]\n")

        # Convert string to enum
        model_enum = EmbeddingModel(model_name)

        results = {}

        for quant_level in [QuantizationLevel.FP32, QuantizationLevel.FP16, QuantizationLevel.INT8]:
            config = EmbeddingConfig(
                model_name=model_enum,
                quantization=quant_level,
                batch_size=batch_size,
            )

            try:
                bench_results = EmbeddingManager.benchmark_embeddings(
                    config, test_texts, num_runs=3
                )
                results[quant_level.value] = bench_results
            except Exception as e:
                console.print(f"[red]  Error with {quant_level.value}: {e}[/red]")

        # Print comparison
        console.print("\n[bold]Comparison Summary:[/bold]")
        console.print(f"{'Quantization':<15} {'Time (s)':<12} {'Throughput':<20} {'Memory (MB)':<15}")
        console.print("=" * 65)

        for quant, result in results.items():
            time_str = f"{result['avg_time_seconds']:.2f} ± {result['std_time_seconds']:.2f}"
            throughput_str = f"{result['throughput_texts_per_sec']:.1f} texts/s"
            memory_str = f"{result.get('avg_memory_mb', 0):.1f}" if 'avg_memory_mb' in result else "N/A"

            console.print(f"{quant:<15} {time_str:<12} {throughput_str:<20} {memory_str:<15}")

        return results


if __name__ == "__main__":
    # Example usage
    from ..config import EmbeddingModel

    config = EmbeddingConfig(
        model_name=EmbeddingModel.MULTILINGUAL_E5_BASE,
        quantization=QuantizationLevel.FP32,
        batch_size=32,
    )

    # Create embeddings
    embeddings = EmbeddingManager.create_embeddings(config)

    # Test embedding
    test_texts = [
        "Bu bir test metnidir.",
        "KVKK kişisel verilerin korunmasını düzenler.",
        "This is a test text.",
    ]

    vectors = embeddings.embed_documents(test_texts)
    console.print(f"\nGenerated {len(vectors)} embeddings of dimension {len(vectors[0])}")
