"""Document chunking strategies for RAG pipeline.

This module implements different chunking strategies:
- Character-based (fixed size)
- Recursive (semantic-aware)
- Semantic (embedding-based)
"""

from typing import List, Optional
from langchain.schema import Document
from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker
from rich.console import Console

from ..config import ChunkingStrategy, ChunkingConfig

console = Console()


class DocumentChunker:
    """Chunks documents using various strategies.

    This class provides multiple chunking strategies for splitting
    documents into smaller pieces suitable for embedding and retrieval.

    Attributes:
        config: Chunking configuration
        splitter: The text splitter instance
    """

    def __init__(self, config: ChunkingConfig, embeddings=None):
        """Initialize document chunker.

        Args:
            config: Chunking configuration
            embeddings: Embedding model (required for semantic chunking)
        """
        self.config = config
        self.embeddings = embeddings
        self.splitter = self._create_splitter()

    def _create_splitter(self):
        """Create text splitter based on configuration.

        Returns:
            Text splitter instance

        Raises:
            ValueError: If semantic chunking is requested without embeddings
        """
        if self.config.strategy == ChunkingStrategy.CHARACTER:
            return CharacterTextSplitter(
                separator="\n\n",
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                length_function=len,
                is_separator_regex=False,
            )

        elif self.config.strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                length_function=len,
                is_separator_regex=False,
                # Try to split on these separators in order
                separators=["\n\n", "\n", ". ", " ", ""],
            )

        elif self.config.strategy == ChunkingStrategy.SEMANTIC:
            if self.embeddings is None:
                raise ValueError("Semantic chunking requires embeddings model")

            return SemanticChunker(
                embeddings=self.embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=self.config.semantic_threshold or 0.7,
            )

        else:
            raise ValueError(f"Unknown chunking strategy: {self.config.strategy}")

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk a list of documents.

        Args:
            documents: List of Document objects to chunk

        Returns:
            List of chunked Document objects
        """
        console.print(f"\n[blue]Chunking documents using strategy: {self.config.strategy.value}[/blue]")
        console.print(f"  Chunk size: {self.config.chunk_size}")
        console.print(f"  Overlap: {self.config.chunk_overlap}")

        if self.config.strategy == ChunkingStrategy.SEMANTIC:
            console.print(f"  Semantic threshold: {self.config.semantic_threshold}")

        chunked_docs = self.splitter.split_documents(documents)

        # Add chunk metadata
        for i, chunk in enumerate(chunked_docs):
            chunk.metadata['chunk_id'] = i
            chunk.metadata['chunk_strategy'] = self.config.strategy.value

        console.print(f"[green]  ✓ Created {len(chunked_docs)} chunks from {len(documents)} documents[/green]\n")

        return chunked_docs

    def get_chunk_stats(self, chunks: List[Document]) -> dict:
        """Get statistics about chunks.

        Args:
            chunks: List of chunked Document objects

        Returns:
            Dictionary with chunk statistics
        """
        if not chunks:
            return {
                'total_chunks': 0,
                'total_characters': 0,
                'avg_chunk_size': 0,
                'min_chunk_size': 0,
                'max_chunk_size': 0,
            }

        chunk_sizes = [len(chunk.page_content) for chunk in chunks]

        stats = {
            'total_chunks': len(chunks),
            'total_characters': sum(chunk_sizes),
            'avg_chunk_size': sum(chunk_sizes) // len(chunks),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes),
            'strategy': self.config.strategy.value,
            'config_chunk_size': self.config.chunk_size,
            'config_overlap': self.config.chunk_overlap,
        }

        return stats

    def print_stats(self, chunks: List[Document]) -> None:
        """Print chunk statistics in a nice format.

        Args:
            chunks: List of chunked Document objects
        """
        stats = self.get_chunk_stats(chunks)

        console.print("\n[bold]Chunk Statistics:[/bold]")
        console.print(f"  Strategy: {stats['strategy']}")
        console.print(f"  Total chunks: {stats['total_chunks']}")
        console.print(f"  Total characters: {stats['total_characters']:,}")
        console.print(f"  Avg chunk size: {stats['avg_chunk_size']} chars")
        console.print(f"  Min chunk size: {stats['min_chunk_size']} chars")
        console.print(f"  Max chunk size: {stats['max_chunk_size']} chars")
        console.print(f"  Configured chunk size: {stats['config_chunk_size']}")
        console.print(f"  Configured overlap: {stats['config_overlap']}\n")

    def print_sample_chunks(self, chunks: List[Document], num_samples: int = 3) -> None:
        """Print sample chunks for inspection.

        Args:
            chunks: List of chunked Document objects
            num_samples: Number of sample chunks to print
        """
        if not chunks:
            console.print("[yellow]No chunks to display[/yellow]")
            return

        num_samples = min(num_samples, len(chunks))

        console.print(f"\n[bold]Sample Chunks (showing {num_samples} of {len(chunks)}):[/bold]\n")

        for i in range(num_samples):
            chunk = chunks[i]
            console.print(f"[cyan]--- Chunk {i+1} ({len(chunk.page_content)} chars) ---[/cyan]")
            console.print(chunk.page_content[:300] + ("..." if len(chunk.page_content) > 300 else ""))
            console.print(f"[dim]Metadata: {chunk.metadata}[/dim]\n")


def compare_chunking_strategies(
    documents: List[Document],
    chunk_sizes: List[int] = [256, 512, 1024],
    overlaps: List[int] = [0, 50, 100],
) -> dict:
    """Compare different chunking strategies and parameters.

    This is a utility function for experimenting with different
    chunking configurations.

    Args:
        documents: List of Document objects to chunk
        chunk_sizes: List of chunk sizes to test
        overlaps: List of overlap sizes to test

    Returns:
        Dictionary with comparison results
    """
    results = {}

    for strategy in [ChunkingStrategy.CHARACTER, ChunkingStrategy.RECURSIVE]:
        for chunk_size in chunk_sizes:
            for overlap in overlaps:
                if overlap >= chunk_size:
                    continue  # Skip invalid configs

                config = ChunkingConfig(
                    strategy=strategy,
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                )

                chunker = DocumentChunker(config)
                chunks = chunker.chunk_documents(documents)
                stats = chunker.get_chunk_stats(chunks)

                key = f"{strategy.value}_size{chunk_size}_overlap{overlap}"
                results[key] = stats

    return results


if __name__ == "__main__":
    # Example usage
    from .loader import DocumentLoader
    from pathlib import Path

    # Load documents
    loader = DocumentLoader(data_dir=Path("data"))
    documents = loader.load_all_documents()

    if documents:
        # Test recursive chunking
        config = ChunkingConfig(
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=512,
            chunk_overlap=50,
        )

        chunker = DocumentChunker(config)
        chunks = chunker.chunk_documents(documents)
        chunker.print_stats(chunks)
        chunker.print_sample_chunks(chunks, num_samples=3)
