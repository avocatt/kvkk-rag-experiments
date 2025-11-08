"""Vector store management for RAG pipeline.

This module provides support for different vector stores:
- FAISS (fast, local, in-memory)
- Chroma (persistent, supports hybrid search)
"""

import time
from pathlib import Path
from typing import List, Optional
from langchain.schema import Document
from langchain_community.vectorstores import FAISS, Chroma
from langchain.embeddings.base import Embeddings
from rich.console import Console

from ..config import VectorStoreConfig, VectorStoreType

console = Console()


class VectorStoreManager:
    """Manager for vector store operations.

    This class handles creating, persisting, and loading vector stores
    for the RAG pipeline.

    Attributes:
        config: Vector store configuration
        embeddings: Embedding model to use
        vector_store: The underlying vector store instance
    """

    def __init__(
        self,
        config: VectorStoreConfig,
        embeddings: Embeddings,
    ):
        """Initialize vector store manager.

        Args:
            config: Vector store configuration
            embeddings: Embedding model to use
        """
        self.config = config
        self.embeddings = embeddings
        self.vector_store = None

    def create_vector_store(
        self,
        documents: List[Document],
        persist: bool = True,
    ) -> None:
        """Create vector store from documents.

        Args:
            documents: List of Document objects to index
            persist: Whether to persist the vector store to disk
        """
        console.print(f"\n[blue]Creating {self.config.store_type.value} vector store...[/blue]")
        console.print(f"  Number of documents: {len(documents)}")

        start_time = time.time()

        if self.config.store_type == VectorStoreType.FAISS:
            self.vector_store = FAISS.from_documents(
                documents,
                self.embeddings,
            )

            if persist:
                persist_dir = Path(self.config.persist_dir)
                persist_dir.mkdir(parents=True, exist_ok=True)
                save_path = persist_dir / "faiss_index"
                self.vector_store.save_local(str(save_path))
                console.print(f"  [green]✓ FAISS index saved to {save_path}[/green]")

        elif self.config.store_type == VectorStoreType.CHROMA:
            persist_dir = Path(self.config.persist_dir) / "chroma_db"
            persist_dir.mkdir(parents=True, exist_ok=True)

            self.vector_store = Chroma.from_documents(
                documents,
                self.embeddings,
                collection_name=self.config.collection_name,
                persist_directory=str(persist_dir) if persist else None,
            )

            console.print(f"  [green]✓ Chroma collection '{self.config.collection_name}' created[/green]")

        else:
            raise ValueError(f"Unknown vector store type: {self.config.store_type}")

        elapsed = time.time() - start_time

        console.print(f"[green]  ✓ Vector store created in {elapsed:.2f}s[/green]\n")

    def load_vector_store(self) -> None:
        """Load an existing vector store from disk.

        Raises:
            FileNotFoundError: If vector store files don't exist
        """
        console.print(f"\n[blue]Loading {self.config.store_type.value} vector store...[/blue]")

        if self.config.store_type == VectorStoreType.FAISS:
            load_path = Path(self.config.persist_dir) / "faiss_index"

            if not load_path.exists():
                raise FileNotFoundError(f"FAISS index not found at {load_path}")

            self.vector_store = FAISS.load_local(
                str(load_path),
                self.embeddings,
                allow_dangerous_deserialization=True,  # Required for pickle
            )

            console.print(f"  [green]✓ FAISS index loaded from {load_path}[/green]\n")

        elif self.config.store_type == VectorStoreType.CHROMA:
            persist_dir = Path(self.config.persist_dir) / "chroma_db"

            if not persist_dir.exists():
                raise FileNotFoundError(f"Chroma DB not found at {persist_dir}")

            self.vector_store = Chroma(
                collection_name=self.config.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(persist_dir),
            )

            console.print(f"  [green]✓ Chroma collection '{self.config.collection_name}' loaded[/green]\n")

        else:
            raise ValueError(f"Unknown vector store type: {self.config.store_type}")

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ) -> List[Document]:
        """Perform similarity search.

        Args:
            query: Query text
            k: Number of results to return

        Returns:
            List of similar documents
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call create_vector_store or load_vector_store first.")

        start_time = time.time()
        results = self.vector_store.similarity_search(query, k=k)
        elapsed = time.time() - start_time

        console.print(f"[dim]  Retrieved {len(results)} documents in {elapsed*1000:.0f}ms[/dim]")

        return results

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
    ) -> List[tuple]:
        """Perform similarity search with relevance scores.

        Args:
            query: Query text
            k: Number of results to return

        Returns:
            List of (document, score) tuples
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        start_time = time.time()
        results = self.vector_store.similarity_search_with_score(query, k=k)
        elapsed = time.time() - start_time

        console.print(f"[dim]  Retrieved {len(results)} documents with scores in {elapsed*1000:.0f}ms[/dim]")

        return results

    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """Get a retriever instance from the vector store.

        Args:
            search_kwargs: Additional arguments for retrieval (e.g., {'k': 5})

        Returns:
            Retriever instance
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        if search_kwargs is None:
            search_kwargs = {'k': 5}

        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

    def get_stats(self) -> dict:
        """Get statistics about the vector store.

        Returns:
            Dictionary with vector store statistics
        """
        if self.vector_store is None:
            return {'error': 'Vector store not initialized'}

        stats = {
            'store_type': self.config.store_type.value,
            'config': self.config.model_dump(),
        }

        if self.config.store_type == VectorStoreType.FAISS:
            # FAISS statistics
            stats['num_vectors'] = self.vector_store.index.ntotal
            stats['dimension'] = self.vector_store.index.d

        elif self.config.store_type == VectorStoreType.CHROMA:
            # Chroma statistics
            collection = self.vector_store._collection
            stats['num_vectors'] = collection.count()
            stats['collection_name'] = self.config.collection_name

        return stats

    def print_stats(self) -> None:
        """Print vector store statistics."""
        stats = self.get_stats()

        if 'error' in stats:
            console.print(f"[red]{stats['error']}[/red]")
            return

        console.print("\n[bold]Vector Store Statistics:[/bold]")
        console.print(f"  Store type: {stats['store_type']}")
        console.print(f"  Number of vectors: {stats.get('num_vectors', 'N/A')}")

        if 'dimension' in stats:
            console.print(f"  Dimension: {stats['dimension']}")

        if 'collection_name' in stats:
            console.print(f"  Collection name: {stats['collection_name']}")

        console.print()

    def delete_vector_store(self) -> None:
        """Delete the persisted vector store from disk."""
        import shutil

        if self.config.store_type == VectorStoreType.FAISS:
            delete_path = Path(self.config.persist_dir) / "faiss_index"

            if delete_path.exists():
                # FAISS saves multiple files
                for file in delete_path.parent.glob("faiss_index*"):
                    if file.is_file():
                        file.unlink()
                    elif file.is_dir():
                        shutil.rmtree(file)
                console.print(f"[yellow]✓ Deleted FAISS index at {delete_path}[/yellow]")
            else:
                console.print(f"[yellow]No FAISS index found at {delete_path}[/yellow]")

        elif self.config.store_type == VectorStoreType.CHROMA:
            delete_path = Path(self.config.persist_dir) / "chroma_db"

            if delete_path.exists():
                shutil.rmtree(delete_path)
                console.print(f"[yellow]✓ Deleted Chroma DB at {delete_path}[/yellow]")
            else:
                console.print(f"[yellow]No Chroma DB found at {delete_path}[/yellow]")


def benchmark_vector_store(
    vector_store_manager: VectorStoreManager,
    test_queries: List[str],
    k: int = 5,
    num_runs: int = 3,
) -> dict:
    """Benchmark vector store retrieval performance.

    Args:
        vector_store_manager: Vector store manager instance
        test_queries: List of test queries
        k: Number of results per query
        num_runs: Number of benchmark runs

    Returns:
        Dictionary with benchmark results
    """
    import numpy as np

    console.print(f"\n[bold]Benchmarking vector store retrieval...[/bold]")
    console.print(f"  Queries: {len(test_queries)}")
    console.print(f"  Top-k: {k}")
    console.print(f"  Runs: {num_runs}\n")

    all_times = []

    for run in range(num_runs):
        run_times = []

        for query in test_queries:
            start_time = time.time()
            _ = vector_store_manager.similarity_search(query, k=k)
            elapsed = time.time() - start_time
            run_times.append(elapsed)

        all_times.extend(run_times)

    avg_time = np.mean(all_times)
    std_time = np.std(all_times)
    min_time = np.min(all_times)
    max_time = np.max(all_times)

    results = {
        'num_queries': len(test_queries),
        'num_runs': num_runs,
        'total_retrievals': len(all_times),
        'avg_time_ms': avg_time * 1000,
        'std_time_ms': std_time * 1000,
        'min_time_ms': min_time * 1000,
        'max_time_ms': max_time * 1000,
        'throughput_queries_per_sec': 1 / avg_time,
    }

    console.print(f"[bold]Results:[/bold]")
    console.print(f"  Avg retrieval time: {results['avg_time_ms']:.1f} ± {results['std_time_ms']:.1f} ms")
    console.print(f"  Min/Max time: {results['min_time_ms']:.1f} / {results['max_time_ms']:.1f} ms")
    console.print(f"  Throughput: {results['throughput_queries_per_sec']:.1f} queries/sec\n")

    return results


if __name__ == "__main__":
    # Example usage
    from ..config import VectorStoreConfig, VectorStoreType, EmbeddingConfig, EmbeddingModel
    from ..embeddings import EmbeddingManager
    from ..document_processing import DocumentLoader, DocumentChunker, ChunkingConfig

    # Load documents
    loader = DocumentLoader(data_dir=Path("data"))
    documents = loader.load_all_documents()

    if documents:
        # Chunk documents
        chunking_config = ChunkingConfig()
        chunker = DocumentChunker(chunking_config)
        chunks = chunker.chunk_documents(documents)

        # Create embeddings
        embedding_config = EmbeddingConfig(model_name=EmbeddingModel.MULTILINGUAL_E5_BASE)
        embeddings = EmbeddingManager.create_embeddings(embedding_config)

        # Create vector store
        vector_config = VectorStoreConfig(store_type=VectorStoreType.FAISS)
        vs_manager = VectorStoreManager(vector_config, embeddings)
        vs_manager.create_vector_store(chunks)
        vs_manager.print_stats()

        # Test search
        results = vs_manager.similarity_search("KVKK nedir?", k=3)
        console.print(f"\n[bold]Search results:[/bold]")
        for i, doc in enumerate(results, 1):
            console.print(f"\n{i}. {doc.page_content[:200]}...")
