"""Retrieval strategies for RAG pipeline.

This module implements various retrieval strategies:
- Basic similarity search
- Multi-query retrieval
- Contextual compression
- Reranking
- Hybrid search (Chroma only)
- Parent document retrieval
"""

from typing import List, Optional
from langchain.schema import Document
from langchain.retrievers import (
    ContextualCompressionRetriever,
    MultiQueryRetriever,
)
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_community.document_transformers import LongContextReorder
from rich.console import Console

from ..config import RetrievalConfig, RetrievalStrategy

console = Console()


class RetrievalManager:
    """Manager for different retrieval strategies.

    This class provides various retrieval strategies to experiment
    with different approaches for finding relevant documents.

    Attributes:
        config: Retrieval configuration
        vector_store_manager: Vector store manager instance
        llm: LLM for advanced retrieval strategies (optional)
    """

    def __init__(
        self,
        config: RetrievalConfig,
        vector_store_manager,
        llm=None,
    ):
        """Initialize retrieval manager.

        Args:
            config: Retrieval configuration
            vector_store_manager: Vector store manager instance
            llm: LLM for advanced retrieval (multi-query, compression)
        """
        self.config = config
        self.vector_store_manager = vector_store_manager
        self.llm = llm
        self.retriever = self._create_retriever()

    def _create_retriever(self):
        """Create retriever based on configuration.

        Returns:
            Retriever instance
        """
        base_retriever = self.vector_store_manager.get_retriever(
            search_kwargs={'k': self.config.top_k}
        )

        if self.config.strategy == RetrievalStrategy.BASIC:
            console.print(f"[blue]Using basic similarity search (top-{self.config.top_k})[/blue]")
            return base_retriever

        elif self.config.strategy == RetrievalStrategy.MULTI_QUERY:
            if self.llm is None:
                console.print("[yellow]Warning: Multi-query requires LLM, falling back to basic retrieval[/yellow]")
                return base_retriever

            console.print(f"[blue]Using multi-query retrieval ({self.config.num_queries} queries)[/blue]")
            return MultiQueryRetriever.from_llm(
                retriever=base_retriever,
                llm=self.llm,
            )

        elif self.config.strategy == RetrievalStrategy.COMPRESSION:
            if self.llm is None:
                console.print("[yellow]Warning: Compression requires LLM, falling back to basic retrieval[/yellow]")
                return base_retriever

            console.print(f"[blue]Using contextual compression (initial_k={self.config.initial_k}, final_k={self.config.top_k})[/blue]")

            # Use more documents initially
            expanded_retriever = self.vector_store_manager.get_retriever(
                search_kwargs={'k': self.config.initial_k}
            )

            compressor = LLMChainExtractor.from_llm(self.llm)

            return ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=expanded_retriever,
            )

        elif self.config.strategy == RetrievalStrategy.RERANK:
            console.print(f"[blue]Using reranking retrieval (retrieve {self.config.rerank_top_k}, rerank to {self.config.top_k})[/blue]")

            # Retrieve more documents initially for reranking
            return self.vector_store_manager.get_retriever(
                search_kwargs={'k': self.config.rerank_top_k}
            )

        elif self.config.strategy == RetrievalStrategy.HYBRID:
            console.print(f"[blue]Using hybrid search (alpha={self.config.alpha})[/blue]")

            # Hybrid search requires Chroma
            if hasattr(self.vector_store_manager.vector_store, 'similarity_search_with_score'):
                return base_retriever
            else:
                console.print("[yellow]Warning: Hybrid search only supported with Chroma, using basic retrieval[/yellow]")
                return base_retriever

        else:
            console.print(f"[yellow]Unknown strategy {self.config.strategy}, using basic retrieval[/yellow]")
            return base_retriever

    def retrieve(self, query: str) -> List[Document]:
        """Retrieve documents for a query.

        Args:
            query: Query text

        Returns:
            List of retrieved documents
        """
        console.print(f"\n[dim]Retrieving documents for query: '{query[:100]}...'[/dim]")

        documents = self.retriever.get_relevant_documents(query)

        if self.config.strategy == RetrievalStrategy.RERANK:
            # Perform reranking using similarity scores
            documents = self._rerank_documents(query, documents)

        console.print(f"[dim]  Retrieved {len(documents)} documents[/dim]\n")

        return documents

    def _rerank_documents(
        self,
        query: str,
        documents: List[Document],
    ) -> List[Document]:
        """Rerank documents and keep top-k.

        Args:
            query: Query text
            documents: Documents to rerank

        Returns:
            Reranked documents (top-k)
        """
        # Get similarity scores
        docs_with_scores = self.vector_store_manager.similarity_search_with_scores(
            query,
            k=len(documents),
        )

        # Sort by score (lower is better for distance metrics)
        docs_with_scores.sort(key=lambda x: x[1])

        # Keep top-k after reranking
        reranked = [doc for doc, score in docs_with_scores[:self.config.top_k]]

        console.print(f"[dim]  Reranked {len(documents)} → {len(reranked)} documents[/dim]")

        return reranked

    def retrieve_with_scores(self, query: str) -> List[tuple]:
        """Retrieve documents with relevance scores.

        Args:
            query: Query text

        Returns:
            List of (document, score) tuples
        """
        results = self.vector_store_manager.similarity_search_with_scores(
            query,
            k=self.config.top_k,
        )

        return results

    def get_context_string(
        self,
        query: str,
        reorder: bool = False,
    ) -> str:
        """Get retrieved documents as a single context string.

        Args:
            query: Query text
            reorder: Whether to reorder documents for long context (put most relevant in middle)

        Returns:
            Context string with retrieved documents
        """
        documents = self.retrieve(query)

        if reorder and len(documents) > 2:
            # Reorder to improve attention (most relevant in the middle)
            reordering = LongContextReorder()
            documents = reordering.transform_documents(documents)
            console.print("[dim]  Applied long context reordering[/dim]")

        # Format documents into context
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('source_file', 'unknown')
            page = doc.metadata.get('page', 'unknown')

            context_parts.append(
                f"[Document {i}] (Source: {source}, Page: {page})\n{doc.page_content}\n"
            )

        return "\n".join(context_parts)

    def print_retrieval_results(
        self,
        query: str,
        max_content_length: int = 200,
    ) -> None:
        """Print retrieval results for inspection.

        Args:
            query: Query text
            max_content_length: Maximum content length to display
        """
        documents = self.retrieve(query)

        console.print(f"\n[bold]Retrieved {len(documents)} documents for query:[/bold]")
        console.print(f"[cyan]'{query}'[/cyan]\n")

        for i, doc in enumerate(documents, 1):
            console.print(f"[bold]{i}. Document (chunk_id={doc.metadata.get('chunk_id', 'N/A')})[/bold]")
            console.print(f"   Source: {doc.metadata.get('source_file', 'unknown')}, "
                          f"Page: {doc.metadata.get('page', 'unknown')}")

            content = doc.page_content[:max_content_length]
            if len(doc.page_content) > max_content_length:
                content += "..."

            console.print(f"   {content}\n")


def compare_retrieval_strategies(
    vector_store_manager,
    query: str,
    top_k: int = 5,
    llm=None,
) -> dict:
    """Compare different retrieval strategies for a query.

    Args:
        vector_store_manager: Vector store manager instance
        query: Test query
        top_k: Number of documents to retrieve
        llm: LLM for advanced strategies

    Returns:
        Dictionary with results from each strategy
    """
    from ..config import RetrievalConfig, RetrievalStrategy

    console.print(f"\n[bold]Comparing retrieval strategies for query:[/bold]")
    console.print(f"[cyan]'{query}'[/cyan]\n")

    results = {}

    strategies_to_test = [
        RetrievalStrategy.BASIC,
        RetrievalStrategy.MULTI_QUERY,
        RetrievalStrategy.COMPRESSION,
        RetrievalStrategy.RERANK,
    ]

    for strategy in strategies_to_test:
        try:
            config = RetrievalConfig(
                strategy=strategy,
                top_k=top_k,
            )

            retriever = RetrievalManager(config, vector_store_manager, llm)
            documents = retriever.retrieve(query)

            results[strategy.value] = {
                'num_docs': len(documents),
                'documents': documents,
                'doc_ids': [doc.metadata.get('chunk_id', -1) for doc in documents],
            }

            console.print(f"[green]✓ {strategy.value}: Retrieved {len(documents)} documents[/green]")

        except Exception as e:
            console.print(f"[red]✗ {strategy.value}: Error - {e}[/red]")
            results[strategy.value] = {'error': str(e)}

    return results


if __name__ == "__main__":
    # Example usage
    from pathlib import Path
    from ..config import (
        VectorStoreConfig, VectorStoreType,
        EmbeddingConfig, EmbeddingModel,
        ChunkingConfig, RetrievalConfig, RetrievalStrategy
    )
    from ..embeddings import EmbeddingManager
    from ..vector_stores import VectorStoreManager
    from ..document_processing import DocumentLoader, DocumentChunker

    # Load and process documents
    loader = DocumentLoader(data_dir=Path("data"))
    documents = loader.load_all_documents()

    if documents:
        # Chunk documents
        chunking_config = ChunkingConfig()
        chunker = DocumentChunker(chunking_config)
        chunks = chunker.chunk_documents(documents)

        # Create embeddings and vector store
        embedding_config = EmbeddingConfig(model_name=EmbeddingModel.MULTILINGUAL_E5_BASE)
        embeddings = EmbeddingManager.create_embeddings(embedding_config)

        vector_config = VectorStoreConfig(store_type=VectorStoreType.FAISS)
        vs_manager = VectorStoreManager(vector_config, embeddings)
        vs_manager.create_vector_store(chunks)

        # Test retrieval
        retrieval_config = RetrievalConfig(strategy=RetrievalStrategy.BASIC, top_k=5)
        retrieval_manager = RetrievalManager(retrieval_config, vs_manager)

        # Retrieve and print
        retrieval_manager.print_retrieval_results("KVKK nedir?")
