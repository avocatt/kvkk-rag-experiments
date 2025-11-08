"""Document loader for KVKK legal text PDFs.

This module handles loading PDF documents and preserving metadata
for the RAG pipeline.
"""

from pathlib import Path
from typing import List, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from rich.console import Console
from rich.progress import track

console = Console()


class DocumentLoader:
    """Loads PDF documents and preserves metadata.

    This class provides functionality to load KVKK legal text PDFs
    with proper metadata extraction.

    Attributes:
        data_dir: Directory containing PDF files
        file_pattern: Pattern to match PDF files (e.g., '*.pdf')
    """

    def __init__(self, data_dir: Path, file_pattern: str = "*.pdf"):
        """Initialize document loader.

        Args:
            data_dir: Directory containing PDF files
            file_pattern: Pattern to match PDF files
        """
        self.data_dir = Path(data_dir)
        self.file_pattern = file_pattern

        if not self.data_dir.exists():
            console.print(f"[yellow]Warning: Data directory {self.data_dir} does not exist. Creating it...[/yellow]")
            self.data_dir.mkdir(parents=True, exist_ok=True)

    def list_documents(self) -> List[Path]:
        """List all PDF files matching the pattern.

        Returns:
            List of PDF file paths
        """
        pdf_files = list(self.data_dir.glob(self.file_pattern))

        if not pdf_files:
            console.print(f"[yellow]Warning: No PDF files found in {self.data_dir} matching pattern {self.file_pattern}[/yellow]")

        return pdf_files

    def load_document(self, pdf_path: Path) -> List[Document]:
        """Load a single PDF document.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of Document objects (one per page)
        """
        console.print(f"[blue]Loading document: {pdf_path.name}[/blue]")

        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        # Add source file metadata
        for doc in documents:
            doc.metadata['source_file'] = pdf_path.name
            doc.metadata['source_path'] = str(pdf_path)

        console.print(f"[green]  ✓ Loaded {len(documents)} pages from {pdf_path.name}[/green]")
        return documents

    def load_all_documents(self) -> List[Document]:
        """Load all PDF documents from the data directory.

        Returns:
            List of all Document objects from all PDFs
        """
        pdf_files = self.list_documents()

        if not pdf_files:
            console.print("[red]Error: No PDF files found to load![/red]")
            return []

        console.print(f"\n[bold]Loading {len(pdf_files)} PDF file(s)...[/bold]\n")

        all_documents = []

        for pdf_path in track(pdf_files, description="Loading PDFs..."):
            try:
                documents = self.load_document(pdf_path)
                all_documents.extend(documents)
            except Exception as e:
                console.print(f"[red]  ✗ Error loading {pdf_path.name}: {str(e)}[/red]")

        console.print(f"\n[bold green]Successfully loaded {len(all_documents)} total pages[/bold green]\n")

        return all_documents

    def get_document_stats(self, documents: List[Document]) -> dict:
        """Get statistics about loaded documents.

        Args:
            documents: List of Document objects

        Returns:
            Dictionary with document statistics
        """
        if not documents:
            return {
                'total_pages': 0,
                'total_characters': 0,
                'total_words': 0,
                'sources': []
            }

        total_chars = sum(len(doc.page_content) for doc in documents)
        total_words = sum(len(doc.page_content.split()) for doc in documents)
        sources = list(set(doc.metadata.get('source_file', 'unknown') for doc in documents))

        stats = {
            'total_pages': len(documents),
            'total_characters': total_chars,
            'total_words': total_words,
            'avg_chars_per_page': total_chars // len(documents) if documents else 0,
            'avg_words_per_page': total_words // len(documents) if documents else 0,
            'sources': sources,
            'num_sources': len(sources)
        }

        return stats

    def print_stats(self, documents: List[Document]) -> None:
        """Print document statistics in a nice format.

        Args:
            documents: List of Document objects
        """
        stats = self.get_document_stats(documents)

        console.print("\n[bold]Document Statistics:[/bold]")
        console.print(f"  Total pages: {stats['total_pages']}")
        console.print(f"  Total characters: {stats['total_characters']:,}")
        console.print(f"  Total words: {stats['total_words']:,}")
        console.print(f"  Avg chars/page: {stats['avg_chars_per_page']:,}")
        console.print(f"  Avg words/page: {stats['avg_words_per_page']:,}")
        console.print(f"  Number of source files: {stats['num_sources']}")
        console.print(f"  Source files: {', '.join(stats['sources'])}\n")


if __name__ == "__main__":
    # Example usage
    loader = DocumentLoader(data_dir=Path("data"))
    documents = loader.load_all_documents()

    if documents:
        loader.print_stats(documents)
        console.print(f"\n[bold]Sample content from first page:[/bold]")
        console.print(documents[0].page_content[:500] + "...")
