"""Configuration management for RAG pipeline experiments.

This module defines all configuration parameters for the RAG pipeline,
allowing easy experimentation with different settings.
"""

from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
import yaml


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""
    CHARACTER = "character"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class EmbeddingModel(str, Enum):
    """Available embedding models."""
    # Multilingual models
    MULTILINGUAL_E5_BASE = "intfloat/multilingual-e5-base"
    PARAPHRASE_MULTILINGUAL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

    # Turkish-specific models
    TURKISH_BERT = "dbmdz/bert-base-turkish-cased"
    TURKISH_NLI = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"


class QuantizationLevel(str, Enum):
    """Quantization precision levels."""
    FP32 = "fp32"  # Full precision
    FP16 = "fp16"  # Half precision
    INT8 = "int8"  # 8-bit quantization


class VectorStoreType(str, Enum):
    """Vector store implementations."""
    FAISS = "faiss"
    CHROMA = "chroma"


class RetrievalStrategy(str, Enum):
    """Retrieval strategies."""
    BASIC = "basic"  # Simple similarity search
    MULTI_QUERY = "multi_query"  # Generate multiple query variations
    COMPRESSION = "compression"  # Contextual compression
    RERANK = "rerank"  # Retrieve more, then rerank
    HYBRID = "hybrid"  # Keyword + semantic (Chroma only)
    PARENT_DOC = "parent_document"  # Small chunks, large context


class LLMModel(str, Enum):
    """Local LLM models via Ollama."""
    LLAMA_3_8B = "llama3:8b"
    LLAMA_3_1_8B = "llama3.1:8b"
    MISTRAL_7B = "mistral:7b"
    QWEN_2_5_7B = "qwen2.5:7b"


class LLMQuantization(str, Enum):
    """Ollama model quantization levels."""
    Q8_0 = "q8_0"  # 8-bit
    Q4_K_M = "q4_k_m"  # 4-bit medium
    Q4_K_S = "q4_k_s"  # 4-bit small


class DocumentConfig(BaseModel):
    """Document loading and processing configuration."""
    data_dir: Path = Field(default=Path("data"), description="Directory containing PDF files")
    file_pattern: str = Field(default="*.pdf", description="Pattern to match PDF files")


class ChunkingConfig(BaseModel):
    """Text chunking configuration."""
    strategy: ChunkingStrategy = Field(default=ChunkingStrategy.RECURSIVE)
    chunk_size: int = Field(default=512, ge=100, le=2048, description="Size of text chunks in characters")
    chunk_overlap: int = Field(default=50, ge=0, le=500, description="Overlap between chunks")

    # Semantic chunking specific
    semantic_threshold: Optional[float] = Field(default=0.7, ge=0.0, le=1.0, description="Threshold for semantic similarity")


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""
    model_name: EmbeddingModel = Field(default=EmbeddingModel.MULTILINGUAL_E5_BASE)
    quantization: QuantizationLevel = Field(default=QuantizationLevel.FP32)
    batch_size: int = Field(default=32, ge=1, le=128, description="Batch size for embedding generation")
    max_length: int = Field(default=512, ge=64, le=1024, description="Maximum sequence length")
    normalize_embeddings: bool = Field(default=True, description="Normalize embeddings to unit length")


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""
    store_type: VectorStoreType = Field(default=VectorStoreType.FAISS)
    persist_dir: Path = Field(default=Path("vector_stores"), description="Directory to persist vector store")

    # FAISS specific
    index_type: str = Field(default="Flat", description="FAISS index type (Flat, IVF, HNSW)")

    # Chroma specific
    collection_name: str = Field(default="kvkk_docs", description="Chroma collection name")


class RetrievalConfig(BaseModel):
    """Retrieval strategy configuration."""
    strategy: RetrievalStrategy = Field(default=RetrievalStrategy.BASIC)
    top_k: int = Field(default=5, ge=1, le=20, description="Number of documents to retrieve")

    # Multi-query specific
    num_queries: int = Field(default=3, ge=2, le=5, description="Number of query variations to generate")

    # Compression specific
    initial_k: int = Field(default=10, ge=5, le=30, description="Initial number of docs before compression")

    # Reranking specific
    rerank_top_k: int = Field(default=20, ge=10, le=50, description="Number of docs to retrieve before reranking")

    # Hybrid search specific
    alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="Weight for semantic vs keyword (0=keyword, 1=semantic)")


class LLMConfig(BaseModel):
    """LLM configuration."""
    model: LLMModel = Field(default=LLMModel.LLAMA_3_1_8B)
    quantization: Optional[LLMQuantization] = Field(default=None, description="Model quantization (if not default)")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(default=1024, ge=128, le=4096, description="Maximum tokens to generate")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Nucleus sampling parameter")


class BaselineConfig(BaseModel):
    """Non-RAG baseline configuration."""
    enabled: bool = Field(default=True, description="Whether to run baseline comparison")
    full_context: bool = Field(default=True, description="Use full document context (not chunked)")


class EvaluationConfig(BaseModel):
    """Evaluation configuration."""
    test_questions_file: Path = Field(default=Path("evaluation/questions.yaml"), description="File with test questions")
    output_dir: Path = Field(default=Path("experiments/results"), description="Directory for evaluation results")

    # Metrics to compute
    compute_retrieval_metrics: bool = Field(default=True)
    compute_answer_similarity: bool = Field(default=True)
    manual_quality_scoring: bool = Field(default=True)

    # Performance tracking
    track_latency: bool = Field(default=True)
    track_memory: bool = Field(default=True)


class ExperimentConfig(BaseModel):
    """Complete experiment configuration."""
    experiment_name: str = Field(default="default", description="Name of the experiment")
    description: Optional[str] = Field(default=None, description="Description of what this experiment tests")

    # Component configurations
    document: DocumentConfig = Field(default_factory=DocumentConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    # Random seed for reproducibility
    random_seed: int = Field(default=42)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "ExperimentConfig":
        """Load configuration from YAML file."""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)

    def to_yaml(self, yaml_path: Path) -> None:
        """Save configuration to YAML file."""
        config_dict = self.model_dump(mode='json')
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return self.model_dump(mode='json')


# Default configuration
DEFAULT_CONFIG = ExperimentConfig(
    experiment_name="baseline_experiment",
    description="Baseline RAG experiment with default parameters"
)


if __name__ == "__main__":
    # Example: Create and save default config
    config = DEFAULT_CONFIG
    config.to_yaml(Path("experiments/default_config.yaml"))
    print("Default configuration saved to experiments/default_config.yaml")
    print(f"\nConfiguration preview:\n{config.model_dump_json(indent=2)}")
