# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **learning-focused RAG (Retrieval-Augmented Generation) pipeline** for Turkish legal text (KVKK). The codebase prioritizes experimentation and education over production readiness, with extensive configuration options to understand how different RAG components affect performance.

## Development Commands

### Setup
```bash
# Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Install Ollama and pull a model (required for LLM)
ollama pull llama3:8b
```

### Running the Pipeline
```bash
# Run with default configuration
python main.py

# Run with custom config
python main.py --config experiments/my_config.yaml

# Force rebuild vector store
python main.py --rebuild-vector-store

# Interactive query mode
python main.py --interactive

# Compare embedding quantization levels
python main.py --compare-embeddings

# Check Ollama status
python main.py --check-ollama
```

### Testing & Evaluation
```bash
# Run evaluation only (requires existing vector store)
python main.py --evaluate-only

# Evaluation results are saved to: experiments/results/*.json
```

## Architecture

The pipeline follows a **modular, manager-based architecture** with configuration-driven components:

```
Document Loading → Chunking → Embeddings → Vector Store → Retrieval → LLM Generation
```

### Core Components & Their Managers

1. **DocumentLoader** (`src/document_processing/loader.py`)
   - Loads PDFs from `data/` directory
   - Preserves metadata (page numbers, source files)
   - Uses LangChain's PyPDFLoader

2. **DocumentChunker** (`src/document_processing/chunker.py`)
   - Three strategies: character, recursive (recommended), semantic
   - Configurable chunk_size (256-2048) and chunk_overlap
   - Returns LangChain Document objects

3. **EmbeddingManager** (`src/embeddings/embedding_manager.py`)
   - Supports 4 models: multilingual-e5-base, paraphrase-multilingual, turkish-bert, turkish-nli
   - Three quantization levels: FP32 (full), FP16 (2x faster), INT8 (4x faster)
   - Handles model loading, quantization, and benchmarking

4. **VectorStoreManager** (`src/vector_stores/vector_store_manager.py`)
   - Two backends: FAISS (fast, in-memory) and Chroma (persistent, hybrid search)
   - Handles persistence to `vector_stores/` directory
   - Auto-loading of existing stores

5. **RetrievalManager** (`src/retrieval/retrieval_manager.py`)
   - Five strategies: basic, multi_query, compression, rerank, hybrid
   - Returns context strings formatted for LLM consumption
   - Configurable top_k for number of chunks retrieved

6. **LLMManager** (`src/llm/llm_manager.py`)
   - Uses Ollama for local LLM serving
   - Supported models: llama3:8b, llama3.1:8b, mistral:7b, qwen2.5:7b
   - Temperature and max_tokens configuration

7. **RAGEvaluator** (`src/evaluation/evaluator.py`)
   - Loads test questions from `evaluation/questions.yaml`
   - Measures retrieval speed, keyword match rate, generation quality
   - Saves results to JSON for comparison

### Configuration System

All experiments are defined via **Pydantic models** (`src/config.py`) and loaded from **YAML files** (`experiments/*.yaml`). This enables:
- Type-safe configuration with validation
- Easy parameter sweeps and A/B testing
- Reproducible experiments

Key config objects:
- `ExperimentConfig`: Root config
- `DocumentConfig`, `ChunkingConfig`, `EmbeddingConfig`, `VectorStoreConfig`, `RetrievalConfig`, `LLMConfig`, `EvaluationConfig`

### Pipeline Orchestration

`RAGPipeline` (`src/pipeline.py`) coordinates all components:
1. `setup_document_processing()` - Loads and chunks PDFs
2. `setup_embeddings()` - Initializes embedding model
3. `setup_vector_store()` - Creates or loads vector index
4. `setup_llm()` - Initializes Ollama LLM
5. `setup_retrieval()` - Configures retrieval strategy
6. `setup_evaluation()` - Prepares evaluator
7. `run_full_pipeline()` - Executes all setup steps
8. `query()` - Retrieves context and generates answers
9. `evaluate()` - Runs test questions and computes metrics

## Critical Design Patterns

### Manager Pattern
Each major component has a Manager class that:
- Takes a config object in constructor
- Provides factory methods (e.g., `EmbeddingManager.create_embeddings()`)
- Encapsulates implementation details
- Returns standard LangChain interfaces

### Lazy Loading
Pipeline components are initialized only when needed (lazy loading in `RAGPipeline.__init__`), allowing partial pipeline execution.

### Configuration-Driven
Almost everything is configurable via YAML. When adding features, expose parameters through config classes.

### Rich Console Output
Uses `rich` library for formatted output. Always use `console.print()` for user-facing messages.

## File Organization

```
src/
├── config.py              # All Pydantic config models and enums
├── pipeline.py            # Main orchestrator (RAGPipeline class)
├── document_processing/   # PDF loading and chunking
├── embeddings/            # Embedding models with quantization
├── vector_stores/         # FAISS and Chroma implementations
├── retrieval/             # Retrieval strategies
├── llm/                   # Ollama integration
└── evaluation/            # Metrics and evaluation framework
```

## Key Dependencies

- **LangChain**: Core RAG framework (document loaders, vector stores, chains)
- **Ollama**: Local LLM serving (requires separate installation)
- **sentence-transformers**: Embedding models
- **transformers**: HuggingFace models and quantization
- **FAISS**: Fast vector similarity search
- **ChromaDB**: Persistent vector database
- **Pydantic**: Configuration validation
- **Rich**: Console output formatting

## Important Constraints

1. **Ollama Must Be Running**: The LLM component requires Ollama service to be active. Check with `ollama list` or `python main.py --check-ollama`.

2. **Data Directory**: PDFs must be in `data/` directory. The pipeline will fail if no documents are found.

3. **Vector Store Persistence**: Vector stores are saved to `vector_stores/`. Use `--rebuild-vector-store` to force recreation (e.g., after changing embeddings or chunking).

4. **No Tests**: This is a learning project without formal tests. Validate changes by running experiments.

5. **Memory Considerations**:
   - Large PDFs + small chunks = many embeddings → high memory
   - Use quantization (FP16/INT8) or reduce batch_size if OOM
   - FAISS loads entire index into memory; Chroma is more memory-efficient

## Common Development Scenarios

### Adding a New Embedding Model
1. Add enum to `EmbeddingModel` in `src/config.py`
2. No code changes needed - SentenceTransformers handles loading
3. Update config YAML to use new model

### Adding a New Retrieval Strategy
1. Add enum to `RetrievalStrategy` in `src/config.py`
2. Implement in `RetrievalManager._create_retriever()` in `src/retrieval/retrieval_manager.py`
3. Follow LangChain's retriever interface

### Adding a New Chunking Strategy
1. Add enum to `ChunkingStrategy` in `src/config.py`
2. Implement in `DocumentChunker._create_splitter()` in `src/document_processing/chunker.py`
3. Return a LangChain text splitter

### Modifying Evaluation Metrics
1. Edit `RAGEvaluator` in `src/evaluation/evaluator.py`
2. Update `evaluate_retrieval()` or `evaluate_generation()` methods
3. Results are saved to JSON automatically

### Creating Custom Experiments
1. Copy `experiments/default_config.yaml`
2. Modify parameters (chunk_size, model_name, retrieval strategy, etc.)
3. Run with `python main.py --config experiments/your_config.yaml`
4. Compare results in `experiments/results/`

## Baseline Comparison

The pipeline includes a non-RAG baseline mode (`baseline.enabled: true` in config):
- Passes the **full document** as context instead of retrieved chunks
- Same LLM, same prompts
- Useful for validating whether RAG actually helps on small datasets
- For KVKK (~50 pages), full context might work as well as RAG

## Quantization Notes

Embedding quantization (FP32 → FP16 → INT8):
- Reduces memory usage and increases speed
- Quality degradation varies by model
- Test with `python main.py --compare-embeddings`

LLM quantization (via Ollama model names):
- Specified in model tag: `llama3:8b-q4_k_m` (4-bit), `llama3:8b-q8_0` (8-bit)
- Default models are usually Q4_K_M quantized
- Pull specific quantization: `ollama pull llama3:8b-q8_0`

## Debugging Tips

1. **Ollama Issues**: Check logs with `ollama logs`, ensure model is pulled with `ollama list`
2. **Embedding Errors**: First run downloads models to `embeddings/` - requires internet
3. **Vector Store Errors**: Delete `vector_stores/` and rebuild with `--rebuild-vector-store`
4. **Evaluation Failures**: Check `evaluation/questions.yaml` exists and is valid YAML
5. **Memory Issues**: Reduce `batch_size`, use quantization, or chunk less documents

## Data Flow Example

```python
# 1. Load PDF
documents = DocumentLoader("data/").load_all_documents()
# → List[Document] with page_content and metadata

# 2. Chunk
chunks = DocumentChunker(config).chunk_documents(documents)
# → List[Document] with smaller page_content

# 3. Embed
embeddings = EmbeddingManager.create_embeddings(config)
# → HuggingFaceEmbeddings instance (LangChain)

# 4. Index
vector_store = VectorStoreManager(config, embeddings)
vector_store.create_vector_store(chunks)
# → FAISS or Chroma vector store

# 5. Retrieve
retriever = RetrievalManager(config, vector_store, llm)
context = retriever.get_context_string("What is KVKK?")
# → String with relevant chunks

# 6. Generate
answer = LLMManager(config).generate_with_context(question, context)
# → String answer from LLM
```

## Philosophy

This codebase is **intentionally over-engineered for learning**:
- More configuration options than necessary
- Verbose logging and statistics
- Heavily commented code
- Multiple equivalent approaches (e.g., 5 retrieval strategies)

A production system would be simpler (fewer options) and more robust (error handling, monitoring, tests). Use this to learn, then simplify when building for real.
