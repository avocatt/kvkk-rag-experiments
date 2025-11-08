# Architecture & Design Decisions

This document explains the key architectural decisions and why they were made for this learning-focused RAG pipeline.

## Design Principles

### 1. **Education First**
Every decision prioritizes learning and experimentation over production efficiency.

**Examples:**
- Extensive configuration options (even if some combinations don't make sense)
- Verbose logging and statistics
- Clear separation of concerns
- Heavily commented code

### 2. **Local & Free**
Complete experimentation without costs or privacy concerns.

**Why:**
- Learn without worrying about API costs
- Privacy for sensitive legal documents
- Works offline after initial setup
- Reproducible experiments

### 3. **Modular & Swappable**
Easy to swap components and compare approaches.

**Implementation:**
- Configuration-driven architecture
- Manager classes for each component
- Standard interfaces (LangChain)
- Independent modules

## Component Decisions

### Document Processing

**Decision: Use LangChain's document loaders**

**Alternatives considered:**
- Custom PDF parsing (PyPDF2, pdfplumber)
- OCR for scanned documents

**Why LangChain:**
- Standard `Document` interface
- Metadata preservation
- Integration with rest of pipeline
- Sufficient for learning purposes

**Tradeoff:** Less control over PDF parsing, but faster development

---

### Chunking Strategies

**Decision: Implement 3 strategies (Character, Recursive, Semantic)**

**Why these three:**
1. **Character**: Baseline, simplest approach
2. **Recursive**: Best general-purpose (preserves semantic units)
3. **Semantic**: Most advanced (embedding-based)

**Configuration parameters:**
- `chunk_size`: Direct impact on retrieval granularity
- `chunk_overlap`: Preserves context at boundaries

**Learning insight:** Chunking is often underestimated but critically affects retrieval quality.

---

### Embeddings

**Decision: Support both multilingual and Turkish-specific models**

**Multilingual Models:**
- `multilingual-e5-base`: SOTA multilingual performance
- `paraphrase-multilingual-mpnet`: Smaller, faster

**Turkish-Specific:**
- `bert-base-turkish-cased`: Foundation Turkish model
- `turkish-nli-stsb`: Specialized for semantic similarity

**Why both:**
- Compare general vs specialized models
- Understand tradeoffs for Turkish legal text
- Real-world decision: "Should I use a specialized model?"

**Quantization (FP32/FP16/INT8):**
- **FP32**: Baseline quality
- **FP16**: ~2x speed, minimal quality loss
- **INT8**: ~4x speed, some quality loss

**Learning insight:** Quantization is often overlooked but crucial for production deployment.

---

### Vector Stores

**Decision: Support both FAISS and Chroma**

**FAISS:**
- **Pros**: Blazing fast, in-memory, simple
- **Cons**: No metadata filtering, no persistence by default
- **Use case**: Quick experiments, speed testing

**Chroma:**
- **Pros**: Persistent, metadata filtering, hybrid search
- **Cons**: Slightly slower, more complex
- **Use case**: Advanced retrieval, production-like setup

**Learning insight:** Vector store choice matters less than people think for small datasets (<100k docs), but dramatically affects large-scale systems.

---

### Retrieval Strategies

**Decision: Implement 5 strategies with increasing complexity**

1. **Basic Similarity Search**
   - Simplest: Query → top-k similar chunks
   - Baseline for comparison

2. **Multi-Query Retrieval**
   - Generates query variations (uses LLM)
   - Better recall (finds more relevant docs)
   - Slower (multiple searches + LLM call)

3. **Contextual Compression**
   - Retrieves more docs initially, compresses to relevant
   - Better precision (filters noise)
   - Uses LLM to extract relevant parts

4. **Reranking**
   - Retrieve many, rerank, keep best
   - Better ordering of results
   - Can use cross-encoder models

5. **Hybrid Search** (Chroma only)
   - Combines keyword + semantic search
   - Best of both worlds
   - Requires specific vector store

**Learning insight:** Advanced retrieval can significantly improve RAG, but adds complexity and latency.

---

### LLM Integration

**Decision: Use Ollama for local LLMs**

**Why Ollama:**
- Easy to use (like Docker for LLMs)
- No API keys or costs
- Supports quantization
- Active development

**Supported Models:**
- **Llama 3.1**: Best general performance
- **Mistral**: Fast and efficient
- **Qwen 2.5**: Excellent for Turkish/non-English

**Alternative considered:**
- HuggingFace Transformers directly (more control, more complexity)
- API services (costs money, not learning-friendly)

**Learning insight:** Model quantization (Q8, Q4) dramatically affects speed/memory but quality degradation varies by model.

---

### Evaluation Framework

**Decision: Multi-faceted evaluation**

**Metrics:**
1. **Retrieval metrics**: Speed, precision (keyword matching)
2. **Generation metrics**: Speed, quality (keyword matching)
3. **End-to-end metrics**: Total latency, answer quality

**Why keyword matching:**
- Simple to implement
- Works without gold-standard answers
- Good proxy for relevance

**What's missing (intentionally):**
- Semantic similarity (would need another model)
- Human evaluation (too slow for iteration)
- BLEU/ROUGE (not meaningful for QA)

**Learning insight:** Simple metrics enable fast iteration. Perfect metrics enable... nothing (too slow).

---

### Baseline Comparison

**Decision: Include non-RAG baseline**

**Why this matters:**
- With small datasets (<50 pages), full context might work better
- RAG adds complexity; verify it actually helps
- Understand the RAG tax (latency, retrieval errors)

**Implementation:**
- Pass full document as context
- Same LLM, same prompts
- Compare metrics

**Learning insight:** RAG isn't always the answer. Small, well-structured documents might not need it.

---

## Configuration Design

**Decision: YAML + Pydantic**

**Why:**
- **YAML**: Human-readable, easy to edit
- **Pydantic**: Type safety, validation, IDE support

**Benefits:**
- Change configs without touching code
- Validate configurations at startup
- Document config options via type hints
- Easy to share experiments

**Structure:**
```
config.py → defines all options and types
experiments/*.yaml → concrete configurations
```

---

## Code Organization

```
src/
├── config.py              # Central configuration (Pydantic models)
├── pipeline.py            # Orchestrator (ties everything together)
├── document_processing/   # Loading + chunking
├── embeddings/            # Embeddings + quantization
├── vector_stores/         # FAISS + Chroma
├── retrieval/             # Retrieval strategies
├── llm/                   # Ollama integration
└── evaluation/            # Metrics + evaluation
```

**Design patterns:**
- **Manager classes**: Each component has a Manager (e.g., EmbeddingManager)
- **Configuration objects**: Every component takes a config object
- **Rich output**: Beautiful console output for better UX
- **Documentation**: Extensive docstrings and comments

---

## What This Pipeline Doesn't Do (And Why)

### Not Included:

1. **API Server**
   - Focus: Learning, not deployment
   - Easy to add with FastAPI/Flask later

2. **Advanced Reranking Models**
   - Would add another dependency
   - Basic reranking sufficient for learning

3. **Multi-modal RAG**
   - Legal text is primarily text
   - Adds significant complexity

4. **Production Monitoring**
   - Focus on experimentation
   - Basic metrics provided

5. **Database Storage**
   - Local files sufficient
   - Easier to inspect/debug

6. **Authentication/Authorization**
   - Not relevant for learning

7. **Distributed/Scalable Architecture**
   - Dataset is small
   - Single machine sufficient

---

## Trade-offs Made

### Speed vs Clarity
**Choice:** Clarity
- More verbose code
- More logging
- Easier to understand

### Flexibility vs Simplicity
**Choice:** Flexibility
- Many configuration options
- Can be overwhelming
- Better for learning

### Production-Ready vs Learning-Friendly
**Choice:** Learning-friendly
- Not optimized for production
- Focuses on experimentation
- Easier to modify

---

## Extending the Pipeline

### Easy Additions:
- New embedding models (add to enum, works immediately)
- New chunking strategies (implement `_create_splitter()`)
- New retrieval strategies (add to `RetrievalStrategy` enum)
- Custom metrics (extend `RAGEvaluator`)

### Requires More Work:
- Different document types (need new loaders)
- Web search integration (new component)
- Multi-modal support (significant refactoring)
- Distributed processing (architecture change)

---

## Lessons for Production

If you were to build a production RAG system, what would you change?

### Must Add:
1. **Proper error handling**: Currently minimal
2. **Monitoring**: Latency, errors, quality metrics
3. **Caching**: Results, embeddings, vector searches
4. **Rate limiting**: Protect services
5. **Authentication**: Secure access
6. **Logging**: Structured logs, not console output
7. **Testing**: Unit tests, integration tests
8. **CI/CD**: Automated deployment

### Probably Change:
1. **Vector store**: Use managed service (Pinecone, Weaviate)
2. **LLM**: Use API (Claude, GPT-4) for better quality
3. **Configuration**: Environment-based, not file-based
4. **Evaluation**: Continuous, automated, comprehensive
5. **Storage**: Database, not local files

### Keep:
1. **Modular architecture**: Works well
2. **Configuration-driven**: Easy to tune
3. **Manager pattern**: Clean separation
4. **Evaluation framework**: Core concept is sound

---

## Questions This Project Helps Answer

1. **"How much does chunk size actually matter?"**
   → Run experiments with 256, 512, 1024 and see

2. **"Is a Turkish-specific model worth it?"**
   → Compare multilingual vs Turkish and measure

3. **"Does quantization hurt quality too much?"**
   → Benchmark FP32 vs FP16 vs INT8

4. **"Which retrieval strategy is best?"**
   → Test all and compare metrics

5. **"Do I even need RAG for small datasets?"**
   → Run baseline comparison

6. **"What's the speed/quality tradeoff?"**
   → Measure everything and analyze

---

## Final Thoughts

This pipeline is intentionally over-engineered for learning purposes. A production system would be simpler in some ways (fewer options) and more complex in others (monitoring, scaling).

The goal is to provide a playground for understanding RAG deeply through experimentation. Every parameter is exposed, every metric is measured, and every decision point is explicit.

**Use it to learn, then simplify when you build for real.**
