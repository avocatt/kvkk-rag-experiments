# Quick Start Guide

## Prerequisites Checklist
- [ ] Python 3.10+ installed
- [ ] Ollama installed ([ollama.ai](https://ollama.ai))
- [ ] KVKK PDF files ready

## 5-Minute Setup

### 1. Install Dependencies
```bash
# Option A: Use setup script (Linux/Mac)
./setup.sh

# Option B: Manual setup
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install Ollama Model
```bash
# If you don't have llama3 already:
ollama pull llama3:8b
# Or use llama3.1 if you prefer:
# ollama pull llama3.1:8b
```

### 3. Add Your Data
```bash
# Copy your KVKK PDF files to the data directory
cp /path/to/your/kvkk.pdf data/
```

### 4. Run the Pipeline
```bash
python main.py
```

That's it! The pipeline will:
- Load and chunk your PDFs
- Create embeddings
- Build vector store
- Run evaluation
- Show results

## Your First Experiment

### Try Different Chunk Sizes

**Edit experiments/default_config.yaml:**
```yaml
chunking:
  chunk_size: 256  # Try 256, 512, 1024
```

**Run:**
```bash
python main.py --rebuild-vector-store
```

**Compare results** in `experiments/results/`

### Interactive Mode

```bash
python main.py --interactive
```

Ask questions like:
- "KVKK nedir?"
- "Veri sorumlusunun yükümlülükleri nelerdir?"
- "Kişisel veri işleme şartları nelerdir?"

## Understanding Results

After running, check `experiments/results/*.json`:

**Key Metrics:**
- `avg_retrieval_time_ms`: How fast retrieval is (lower = better)
- `avg_keyword_match_rate`: How relevant retrieved docs are (higher = better)
- `avg_generation_time_s`: How fast answers are generated
- `avg_answer_length`: Length of generated answers

## Next Experiments

### 1. Compare Embedding Models
```yaml
# Config 1: Multilingual
embedding:
  model_name: intfloat/multilingual-e5-base

# Config 2: Turkish
embedding:
  model_name: dbmdz/bert-base-turkish-cased
```

### 2. Test Quantization
```bash
python main.py --compare-embeddings
```

### 3. Try Retrieval Strategies
```yaml
retrieval:
  strategy: multi_query  # Or: compression, rerank
```

## Common Issues

**"Ollama is not available"**
```bash
# Check if Ollama is running
ollama list

# If not, start Ollama and pull model
ollama pull llama3:8b
```

**"No PDF files found"**
```bash
# Add PDFs to data directory
ls data/  # Should show your PDF files
```

**Out of Memory**
```yaml
# Reduce batch size
embedding:
  batch_size: 16  # Default is 32

# Or use quantization
embedding:
  quantization: int8  # Or fp16
```

## Learn More

- Read the full [README.md](README.md) for detailed explanations
- Explore the code in `src/` directories
- Check out [notebooks/01_getting_started.ipynb](notebooks/01_getting_started.ipynb)

## Tips

1. **Start with defaults** - Run once before changing anything
2. **Change one thing at a time** - Makes it easier to see what works
3. **Take notes** - Document your findings
4. **Read the code** - It's heavily commented for learning

Happy experimenting! 🚀
