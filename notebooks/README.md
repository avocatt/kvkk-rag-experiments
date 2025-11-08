# Jupyter Notebooks for KVKK RAG Pipeline

This directory contains interactive Jupyter notebooks for exploring the RAG pipeline.

## Getting Started

### Option 1: Run from notebooks directory (Recommended)

```bash
cd notebooks
jupyter notebook
```

Then open `01_getting_started.ipynb`. The notebook is configured to work from this directory.

### Option 2: Run from project root

```bash
jupyter notebook
```

Navigate to `notebooks/01_getting_started.ipynb`. You may need to adjust paths in the notebook.

## Path Configuration

The notebooks are configured to run from the `notebooks/` directory. Key paths:

```python
# Configuration file
config_path = Path("../experiments/default_config.yaml")

# Paths are fixed for notebook directory
config.document.data_dir = Path("../data")
config.vector_store.persist_dir = Path("../vector_stores")
config.evaluation.output_dir = Path("../experiments/results")
config.evaluation.test_questions_file = Path("../evaluation/questions.yaml")
```

## Troubleshooting

### "No PDF files found"
**Cause:** Running from wrong directory or data path incorrect

**Fix:** Make sure:
1. You have PDF files in `/kvkk-rag-pipeline/data/`
2. Run notebook from `/kvkk-rag-pipeline/notebooks/` directory
3. Cell 2 in `01_getting_started.ipynb` has the path fixes

### "Module not found" errors
**Cause:** Virtual environment not activated

**Fix:**
```bash
source ../venv/bin/activate  # From notebooks directory
jupyter notebook
```

Or install Jupyter in your venv:
```bash
cd ..
source venv/bin/activate
pip install jupyter ipywidgets
cd notebooks
jupyter notebook
```

## Available Notebooks

### 01_getting_started.ipynb
- Complete walkthrough of the RAG pipeline
- Load documents and create embeddings
- Test different configurations
- Run evaluations
- Compare retrieval strategies

## Tips

1. **Restart kernel** if you modify source code
2. **Run cells in order** - later cells depend on earlier ones
3. **Check Ollama** is running before starting
4. **Save results** before experimenting with different configs

## Next Steps

After completing `01_getting_started.ipynb`, try:
1. Creating your own test questions in `../evaluation/questions.yaml`
2. Experimenting with different chunk sizes
3. Comparing embedding models
4. Testing retrieval strategies
