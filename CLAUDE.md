# KVKK RAG experiments

Learning project: a configurable retrieval-augmented question-answering pipeline over the Turkish data protection law. Every component is chosen in YAML (`experiments/*.yaml`, validated by the models in `src/config.py`). README.md and QUICKSTART.md cover setup.

## Run

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py --help
```

## Things the code does not show

- The LLM runs on a local model server that must be started separately; `python main.py --check-ollama` checks it.
- Source PDFs go in `data/` and are not committed. The pipeline fails if `data/` is empty.
- After changing chunking or the embedding model, rerun with `--rebuild-vector-store`; otherwise the old index under `vector_stores/` is silently reused.
- The first run downloads embedding models (needs internet, several GB with the full requirements).
- New options belong in the config models, not as hardcoded values, so experiments stay reproducible from YAML.
- There are no tests. Validate a change with `python main.py --evaluate-only` and compare `experiments/results/`.
