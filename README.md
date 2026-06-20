# Graphical RAG for Sequence Diagrams

A **100% local, free** Retrieval-Augmented Generation system that reasons over
**sequence diagrams**. Ask natural-language questions about operational
dependencies and failure impacts, and get grounded answers backed by a
knowledge graph — all running on your machine via [Ollama](https://ollama.com),
with **no paid APIs**.

Example questions:
- "If the Bank API goes down, what is the impact on the PhonePe checkout flow?"
- "Which components in the HDFC login flow would block user access?"
- "How does the payment flow handle Card Network failures?"

## How it works

```
Your question
     │
     ▼
[nomic-embed-text]  ── embeds query ──►  ChromaDB (semantic retrieval)
     │                                        │
     │                              best-matching diagram
     ▼                                        ▼
Knowledge Graph (NetworkX + SQLite)   diagram image + metadata
  - sequence steps & edges                    │
  - deterministic failure impact              ▼
     └──────────────►  [llava] sees the diagram + [qwen2.5] reasons
                                              │
                                              ▼
                              Grounded answer + evidence
```

Three local models, each with one job:

| Model              | Role                                             |
|--------------------|--------------------------------------------------|
| `nomic-embed-text` | Embeddings for semantic retrieval                |
| `llava`            | Vision — reads the diagram image                 |
| `qwen2.5`          | Text reasoning + structured JSON (failure analysis) |

## Installation

### 1. Install Ollama and pull the models
```bash
# https://ollama.com/download
ollama pull nomic-embed-text
ollama pull qwen2.5
ollama pull llava
```
Make sure the Ollama server is running (`ollama serve`, or it runs as a service).

### 2. Install Python dependencies
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. (Optional) configure
Copy `.env.example` to `.env` to override models, the Ollama URL, or thresholds.
Defaults already target a local Ollama setup.

## Usage

The easiest entry point is the CLI (`app.py`):

```bash
# Index a sequence-diagram image (PNG/JPG)
python app.py add path/to/diagram.png --name "PhonePe Checkout Flow" --tags payment,banking

# List indexed diagrams
python app.py list

# Ask a question
python app.py query "If the Bank API goes down, what breaks in the checkout flow?"

# Analyze the impact of a component failure
python app.py failure "PhonePe Checkout Flow" "Bank API"

# Interactive chat loop
python app.py chat

# No arguments → interactive menu
python app.py
```

Or run the guided end-to-end demo (auto-creates placeholder diagrams):
```bash
python demo.py
```

### Use it from Python
```python
from rag_system import get_rag_system

rag = get_rag_system()
diagram_id = rag.upload_diagram(
    diagram_name="PhonePe Checkout Flow",
    image_path="data/diagrams/phonpe_checkout.png",
    tags=["payment", "banking"],
)

result = rag.query("If the Bank API fails, what is the impact?")
print(result.reasoning)
print(result.grounding_evidence)

impact = rag.analyze_failure_scenario(diagram_id, "Bank API")
print(impact["severity"], impact["affected_steps"])
```

## Project structure

```
config.py            # Local-model config (env-overridable)
embeddings.py        # Ollama embeddings (nomic-embed-text) + offline fallback
diagram_processor.py # Image validation, OCR, llava-based metadata extraction
vector_db.py         # ChromaDB: stores embeddings + full metadata
knowledge_graph.py   # NetworkX + SQLite; rehydrates graph on startup
llm_client.py        # OllamaClient (llava + qwen2.5) and optional ClaudeClient
rag_system.py        # Orchestrator (upload / query / failure analysis)
app.py               # Command-line app
demo.py              # End-to-end demo
data/                # Generated at runtime (gitignored)
```

## How failure analysis stays grounded

`analyze_failure_scenario` does **not** rely on the LLM to compute impact. It:
1. Finds the steps the failed component participates in.
2. Uses the **knowledge graph** (`networkx.descendants`) to compute exactly
   which downstream steps are blocked and whether a critical path is broken.
3. Then asks `qwen2.5` only to narrate the business impact / recovery — grounded
   on the deterministic graph result.

## Notes & tips

- **Performance:** `llava` reasoning on CPU can take minutes per query; a GPU is
  much faster. For quick text-only experiments you can set
  `USE_VISION_METADATA=false` and rely on metadata + `qwen2.5`.
- **Offline embeddings fallback:** if Ollama is unreachable, embeddings fall
  back to a non-semantic hash so the app still runs (retrieval quality drops);
  start Ollama for real retrieval.
- **Resetting state:** delete `data/vector_db/` and `data/sequence_flows.db` to
  start fresh (e.g. after changing the embedding model/dimension).
- **Optional paid backend:** set `LLM_PROVIDER=anthropic` and
  `pip install anthropic` to use Claude instead of local models.

## License
MIT
