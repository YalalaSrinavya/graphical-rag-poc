# Graphical RAG for Sequence Diagrams - POC

A proof-of-concept Python system for **Graphical Reasoning over Retrieval-Augmented Generation (RAG)** for sequence diagram analysis. Query an LLM about operational dependencies and failure impacts by retrieving and reasoning over architectural sequence diagrams.

## Overview

This system answers questions like:
- **"If the Banking Database goes down, what is the impact on the PhonePe checkout flow?"**
- **"Which components in the HDFC net banking flow would cause complete system failure?"**
- **"How does the payment system handle Card Network failures?"**

Instead of text-only RAG, it uses **multimodal retrieval** (image + metadata) and **structured reasoning** over sequence diagrams to provide **grounded, non-hallucinating answers**.

## Architecture

```
User Query
    ↓
[Query Router] ← Decides which diagram(s) to retrieve
    ↓
┌──────────────────────┬──────────────────────┐
│   Vector DB (Image)  │  Knowledge Graph     │
│   - Diagram images   │  - Actor dependencies
│   - Embeddings       │  - Sequence flows
│                      │  - Failure paths
└──────────────────────┴──────────────────────┘
    ↓
[Retrieved Diagram + Metadata + Graph]
    ↓
[LLM Reasoning Engine]
    ↓
[Grounded Response + Evidence]
```

### Key Components

1. **Vector Database (ChromaDB)**
   - Stores sequence diagram images and embeddings
   - Semantic search by text (actors, actions, tags) or image similarity
   - Hybrid retrieval strategy

2. **Knowledge Graph (NetworkX + SQLite)**
   - Nodes: Sequence steps with actor, action, dependencies
   - Edges: SEQUENCE, PARALLEL, CONDITIONAL, FALLBACK relationships
   - Failure propagation analysis
   - Impact assessment

3. **Diagram Processor**
   - Image validation and metadata extraction
   - OCR for text extraction (pytesseract)
   - Multimodal embeddings (mock + production patterns)

4. **LLM Client**
   - Claude (Anthropic) - recommended for production
   - Ollama (local) - for offline inference
   - Multimodal reasoning over images + metadata

## Installation

### Prerequisites
- Python 3.8+
- Tesseract (for OCR) - optional but recommended
  - Ubuntu: `sudo apt-get install tesseract-ocr`
  - macOS: `brew install tesseract`
  - Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki

### Setup

```bash
# Clone or navigate to project directory
cd Graphical_RAG_POC

# Install dependencies
pip install -r requirements.txt

# (Optional) For Claude integration, set API key
export ANTHROPIC_API_KEY='sk-ant-...'

# (Optional) For local Ollama, ensure it's running
# ollama run llama2-vision
```

## Quick Start

### 1. Upload a Sequence Diagram

```python
from rag_system import get_rag_system

rag = get_rag_system()

# Upload a diagram
diagram_id = rag.upload_diagram(
    diagram_name="PhonePe Checkout Flow",
    image_path="./data/diagrams/phonpe_checkout.png",
    description="Complete payment flow from app open to success",
    tags=["payment", "banking", "checkout"]
)
```

### 2. Query the System

```python
# Ask a question
result = rag.query(
    question="If the Banking Database goes down, what happens to the checkout flow?",
    query_type="text"
)

print(result.reasoning)
print(result.grounding_evidence)
```

### 3. Analyze Failure Impact

```python
impact = rag.analyze_failure_scenario(
    diagram_id=diagram_id,
    failed_component="Banking Database"
)

print(f"Severity: {impact['severity']}")
print(f"Affected Steps: {impact['affected_steps']}")
print(f"Recovery Strategy: {impact['recovery_strategy']}")
```

### Run Demo

```bash
python demo.py
```

The demo will:
1. Walk through system initialization
2. Show diagram upload workflow
3. Execute sample queries
4. Perform failure analysis
5. Display evidence and reasoning

## Configuration

Edit `config.py` to customize:

```python
# LLM Provider
LLM_PROVIDER = "anthropic"  # or "ollama"
LLM_MODEL = "claude-3-5-sonnet-20241022"

# Vector DB
VECTOR_DB_TYPE = "chroma"
EMBEDDING_DIMENSION = 384

# Query Settings
TOP_K_DIAGRAMS = 3
SIMILARITY_THRESHOLD = 0.7
```

## File Structure

```
Graphical_RAG_POC/
├── config.py                 # Configuration & constants
├── vector_db.py             # ChromaDB integration
├── knowledge_graph.py        # NetworkX + SQLite graph
├── diagram_processor.py      # Image processing & embeddings
├── llm_client.py            # LLM integrations (Claude, Ollama)
├── rag_system.py            # Main orchestrator
├── demo.py                  # Demo script
├── requirements.txt         # Dependencies
├── README.md               # This file
└── data/
    ├── diagrams/           # Sequence diagram images
    ├── vector_db/          # ChromaDB persistent storage
    └── graph_db/           # SQLite knowledge graph
```

## Advanced Usage

### Custom Diagram Metadata Extraction

Modify `diagram_processor.py` to extract metadata from your specific diagram format:

```python
def extract_metadata(self, image_path: str) -> Dict:
    """Extract structured metadata from your diagram."""
    # Use Vision LLM to parse diagram structure
    # Return actors, steps, critical paths
    return {
        "title": "...",
        "actors": [...],
        "sequence_steps": [...],
        "critical_components": [...]
    }
```

### Integrate with Your Database

Replace the mock embeddings in `diagram_processor.py`:

```python
# Production: Use a real vision model
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
image = Image.open(image_path)
inputs = processor(images=image, return_tensors="pt")
outputs = model(**inputs)
embedding = outputs.image_embeds[0].detach().numpy().tolist()
```

### Agentic Diagram Selection

For queries that need to choose between multiple diagrams:

```python
# Use Claude's function calling to decide which diagram to use
agent_prompt = f"""
Available diagrams:
1. PhonePe Checkout Flow
2. HDFC Net Banking Login
3. UPI Transaction Flow

User Question: "{question}"

Which diagram is most relevant? Return JSON with diagram_id and reasoning.
"""

# Call LLM with function calling
# Route to appropriate diagram based on response
```

## Edge Cases & Future Enhancements

### Handled
- ✓ Multi-diagram retrieval with scoring
- ✓ Failure path propagation analysis
- ✓ Grounding evidence tracking
- ✓ Fallback recovery paths

### TODO
- [ ] Agentic workflow for diagram disambiguation
- [ ] Real-time diagram updates and versioning
- [ ] Constraint satisfaction for complex failure scenarios
- [ ] Integration with actual system monitoring APIs
- [ ] Multi-hop reasoning across diagram boundaries
- [ ] Visual highlighting of failure paths on diagrams

## Customization Points

### 1. Add Your Diagrams

Place sequence diagram images in `data/diagrams/` and register them:

```python
for image_file in Path("data/diagrams").glob("*.png"):
    rag.upload_diagram(
        diagram_name=image_file.stem,
        image_path=str(image_file),
        tags=["custom", "sequence"]
    )
```

### 2. Customize Failure Scenarios

Edit failure scenario detection in `rag_system.py`:

```python
# Pre-analyze specific failure types for your diagrams
self.graph_manager.register_failure_scenario(
    diagram_id=diagram_id,
    affected_step=step_id,
    failure_type="DB_CONNECTION_TIMEOUT",
    severity="CRITICAL",
    recovery_path="fallback_cache_layer"
)
```

### 3. Add Domain-Specific Reasoning

Extend `llm_client.py` with custom prompts:

```python
def domain_specific_analysis(self, diagram, question):
    # Add financial domain knowledge
    # Add banking compliance reasoning
    # Add regulatory impact assessment
    pass
```

## Troubleshooting

### "chromadb not installed"
```bash
pip install chromadb
```

### "Tesseract not found"
Ensure Tesseract is installed:
- Ubuntu: `sudo apt-get install tesseract-ocr`
- Check pytesseract config: `pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'` (Windows)

### "ANTHROPIC_API_KEY not set"
```bash
export ANTHROPIC_API_KEY='sk-ant-...'
# or in code:
import os
os.environ['ANTHROPIC_API_KEY'] = 'sk-ant-...'
```

### No diagrams retrieved
- Check similarity threshold in `config.py`
- Verify diagram metadata extraction is working
- Ensure tags and description are descriptive enough

## Performance Optimization

For production use:

1. **Vector DB**: Use LanceDB for faster similarity search
2. **Embedding Model**: Replace mock embeddings with `sentence-transformers`
3. **Graph Queries**: Add SQLite indexes on frequently queried columns
4. **LLM Caching**: Cache LLM responses for repeated queries
5. **Batch Processing**: Process multiple diagrams in parallel

## Contributing

To extend this system:

1. Add new LLM integrations in `llm_client.py`
2. Implement custom failure analysis in `knowledge_graph.py`
3. Add domain-specific metadata extraction in `diagram_processor.py`
4. Create specialized query routers for your use case

## References

- ChromaDB: https://docs.trychroma.com/
- NetworkX: https://networkx.org/
- Claude API: https://docs.anthropic.com/
- Ollama: https://ollama.ai/

## License

MIT License - See LICENSE file for details

---

**Built for reasoning over architectural diagrams with grounding in system structure.**
