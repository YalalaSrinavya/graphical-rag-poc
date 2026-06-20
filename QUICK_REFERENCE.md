# QUICK REFERENCE: Graphical RAG API

## Core Classes

### GraphicalRAGSystem

```python
from rag_system import get_rag_system

rag = get_rag_system()
```

#### Upload Diagram
```python
diagram_id = rag.upload_diagram(
    diagram_name="PhonePe Checkout",
    image_path="data/diagrams/phonpe.png",
    description="Payment flow from app to success",
    tags=["payment", "banking"]
)
```

#### Query System
```python
result = rag.query(
    question="If Banking DB fails, what happens?",
    query_type="text"  # or "image"
)

print(result.reasoning)              # LLM analysis
print(result.retrieved_diagrams)     # Which diagrams matched
print(result.grounding_evidence)     # Evidence from graph
```

#### Analyze Failure
```python
impact = rag.analyze_failure_scenario(
    diagram_id=diagram_id,
    failed_component="Banking Database"
)

print(impact["severity"])            # CRITICAL, HIGH, MEDIUM
print(impact["affected_steps"])      # [4, 5, 6, 7]
print(impact["recovery_strategy"])   # How to recover
```

---

## Vector DB API

```python
from vector_db import get_vector_db

vdb = get_vector_db()
```

### Search
```python
# Text search
results = vdb.query_diagrams_by_text(
    query_text="database failure impact",
    top_k=3,
    threshold=0.7
)

# Image search
results = vdb.query_diagrams_by_image(
    query_embedding=[0.1, 0.2, ...],
    top_k=3,
    threshold=0.7
)

# Get specific diagram
diagram = vdb.get_diagram_by_id(diagram_id)
```

### Manage
```python
# Add
vdb.add_diagram(
    diagram_id="...",
    diagram_name="...",
    image_path="...",
    image_embedding=[...],
    metadata={...},
    tags=[...]
)

# Delete
vdb.delete_diagram(diagram_id)
```

---

## Knowledge Graph API

```python
from knowledge_graph import get_graph_manager, SequenceStep, RelationshipType

graph = get_graph_manager()
```

### Build Graph
```python
# Add diagram
graph.add_diagram(diagram_id, name, description)

# Add step
step = SequenceStep(
    step_id="step_1",
    diagram_id="diagram_1",
    actor="User",
    action="Opens app",
    sequence_number=1,
    can_fail=False,
    failure_impact=FailureImpact.NON_CRITICAL
)
graph.add_step(step)

# Add edge
graph.add_edge(
    from_step="step_1",
    to_step="step_2",
    relationship_type=RelationshipType.SEQUENCE,
    label="Followed by"
)
```

### Query Graph
```python
# Get sequence
path = graph.get_sequence_path(diagram_id)
# Returns: [step1, step2, step3, ...]

# Get dependencies
downstream = graph.get_dependent_steps("step_1")
upstream = graph.get_upstream_steps("step_2")

# Analyze impact
impact = graph.analyze_failure_impact(diagram_id, "step_3")
# Returns: {directly_blocked, transitively_blocked, blocks_critical_path}

# Get failures
scenarios = graph.get_failure_scenarios(diagram_id)
```

### Register Failures
```python
scenario_id = graph.register_failure_scenario(
    diagram_id=diagram_id,
    affected_step="step_3",
    failure_type="DATABASE_TIMEOUT",
    severity="CRITICAL",
    recovery_path="cache_layer"
)
```

---

## Diagram Processor API

```python
from diagram_processor import get_diagram_processor

processor = get_diagram_processor()
```

### Process Image
```python
# Validate
valid, msg = processor.validate_image("data/diagrams/diagram.png")

# Extract text (OCR)
text = processor.extract_text_from_image("data/diagrams/diagram.png")

# Generate embedding
embedding = processor.generate_image_embedding("data/diagrams/diagram.png")
# Returns: List[float] of dimension 384

# Extract metadata
metadata = processor.extract_metadata("data/diagrams/diagram.png")
# Returns: {
#   "title": "...",
#   "actors": [...],
#   "steps_count": 5,
#   "sequence_steps": [{num, from, to, action, failure_critical}, ...],
#   "critical_components": [...]
# }

# To base64
b64 = processor.image_to_base64("data/diagrams/diagram.png")
```

---

## LLM Client API

```python
from llm_client import get_llm_client

llm = get_llm_client()
```

### Reasoning
```python
# Over diagram
answer = llm.reason_over_diagram(
    question="What happens if X fails?",
    diagram_image_base64=b64_image,
    diagram_metadata=metadata,
    failure_scenarios=[...]
)

# Analyze failure
analysis = llm.analyze_failure_impact(
    diagram_metadata=metadata,
    failure_component="Banking DB",
    failure_scenarios=[...]
)
# Returns: {
#   "component": "Banking DB",
#   "failure_type": "...",
#   "affected_steps": [4, 5, 6],
#   "business_impact": "...",
#   "recovery_strategy": "...",
#   "severity": "CRITICAL"
# }
```

---

## Configuration

Edit `config.py`:

```python
# LLM
LLM_PROVIDER = "anthropic"  # or "ollama"
LLM_MODEL = "claude-3-5-sonnet-20241022"

# Vector DB
VECTOR_DB_TYPE = "chroma"
EMBEDDING_DIMENSION = 384

# Search
TOP_K_DIAGRAMS = 3
SIMILARITY_THRESHOLD = 0.7

# Paths
DIAGRAMS_DIR = Path("data/diagrams")
VECTOR_DB_PATH = Path("data/vector_db")
GRAPH_DB_PATH = Path("data/graph_db")
```

---

## Common Workflows

### Workflow 1: Upload & Query

```python
rag = get_rag_system()

# 1. Upload
diagram_id = rag.upload_diagram(
    diagram_name="Payment Flow",
    image_path="data/diagrams/payment.png",
    tags=["payment"]
)

# 2. Query
result = rag.query(
    question="If payment gateway fails?",
    query_type="text"
)

# 3. Show results
print(f"Reasoning: {result.reasoning}")
print(f"Evidence: {result.grounding_evidence}")
```

### Workflow 2: Batch Upload

```python
from pathlib import Path

rag = get_rag_system()

for image_file in Path("data/diagrams").glob("*.png"):
    rag.upload_diagram(
        diagram_name=image_file.stem,
        image_path=str(image_file),
        tags=["auto"]
    )
    print(f"✓ Uploaded {image_file.name}")
```

### Workflow 3: Failure Analysis

```python
rag = get_rag_system()

# Get scenarios
graph = get_graph_manager()
scenarios = graph.get_failure_scenarios(diagram_id)

# Analyze each
for scenario in scenarios:
    impact = rag.analyze_failure_scenario(
        diagram_id=diagram_id,
        failed_component=scenario["affected_step"]
    )
    print(f"{scenario['affected_step']}: {impact['severity']}")
```

### Workflow 4: Multi-Query

```python
rag = get_rag_system()

questions = [
    "What are critical components?",
    "What happens if DB fails?",
    "Which steps are parallel?",
    "What is the recovery path?"
]

for q in questions:
    result = rag.query(q, query_type="text")
    print(f"Q: {q}")
    print(f"A: {result.reasoning}\n")
```

---

## Data Structures

### QueryResult
```python
{
    "question": str,
    "retrieved_diagrams": [
        {
            "diagram_id": str,
            "name": str,
            "similarity": float
        }
    ],
    "reasoning": str,
    "failure_analysis": Optional[Dict],
    "grounding_evidence": List[str]
}
```

### SequenceStep
```python
{
    "step_id": str,
    "diagram_id": str,
    "actor": str,
    "action": str,
    "sequence_number": int,
    "can_fail": bool,
    "failure_impact": "BLOCKING" | "DEGRADED" | "NON_CRITICAL",
    "dependencies": List[str]
}
```

### Edge
```python
{
    "from_step": str,
    "to_step": str,
    "relationship_type": "SEQUENCE" | "PARALLEL" | "CONDITIONAL" | "FALLBACK",
    "label": str
}
```

---

## Environment Variables

```bash
# Required for Claude
export ANTHROPIC_API_KEY=sk-ant-...

# Optional
export OLLAMA_BASE_URL=http://localhost:11434
export PYTHONPATH=.
```

---

## Performance

| Operation | Latency | Notes |
|-----------|---------|-------|
| Upload diagram | 1-3s | Depends on image size |
| Query (text) | 2-5s | Mostly LLM time |
| Query (image) | 3-6s | Image embedding + LLM |
| Failure analysis | 2-4s | LLM reasoning |
| First vector search | 100-500ms | Building indices |
| Subsequent searches | 10-50ms | Very fast |
| Graph query | <10ms | In-memory |

---

## Troubleshooting

| Error | Cause | Solution |
|-------|-------|----------|
| `No modules named chromadb` | Not installed | `pip install chromadb` |
| `TesseractNotFoundError` | OCR not installed | Install Tesseract |
| `APIConnectionError` | No API key | `set ANTHROPIC_API_KEY=...` |
| `No diagrams retrieved` | Low similarity | Lower `SIMILARITY_THRESHOLD` |
| `Image not found` | Wrong path | Check file exists |

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Set API key
set ANTHROPIC_API_KEY=sk-ant-your-key

# 3. Run demo
python demo.py

# 4. Use in your code
from rag_system import get_rag_system
rag = get_rag_system()
result = rag.query("Your question", query_type="text")
print(result.reasoning)
```

---

## More Info

- Full guide: `README.md`
- Setup: `INSTALLATION.md`
- Design: `ARCHITECTURE.md`
- Advanced: `EDGE_CASES.md`
- Getting started: `GETTING_STARTED.md`

---

**Built for grounded reasoning over architectural diagrams.** 🎯
