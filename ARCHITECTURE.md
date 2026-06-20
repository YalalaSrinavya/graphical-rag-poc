# ARCHITECTURE: Graphical RAG System Deep Dive

## Table of Contents
1. [System Overview](#system-overview)
2. [Design Decisions](#design-decisions)
3. [Component Deep Dive](#component-deep-dive)
4. [Data Flow](#data-flow)
5. [Scalability Considerations](#scalability-considerations)

---

## System Overview

### What is Graphical RAG?

**Traditional RAG** (Retrieval-Augmented Generation):
```
Query → Vector DB Search → Text Chunks → LLM Reasoning → Answer
```

**Graphical RAG** (for sequence diagrams):
```
Query
  ↓
[Multimodal Retrieval]
├─ Image similarity search (diagram structure)
└─ Text similarity search (metadata, actors, actions)
  ↓
[Retrieved Diagrams + Metadata + Knowledge Graph]
├─ Diagram image (for visual context)
├─ Extracted metadata (actors, steps, critical paths)
└─ Failure propagation graph (dependencies, fallbacks)
  ↓
[Structured LLM Reasoning]
├─ Analyze sequence flow
├─ Identify affected components
├─ Model failure impact
└─ Recommend mitigations
  ↓
[Grounded Answer]
├─ Technical reasoning
├─ Evidence from diagram
└─ Confidence based on graph structure
```

---

## Design Decisions

### 1. Why Hybrid Storage (Vector DB + Knowledge Graph)?

| Storage | Why | What | Limitations |
|---------|-----|------|-------------|
| **Vector DB (ChromaDB)** | Fast similarity search | Diagram images + embeddings | Can hallucinate; needs grounding |
| **Knowledge Graph (SQLite + NetworkX)** | Explicit relationships | Actor dependencies, failure paths | Needs manual construction |

**Decision**: Use both together
- ChromaDB for retrieval (fast, semantic)
- SQLite/NetworkX for reasoning (explainable, grounded)

### 2. Why Not Neo4j?

**Neo4j Pros**:
- Built for graph queries
- Excellent ACID properties
- Scales horizontally

**Neo4j Cons**:
- Requires server (not local-first)
- Overkill for POC
- Complex deployment

**SQLite + NetworkX Pros**:
- File-based (local, portable)
- Zero configuration
- Perfect for POC
- Can migrate to Neo4j later

### 3. Why ChromaDB Over LanceDB?

**LanceDB Pros**:
- Faster for large embeddings
- Better for vector-only workloads

**ChromaDB Pros**:
- Simpler API
- Excellent documentation
- Better for hybrid retrieval

**Decision**: ChromaDB for initial POC; can swap to LanceDB if speed becomes issue

### 4. Why Mock Embeddings Initially?

**Reason 1**: Avoid external dependencies during development
**Reason 2**: Easy to swap with real models later

**Upgrade Path**:
```python
# Phase 1 (POC): Hash-based embeddings
def _generate_text_embedding(text):
    hash_obj = hashlib.sha256(text.encode())
    return [float(x) / 256 for x in hash_obj.digest()]

# Phase 2 (Production): Real embeddings
def _generate_text_embedding(text):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model.encode(text).tolist()

# Phase 3 (Multimodal): Vision embeddings
def _generate_image_embedding(image_path):
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    image = Image.open(image_path)
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)
    return outputs.image_embeds[0].detach().numpy().tolist()
```

---

## Component Deep Dive

### 1. Vector Database Layer (`vector_db.py`)

```python
┌─────────────────────────────────────────┐
│     VectorDatabaseManager               │
├─────────────────────────────────────────┤
│ Collections:                            │
│  ├─ sequence_diagrams                  │
│  │   └─ Image embeddings               │
│  └─ diagram_metadata                   │
│      └─ Text embeddings                │
├─────────────────────────────────────────┤
│ Methods:                                │
│  ├─ add_diagram()                      │
│  ├─ query_diagrams_by_image()          │
│  ├─ query_diagrams_by_text()           │
│  ├─ get_diagram_by_id()                │
│  └─ delete_diagram()                   │
└─────────────────────────────────────────┘
```

**How ChromaDB Works**:

1. **Add Operation**:
   ```
   add_diagram(id, name, image_embedding)
     → ChromaDB creates HNSW index
     → Metadata stored alongside
     → Ready for queries
   ```

2. **Query Operation**:
   ```
   query_by_embedding(embedding)
     → HNSW search returns nearest vectors
     → Distance → Similarity conversion (1 - distance)
     → Top-K results returned
   ```

**Complexity**:
- Add: O(log N) amortized
- Query: O(log N) + O(K*D) where K=top_k, D=dimension

---

### 2. Knowledge Graph Layer (`knowledge_graph.py`)

```python
┌──────────────────────────────────────────────┐
│    SequenceGraphManager                     │
├──────────────────────────────────────────────┤
│ Backend:                                     │
│  ├─ NetworkX (in-memory directed graph)     │
│  └─ SQLite (persistent storage)             │
├──────────────────────────────────────────────┤
│ Node Types:                                  │
│  ├─ SequenceStep                            │
│  │   ├─ actor: "User", "Bank API", etc.    │
│  │   ├─ action: description                 │
│  │   ├─ sequence_number: 1, 2, 3...        │
│  │   ├─ can_fail: bool                      │
│  │   └─ dependencies: [other_step_ids]     │
│  └─ ...                                     │
├──────────────────────────────────────────────┤
│ Edge Types:                                  │
│  ├─ SEQUENCE (A → B always)                │
│  ├─ PARALLEL (A || B)                      │
│  ├─ CONDITIONAL (A → B if condition)       │
│  └─ FALLBACK (B if A fails)                │
├──────────────────────────────────────────────┤
│ Analysis Methods:                            │
│  ├─ get_sequence_path()                     │
│  ├─ analyze_failure_impact()                │
│  ├─ get_dependent_steps()                   │
│  └─ register_failure_scenario()             │
└──────────────────────────────────────────────┘
```

**Graph Structure Example** (PhonePe):

```
                    [User Opens App]
                           ↓
              [User Selects Payment Method]
                           ↓
        ┌──────────────────┴──────────────────┐
        ↓ (SEQUENCE)                         ↓ (FALLBACK if App down)
   [Request Bank Details]            [Use Cached Payment]
        ↓                                    ↓
   [Bank API Response]                      └─→ [Show Error]
        ↓
   [Submit Payment] ──(CRITICAL)──→ [Payment Gateway]
        ↓                                    ↓
   [Card Network Processing]         [Success/Failure]
        ↓
   [Show Confirmation]
```

**Failure Impact Calculation**:

```python
def analyze_failure_impact(diagram_id, failed_step_id):
    # Find all transitive descendants
    blocked_steps = nx.descendants(graph, failed_step_id)
    
    # Check if any blocked steps are critical
    has_critical = any(
        graph.nodes[s]['failure_impact'] == BLOCKING
        for s in blocked_steps
    )
    
    return {
        "directly_blocked": list(graph.successors(failed_step_id)),
        "transitively_blocked": list(blocked_steps),
        "blocks_critical_path": has_critical
    }
```

**Complexity**:
- Add step: O(1)
- Get path: O(N) where N = steps
- Analyze failure: O(N + E) where E = edges

---

### 3. Diagram Processor (`diagram_processor.py`)

**Processing Pipeline**:

```
Sequence Diagram Image
        ↓
┌─ [Validate]
│  └─ Check format, size, existence
│
├─ [Extract Text (OCR)]
│  └─ pytesseract.image_to_string()
│
├─ [Generate Image Embedding]
│  └─ CLIP / Llama-Vision / Hash-based
│
├─ [Extract Metadata]
│  ├─ Actors: "User", "Bank API", etc.
│  ├─ Steps: List of sequence steps
│  ├─ Critical Components: High-impact parts
│  └─ Relationships: How they connect
│
└─ [Output]
   ├─ image_embedding: [0.1, 0.2, ..., 0.3]
   ├─ metadata: {actors, steps, critical_components}
   └─ text_embedding: [0.05, 0.15, ..., 0.25]
```

**Mock vs. Production**:

```python
# Mock (POC): Hash-based for testing
embedding = hashlib.sha256(file_content).digest()

# Production Option 1: CLIP (OpenAI)
from transformers import CLIPProcessor, CLIPModel
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
embedding = model.encode_image(image)

# Production Option 2: Llama-Vision (local)
# Call Ollama endpoint with image
# embedding = ollama.embed("llama2-vision", image_base64)

# Production Option 3: Claude Vision (Anthropic)
# Use claude-3-vision model
# embedding = get_embedding_from_claude(image_base64)
```

---

### 4. LLM Client (`llm_client.py`)

**Reasoning Pipeline**:

```
Query + Diagram + Metadata
        ↓
┌─ [Construct Context]
│  ├─ Diagram title & description
│  ├─ Actor list
│  ├─ Sequence steps (1→2→3...)
│  └─ Known failure scenarios
│
├─ [Add Image]
│  └─ base64-encoded diagram image
│
├─ [Call LLM]
│  ├─ Claude: messages.create(vision_content + text_content)
│  └─ Ollama: POST to endpoint with image
│
└─ [Structured Output]
   └─ Reasoning text (grounded in diagram)
```

**Context Example**:

```
Title: PhonePe Checkout Flow
Description: End-to-end payment checkout from app open to success
Actors: User, PhonePe App, Bank API, Payment Gateway, Card Network

SEQUENCE STEPS:
1. User → PhonePe App: Open PhonePe app
2. User → PhonePe App: Select contact and payment method
3. PhonePe App → Bank API: Request banking details
4. Bank API → PhonePe App: Return account info
5. PhonePe App → Payment Gateway: Submit payment transaction
6. Payment Gateway → Card Network: Route card transaction
7. Card Network → PhonePe App: Return transaction status
8. PhonePe App → User: Display success/failure confirmation

KNOWN FAILURE SCENARIOS:
- If Bank API fails: Steps 4, 5, 6, 7, 8 blocked (CRITICAL)
- If Payment Gateway down: Step 6, 7, 8 blocked (CRITICAL)

USER QUESTION:
If the Banking Database is down, what is the potential impact on the PhonePe checkout flow?

EXPECTED RESPONSE:
If the Banking Database is down:
- Step 4 (Bank API → PhonePe App) fails
- This blocks Step 5 (payment submission)
- Therefore Steps 6, 7, 8 are blocked
- User never reaches payment confirmation
- Status: COMPLETE WORKFLOW FAILURE
```

**LLM Integration Options**:

| Provider | Pros | Cons | Cost |
|----------|------|------|------|
| **Claude** | Multimodal, accurate, reasoning | API calls, latency (2-5s) | ~$0.003 per query |
| **Ollama** | Local, fast, free | Limited model quality, memory | Free (compute) |
| **GPT-4V** | Multimodal, powerful | Expensive, external | ~$0.01 per query |
| **LLaVA** | Local, multimodal | Quality varies | Free (compute) |

---

### 5. RAG Orchestrator (`rag_system.py`)

**Query Workflow**:

```
1. USER QUERY
   "If DB X fails, impact on flow Y?"
        ↓
2. RETRIEVE PHASE
   Vector DB search:
   - Text similarity: "database failure"
   - Returns: [diagram_1, diagram_2, ...]
        ↓
3. AUGMENT PHASE
   Load diagram metadata:
   - Sequence graph (networkx)
   - Failure scenarios (sqlite)
   - Image base64 (for LLM)
        ↓
4. GENERATE PHASE
   LLM reasoning:
   - Input: question + diagram + graph
   - Output: grounded reasoning text
        ↓
5. GROUND PHASE
   Verify against graph:
   - Check claim against sequence steps
   - Verify with failure scenarios
   - Provide evidence links
        ↓
6. RESPONSE
   {
     "question": "...",
     "reasoning": "...",
     "grounding_evidence": [
       "Affected steps: [3, 4, 5, ...]",
       "Criticality: BLOCKING",
       "Recovery: Use cache"
     ]
   }
```

---

## Data Flow

### End-to-End: Upload + Query

```
[USER] "Upload phonpe_checkout.png"
   ↓
[rag_system.upload_diagram()]
   ├─ Validate image
   ├─ Extract metadata via diagram_processor
   │  └─ Return: {actors, steps, critical_components}
   ├─ Generate image_embedding
   ├─ Store in vector_db (ChromaDB)
   │  └─ Two collections:
   │     ├─ sequence_diagrams (image search)
   │     └─ diagram_metadata (text search)
   ├─ Build knowledge graph via knowledge_graph
   │  ├─ Create nodes (SequenceStep objects)
   │  ├─ Create edges (SEQUENCE, PARALLEL, etc.)
   │  ├─ Persist to SQLite
   │  └─ Store in NetworkX for analysis
   └─ Return: diagram_id
        ↓
        
[USER] "Query: 'If Banking DB fails, what happens?'"
   ↓
[rag_system.query()]
   ├─ Retrieve phase:
   │  ├─ Search vector_db.query_diagrams_by_text()
   │  └─ Return: [diagram_1, diagram_2, ...]
   ├─ Augment phase:
   │  ├─ Load sequence_steps from graph_manager
   │  ├─ Load failure_scenarios from graph_manager
   │  └─ Get diagram image (base64)
   ├─ Generate phase:
   │  └─ llm_client.reason_over_diagram()
   │     ├─ Create multimodal prompt
   │     ├─ Include diagram image
   │     ├─ Include sequence graph
   │     └─ Return: reasoning text
   └─ Return: QueryResult
        ↓
[RESPONSE TO USER]
{
  "reasoning": "If Banking DB fails at Step 3, all subsequent steps are blocked...",
  "grounding_evidence": ["Actors: Bank API", "Steps affected: 3-8", ...]
}
```

---

## Scalability Considerations

### Current (POC)

| Component | Limit | Why | Fix |
|-----------|-------|-----|-----|
| Diagrams | ~100 | ChromaDB in-memory | Migrate to LanceDB |
| Steps/diagram | ~50 | SQLite query speed | Add indices |
| Embedding dim | 384 | Storage | Use sparse embeddings |
| Query latency | 2-5s | LLM API call | Cache responses |

### Phase 2 (100-1000 diagrams)

**Vector DB**: Use LanceDB with approximate search
**Graph DB**: Add SQLite indices
**LLM**: Implement response caching

### Phase 3 (1000+ diagrams, production)

**Vector DB**: Migrate to Elasticsearch or specialized vector store
**Graph DB**: Migrate to Neo4j
**LLM**: Self-hosted model or cached endpoint
**Caching**: Redis for LLM responses
**Async**: Background processing for diagram uploads

---

## Key Algorithms

### 1. Failure Impact Analysis

```python
def analyze_failure_impact(graph, failed_step):
    """
    Algorithm: Depth-First Search (DFS) for transitive closure
    """
    visited = set()
    blocked = []
    
    def dfs(node):
        if node in visited:
            return
        visited.add(node)
        blocked.append(node)
        for successor in graph.successors(node):
            dfs(successor)
    
    dfs(failed_step)
    return blocked

# Complexity: O(N + E) where N=nodes, E=edges
```

### 2. Diagram Retrieval (Hybrid Search)

```python
def hybrid_search(vector_db, query_text, query_embedding, top_k=3):
    """
    Algorithm: Combination of text and image search, re-ranked
    """
    # Text search
    text_results = vector_db.query_diagrams_by_text(query_text, top_k=10)
    
    # Image search
    image_results = vector_db.query_diagrams_by_image(query_embedding, top_k=10)
    
    # Combine and re-rank
    combined = {}
    for r in text_results:
        combined[r['id']] = combined.get(r['id'], 0) + r['similarity']
    for r in image_results:
        combined[r['id']] = combined.get(r['id'], 0) + r['similarity']
    
    # Top K by combined score
    results = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{'id': r[0], 'score': r[1]} for r in results]

# Complexity: O(N log N) for sorting
```

### 3. Multi-Hop Reasoning (BFS)

```python
def find_recovery_paths(graph, failed_step, max_hops=3):
    """
    Algorithm: Breadth-First Search for alternative paths
    """
    queue = [(failed_step, 0, [failed_step])]
    paths = []
    
    while queue:
        node, hops, path = queue.pop(0)
        
        if hops > max_hops:
            continue
        
        for successor in graph.successors(node):
            edge_type = graph[node][successor].get('type')
            
            if edge_type in ['FALLBACK', 'CONDITIONAL']:
                paths.append({
                    'path': path + [successor],
                    'type': edge_type,
                    'hops': hops + 1
                })
            
            if hops < max_hops:
                queue.append((successor, hops + 1, path + [successor]))
    
    return paths

# Complexity: O(N^k) where k=max_hops
```

---

**Architecture complete! Ready to implement.** See [README.md](README.md) for usage.
