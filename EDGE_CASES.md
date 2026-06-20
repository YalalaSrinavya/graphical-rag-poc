# Graphical RAG - Step 4: Edge Cases & Agentic Workflows

## Executive Summary

This document addresses handling complex scenarios where:
1. **Ambiguous queries** might match multiple diagrams
2. **Multi-hop reasoning** across diagram boundaries
3. **Function calling** for intelligent diagram selection
4. **Constraint-based failure analysis** for compliance scenarios

---

## 4.1 Agentic Diagram Selection

### Problem
User asks: *"What happens if the database is unavailable in our payment system?"*

This is ambiguous because:
- Multiple diagrams have database components (PhonePe, HDFC, UPI)
- User might want comparison across flows
- System must ask clarifying questions or reason about context

### Solution: Function Calling Workflow

```python
from enum import Enum
from typing import Dict, List

class DiagramSelectionAgent:
    """
    Uses Claude's function calling to intelligently select diagrams.
    """
    
    def __init__(self, rag_system):
        self.rag = rag_system
        self.llm_client = get_llm_client()
    
    def select_diagrams_for_query(self, question: str) -> List[str]:
        """
        Use Claude to decide which diagrams are relevant.
        
        Returns diagram IDs in priority order.
        """
        
        # Get list of available diagrams
        available_diagrams = self._get_available_diagrams()
        
        # Prepare function calling prompt
        function_prompt = f"""
You are analyzing a user query to determine which system architecture diagrams are relevant.

User Query: "{question}"

Available Diagrams:
{self._format_diagrams(available_diagrams)}

Your task: Select the most relevant diagram(s) for answering this question.
Respond with a JSON object:
{{
    "selected_diagram_ids": ["id1", "id2"],
    "reasoning": "Why these diagrams are relevant",
    "needs_clarification": false,
    "clarifying_question": null
}}

If the query is ambiguous, set needs_clarification=true and provide a clarifying_question.
"""
        
        # Call Claude with structured output
        response = self.llm_client.client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=512,
            messages=[{"role": "user", "content": function_prompt}]
        )
        
        import json
        response_text = response.content[0].text
        
        # Parse JSON response
        import re
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            
            if result.get("needs_clarification"):
                print(f"Clarification needed: {result.get('clarifying_question')}")
                # In interactive mode, ask user
                # user_response = input("Your answer: ")
                # Re-query with user response
            
            return result.get("selected_diagram_ids", [])
        
        return []
    
    def _get_available_diagrams(self) -> List[Dict]:
        """Get list of all indexed diagrams with metadata."""
        # Query vector DB for all diagrams
        # Return: [{"id": "...", "name": "...", "description": "..."}, ...]
        pass
    
    def _format_diagrams(self, diagrams: List[Dict]) -> str:
        """Format diagrams for presentation to LLM."""
        lines = []
        for diag in diagrams:
            lines.append(f"- {diag['name']} ({diag['id']})")
            lines.append(f"  Description: {diag['description']}")
        return "\n".join(lines)


# Usage
agent = DiagramSelectionAgent(rag)
selected_ids = agent.select_diagrams_for_query(
    "What happens if the database is unavailable?"
)
# Results: [diagram_id_phonpe, diagram_id_hdfc] (in priority order)
```

### Implementation in RAG System

```python
class GraphicalRAGSystem:
    def query_with_agent(self, question: str) -> QueryResult:
        """
        Enhanced query method with agentic diagram selection.
        """
        # Step 1: Use agent to select relevant diagrams
        agent = DiagramSelectionAgent(self)
        selected_diagram_ids = agent.select_diagrams_for_query(question)
        
        if not selected_diagram_ids:
            # Fallback to similarity search
            results_text = self.vector_db.query_diagrams_by_text(question, top_k=1)
            selected_diagram_ids = [r["diagram_id"] for r in results_text]
        
        # Step 2: Reason over each selected diagram
        all_reasonings = []
        for diagram_id in selected_diagram_ids[:3]:  # Limit to top 3
            reasoning = self._reason_over_single_diagram(question, diagram_id)
            all_reasonings.append({
                "diagram_id": diagram_id,
                "reasoning": reasoning
            })
        
        # Step 3: Synthesize across diagrams
        synthetic_answer = self._synthesize_multi_diagram_reasoning(
            question, all_reasonings
        )
        
        return QueryResult(
            question=question,
            reasoning=synthetic_answer,
            grounding_evidence=[r["diagram_id"] for r in all_reasonings]
        )
    
    def _synthesize_multi_diagram_reasoning(self, question: str, reasonings: List[Dict]) -> str:
        """
        Combine reasoning from multiple diagrams into cohesive answer.
        """
        synthesis_prompt = f"""
User Question: {question}

Analysis from multiple system diagrams:
"""
        for r in reasonings:
            synthesis_prompt += f"\n\n--- Diagram: {r['diagram_id']} ---\n{r['reasoning']}"
        
        synthesis_prompt += """

Provide a unified analysis that:
1. Compares impact across diagrams
2. Identifies common failure points
3. Recommends holistic mitigation strategy
"""
        
        response = self.llm_client.client.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": synthesis_prompt}]
        )
        
        return response.content[0].text
```

---

## 4.2 Multi-Hop Reasoning Across Diagrams

### Problem
**Cross-diagram queries**: *"If the Payment Gateway is down, which user flows are affected and what are their recovery paths?"*

This requires:
1. Identify which diagrams contain "Payment Gateway"
2. Find all affected steps in each diagram
3. Identify recovery paths or fallback flows in other diagrams
4. Synthesize cross-diagram impact

### Solution: Graph Linkage

```python
class CrossDiagramAnalyzer:
    """
    Analyzes failure impact across multiple diagrams.
    """
    
    def __init__(self, graph_manager, vector_db):
        self.graph_manager = graph_manager
        self.vector_db = vector_db
    
    def find_component_impact_across_diagrams(self, component_name: str) -> Dict:
        """
        Find all diagrams containing a component and analyze failure impact.
        """
        import sqlite3
        from config import GRAPH_DB_PATH_SQLITE
        
        # Step 1: Find all diagrams with this component
        conn = sqlite3.connect(GRAPH_DB_PATH_SQLITE)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT DISTINCT diagram_id 
            FROM sequence_steps 
            WHERE actor LIKE ? OR action LIKE ?
        """, (f"%{component_name}%", f"%{component_name}%"))
        
        affected_diagrams = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        impact_map = {}
        
        # Step 2: Analyze impact in each diagram
        for diagram_id in affected_diagrams:
            # Find steps involving this component
            sequence_steps = self.graph_manager.get_sequence_path(diagram_id)
            affected_steps = [
                s for s in sequence_steps 
                if component_name in s.get("actor", "") or component_name in s.get("action", "")
            ]
            
            if affected_steps:
                # Analyze failure propagation
                impact_map[diagram_id] = {
                    "affected_steps": [s["step_id"] for s in affected_steps],
                    "failure_scenarios": self.graph_manager.get_failure_scenarios(diagram_id),
                    "recovery_paths": self._find_recovery_paths(diagram_id, affected_steps)
                }
        
        return impact_map
    
    def _find_recovery_paths(self, diagram_id: str, affected_steps: List[Dict]) -> List[Dict]:
        """
        Identify alternative paths or fallback mechanisms in the sequence graph.
        """
        import networkx as nx
        
        # Reconstruct graph for this diagram
        conn = sqlite3.connect(GRAPH_DB_PATH_SQLITE)
        cursor = conn.cursor()
        
        G = nx.DiGraph()
        
        # Add edges
        cursor.execute("""
            SELECT from_step, to_step, relationship_type 
            FROM edges 
            WHERE from_step IN (
                SELECT step_id FROM sequence_steps WHERE diagram_id = ?
            )
        """, (diagram_id,))
        
        for from_step, to_step, rel_type in cursor.fetchall():
            G.add_edge(from_step, to_step, type=rel_type)
        
        conn.close()
        
        recovery_paths = []
        
        # For each affected step, find alternative paths
        for step in affected_steps:
            step_id = step["step_id"]
            
            # Find nodes reachable from this step
            try:
                # Look for FALLBACK edges or CONDITIONAL alternatives
                for successor in G.successors(step_id):
                    edge_data = G[step_id][successor]
                    if edge_data.get("type") in ["FALLBACK", "CONDITIONAL"]:
                        recovery_paths.append({
                            "from": step_id,
                            "to": successor,
                            "type": edge_data.get("type"),
                            "description": f"Alternative path via {successor}"
                        })
            except:
                pass
        
        return recovery_paths


# Usage
analyzer = CrossDiagramAnalyzer(graph_manager, vector_db)

impact = analyzer.find_component_impact_across_diagrams("Payment Gateway")

for diagram_id, details in impact.items():
    print(f"Diagram: {diagram_id}")
    print(f"  Affected Steps: {details['affected_steps']}")
    print(f"  Recovery Paths: {details['recovery_paths']}")
```

---

## 4.3 Constraint-Based Failure Analysis

### Problem
**Regulatory/compliance queries**: *"Which failure scenarios would violate our SLA of 99.9% uptime?"*

This requires:
1. Model SLAs as constraints
2. Analyze failure paths for constraint violations
3. Recommend mitigation strategies

### Solution: Constraint Solver Integration

```python
from dataclasses import dataclass
from typing import List, Callable

@dataclass
class Constraint:
    """Represents a system constraint (SLA, reliability, etc.)"""
    name: str
    expression: Callable[[Dict], bool]  # Returns True if constraint is satisfied
    description: str

class ConstraintAnalyzer:
    """
    Analyzes failure scenarios against system constraints.
    """
    
    def __init__(self):
        self.constraints: List[Constraint] = []
    
    def add_sla_constraint(self, uptime_percentage: float, component_name: str):
        """
        Add SLA constraint: component must be available X% of time.
        
        Args:
            uptime_percentage: e.g., 99.9
            component_name: Component this SLA applies to
        """
        def check_sla(failure_scenario: Dict) -> bool:
            # Calculate downtime impact
            downtime_minutes = failure_scenario.get("estimated_downtime_minutes", 0)
            max_allowed_downtime = (100 - uptime_percentage) / 100 * 60 * 24 * 30  # Monthly allowance
            return downtime_minutes <= max_allowed_downtime
        
        self.constraints.append(Constraint(
            name=f"SLA_{component_name}_{uptime_percentage}%",
            expression=check_sla,
            description=f"{component_name} must maintain {uptime_percentage}% uptime"
        ))
    
    def add_critical_path_constraint(self, critical_steps: List[str]):
        """
        Add constraint: certain steps must never fail.
        """
        def check_critical_path(failure_scenario: Dict) -> bool:
            blocked_steps = failure_scenario.get("blocked_steps", [])
            return not any(step in critical_steps for step in blocked_steps)
        
        self.constraints.append(Constraint(
            name="CRITICAL_PATH_CONSTRAINT",
            expression=check_critical_path,
            description=f"Critical steps {critical_steps} must not fail"
        ))
    
    def analyze_against_constraints(self, failure_scenario: Dict) -> Dict:
        """
        Check if failure scenario violates any constraints.
        """
        violations = []
        
        for constraint in self.constraints:
            if not constraint.expression(failure_scenario):
                violations.append({
                    "constraint": constraint.name,
                    "description": constraint.description,
                    "severity": "CRITICAL"
                })
        
        return {
            "scenario": failure_scenario.get("description"),
            "constraints_violated": len(violations),
            "violations": violations,
            "compliant": len(violations) == 0
        }
    
    def recommend_mitigation(self, failures: List[Dict]) -> str:
        """
        Recommend mitigation strategy based on constraint violations.
        """
        violations_summary = []
        for failure in failures:
            analysis = self.analyze_against_constraints(failure)
            if not analysis["compliant"]:
                violations_summary.append(analysis)
        
        if not violations_summary:
            return "All failure scenarios comply with constraints."
        
        # Use LLM to recommend mitigations
        mitigation_prompt = f"""
Analyze these constraint violations and recommend mitigation strategies:

{json.dumps(violations_summary, indent=2)}

For each violation, suggest:
1. Root cause
2. Mitigation strategy (redundancy, fallback, caching, etc.)
3. Implementation effort
4. Cost-benefit analysis
"""
        
        response = get_llm_client().client.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": mitigation_prompt}]
        )
        
        return response.content[0].text


# Usage
analyzer = ConstraintAnalyzer()

# Add SLA constraints
analyzer.add_sla_constraint(uptime_percentage=99.9, component_name="Payment_Gateway")
analyzer.add_sla_constraint(uptime_percentage=99.99, component_name="Banking_DB")

# Add critical path constraint
analyzer.add_critical_path_constraint(critical_steps=[
    "step_5_submit_payment",
    "step_6_card_network"
])

# Analyze known failure scenarios
for scenario in failure_scenarios:
    result = analyzer.analyze_against_constraints(scenario)
    if not result["compliant"]:
        print(f"⚠ {scenario['description']} violates constraints!")

# Get mitigation recommendations
recommendations = analyzer.recommend_mitigation(failure_scenarios)
print(recommendations)
```

---

## 4.4 Implementing Function Calling for Diagram Selection

### Full Integration Example

```python
def query_with_function_calling(self, question: str) -> QueryResult:
    """
    Advanced query method using Claude's function calling.
    """
    
    # Step 1: Claude decides what to do
    tools = [
        {
            "name": "select_diagram",
            "description": "Select a diagram to analyze",
            "input_schema": {
                "type": "object",
                "properties": {
                    "diagram_id": {
                        "type": "string",
                        "description": "The diagram to analyze"
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Why this diagram is relevant"
                    }
                },
                "required": ["diagram_id", "reasoning"]
            }
        },
        {
            "name": "analyze_cross_diagram",
            "description": "Analyze impact across multiple diagrams",
            "input_schema": {
                "type": "object",
                "properties": {
                    "diagrams": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Diagram IDs to analyze"
                    }
                },
                "required": ["diagrams"]
            }
        },
        {
            "name": "clarify_question",
            "description": "Ask user for clarification",
            "input_schema": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Clarifying question to ask user"
                    }
                },
                "required": ["question"]
            }
        }
    ]
    
    # Step 2: Call Claude with function calling
    response = self.llm_client.client.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        tools=tools,
        messages=[{
            "role": "user",
            "content": f"User query: {question}\n\nBased on available diagrams, what should we do?"
        }]
    )
    
    # Step 3: Handle tool use
    for block in response.content:
        if hasattr(block, 'type') and block.type == 'tool_use':
            tool_name = block.name
            tool_input = block.input
            
            if tool_name == "select_diagram":
                # Retrieve and analyze single diagram
                result = self._query_single_diagram(
                    question,
                    tool_input["diagram_id"]
                )
                return result
            
            elif tool_name == "analyze_cross_diagram":
                # Analyze across multiple diagrams
                result = self._query_multiple_diagrams(
                    question,
                    tool_input["diagrams"]
                )
                return result
            
            elif tool_name == "clarify_question":
                # In production, ask user for clarification
                print(f"Clarification needed: {tool_input['question']}")
                # user_response = input()
                # Re-query with clarification
```

---

## 4.5 Summary: Edge Cases Checklist

| Scenario | Handling Strategy | Implementation |
|----------|-------------------|-----------------|
| Ambiguous queries | Function calling for diagram selection | `DiagramSelectionAgent` |
| Multiple relevant diagrams | Synthesis across diagrams | `_synthesize_multi_diagram_reasoning()` |
| Cross-component failures | Graph-based impact analysis | `CrossDiagramAnalyzer` |
| SLA violations | Constraint-based reasoning | `ConstraintAnalyzer` |
| Fallback paths | FALLBACK edge type in graph | `_find_recovery_paths()` |
| Regulatory compliance | LLM-guided mitigation planning | `recommend_mitigation()` |

---

## 4.6 Recommended Implementation Order

1. **Phase 1** (Foundation): Basic vector + graph retrieval ✓
2. **Phase 2** (Intelligence): Add function calling for diagram selection
3. **Phase 3** (Scale): Implement cross-diagram synthesis
4. **Phase 4** (Robustness): Add constraint-based analysis
5. **Phase 5** (Production): Integrate with monitoring systems

---

**Next**: Implement Phase 2 function calling. See `rag_system.py` for integration points.
