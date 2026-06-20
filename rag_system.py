"""
Main RAG Orchestrator: Coordinates diagram retrieval, reasoning, and response generation.
"""
import uuid
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from vector_db import get_vector_db
from knowledge_graph import get_graph_manager, SequenceStep, RelationshipType, FailureImpact
from diagram_processor import get_diagram_processor
from llm_client import get_llm_client


@dataclass
class QueryResult:
    """Structure for query results."""
    question: str
    retrieved_diagrams: List[Dict]
    reasoning: str
    failure_analysis: Optional[Dict] = None
    grounding_evidence: List[str] = None


class GraphicalRAGSystem:
    """
    Main system for Graphical RAG over sequence diagrams.
    
    Workflow:
    1. User submits query
    2. Query router retrieves relevant diagrams (by image or text similarity)
    3. Retrieved diagram is loaded with metadata and failure scenarios
    4. LLM reasons over the diagram with the question
    5. Response is grounded in the diagram structure
    """

    def __init__(self):
        """Initialize all components."""
        self.vector_db = get_vector_db()
        self.graph_manager = get_graph_manager()
        self.diagram_processor = get_diagram_processor()
        self.llm_client = get_llm_client()

    def upload_diagram(
        self,
        diagram_name: str,
        image_path: str,
        description: str = "",
        tags: List[str] = None,
    ) -> str:
        """
        Upload and index a new sequence diagram.
        
        Args:
            diagram_name: Human-readable name
            image_path: Path to diagram image (PNG/JPG)
            description: Optional description
            tags: Semantic tags for filtering
        
        Returns:
            diagram_id: The registered ID
        """
        if tags is None:
            tags = []

        diagram_id = str(uuid.uuid4())

        # 1. Validate image
        valid, msg = self.diagram_processor.validate_image(image_path)
        if not valid:
            raise ValueError(f"Invalid image: {msg}")

        # 2. Extract metadata and embeddings
        print(f"Processing diagram: {diagram_name}...")
        metadata = self.diagram_processor.extract_metadata(image_path)
        image_embedding = self.diagram_processor.generate_image_embedding(image_path)

        # 3. Store in Vector DB
        print(f"Indexing in vector database...")
        self.vector_db.add_diagram(
            diagram_id=diagram_id,
            diagram_name=diagram_name,
            image_path=image_path,
            image_embedding=image_embedding,
            metadata=metadata,
            tags=tags + metadata.get("critical_components", []),
        )

        # 4. Build Knowledge Graph
        print(f"Building sequence graph...")
        self.graph_manager.add_diagram(
            diagram_id=diagram_id,
            name=diagram_name,
            description=description,
        )

        # Add sequence steps
        for step_data in metadata.get("sequence_steps", []):
            step = SequenceStep(
                step_id=f"{diagram_id}_step_{step_data.get('num', 0)}",
                diagram_id=diagram_id,
                actor=step_data.get("from", "Unknown"),
                action=step_data.get("action", ""),
                sequence_number=step_data.get("num", 0),
                can_fail=step_data.get("failure_critical", False),
                failure_impact=FailureImpact.BLOCKING if step_data.get("failure_critical", False) else FailureImpact.NON_CRITICAL,
            )
            self.graph_manager.add_step(step)

        # Add edges between consecutive steps
        steps = metadata.get("sequence_steps", [])
        for i in range(len(steps) - 1):
            from_step_id = f"{diagram_id}_step_{steps[i].get('num', 0)}"
            to_step_id = f"{diagram_id}_step_{steps[i+1].get('num', 0)}"
            self.graph_manager.add_edge(
                from_step_id,
                to_step_id,
                RelationshipType.SEQUENCE,
                f"Step {steps[i].get('num', 0)} to {steps[i+1].get('num', 0)}"
            )

        # 5. Pre-analyze failure scenarios
        print(f"Analyzing failure scenarios...")
        for component in metadata.get("critical_components", []):
            for step_data in steps:
                if component in step_data.get("to", ""):
                    step_id = f"{diagram_id}_step_{step_data.get('num', 0)}"
                    self.graph_manager.register_failure_scenario(
                        diagram_id=diagram_id,
                        affected_step=step_id,
                        failure_type=f"{component}_unavailable",
                        severity="CRITICAL",
                    )

        print(f"✓ Diagram indexed: {diagram_id}")
        return diagram_id

    def list_diagrams(self) -> List[Dict]:
        """List all indexed diagrams."""
        return self.vector_db.list_diagrams()

    def resolve_diagram_id(self, identifier: str) -> Optional[str]:
        """Resolve a diagram by id or (case-insensitive) name."""
        diagrams = self.vector_db.list_diagrams()
        for diagram in diagrams:
            if diagram["diagram_id"] == identifier:
                return identifier
        for diagram in diagrams:
            if diagram["name"].lower() == identifier.lower():
                return diagram["diagram_id"]
        for diagram in diagrams:
            if identifier.lower() in diagram["name"].lower():
                return diagram["diagram_id"]
        return None

    def query(
        self,
        question: str,
        query_type: str = "text",  # "text" or "image"
        query_data: Optional[str] = None,
    ) -> QueryResult:
        """
        Submit a query to retrieve and reason over diagrams.
        
        Args:
            question: Natural language question about the system
            query_type: "text" for semantic search or "image" for image similarity
            query_data: For image queries, the image file path
        
        Returns:
            QueryResult with reasoning and evidence
        """
        print(f"\n{'='*60}")
        print(f"Query: {question}")
        print(f"{'='*60}\n")

        # Step 1: Retrieve relevant diagrams
        print("Step 1: Retrieving relevant diagrams...")
        if query_type == "text":
            retrieved = self.vector_db.query_diagrams_by_text(
                question,
                top_k=3,
                threshold=0.5,
            )
        elif query_type == "image":
            if not query_data:
                raise ValueError("query_data required for image queries")
            query_embedding = self.diagram_processor.generate_image_embedding(query_data)
            retrieved = self.vector_db.query_diagrams_by_image(
                query_embedding,
                top_k=3,
                threshold=0.5,
            )
        else:
            raise ValueError(f"Unknown query_type: {query_type}")

        if not retrieved:
            return QueryResult(
                question=question,
                retrieved_diagrams=[],
                reasoning="No relevant diagrams found in database.",
            )

        print(f"Found {len(retrieved)} relevant diagrams:")
        for diag in retrieved:
            print(f"  - {diag['name']} (similarity: {diag.get('similarity', 'N/A'):.2f})")

        # Step 2: Get best diagram and its metadata
        best_diagram_id = retrieved[0]["diagram_id"]
        best_diagram_info = self.vector_db.get_diagram_by_id(best_diagram_id)
        diagram_metadata = best_diagram_info["metadata"] if best_diagram_info else {}

        # Step 3: Load sequence graph and failure scenarios
        print("\nStep 2: Loading sequence graph and failure analysis...")
        sequence_steps = self.graph_manager.get_sequence_path(best_diagram_id)
        failure_scenarios = self.graph_manager.get_failure_scenarios(best_diagram_id)

        print(f"  - Sequence steps: {len(sequence_steps)}")
        print(f"  - Failure scenarios: {len(failure_scenarios)}")

        # Step 4: Get image for multimodal reasoning
        print("\nStep 3: Preparing multimodal input for LLM...")
        image_path = diagram_metadata.get("image_path", "")
        if image_path:
            try:
                image_base64 = self.diagram_processor.image_to_base64(image_path)
            except Exception as e:
                print(f"Warning: Could not read image: {e}")
                image_base64 = ""
        else:
            image_base64 = ""

        # Step 5: LLM reasoning
        print("\nStep 4: LLM reasoning over diagram...")
        reasoning = self.llm_client.reason_over_diagram(
            question=question,
            diagram_image_base64=image_base64,
            diagram_metadata=diagram_metadata,
            failure_scenarios=failure_scenarios,
        )

        # Step 6: Compile evidence
        grounding_evidence = [
            f"Diagram: {best_diagram_info['name']}",
            f"Actors involved: {', '.join(diagram_metadata.get('actors', []))}",
            f"Sequence steps analyzed: {len(sequence_steps)}",
            f"Failure scenarios considered: {len(failure_scenarios)}",
        ]

        print("\nStep 5: Generating grounded response...")
        print(f"\nReasoning:\n{reasoning}")

        return QueryResult(
            question=question,
            retrieved_diagrams=retrieved,
            reasoning=reasoning,
            grounding_evidence=grounding_evidence,
        )

    def analyze_failure_scenario(
        self,
        diagram_id: str,
        failed_component: str,
    ) -> Dict:
        """
        Analyze the impact of a specific component failure.
        
        Args:
            diagram_id: The diagram to analyze
            failed_component: Name of the component to fail
        
        Returns:
            Structured failure impact analysis
        """
        print(f"\nAnalyzing failure: {failed_component} in diagram {diagram_id}\n")

        # Get diagram metadata
        diagram_info = self.vector_db.get_diagram_by_id(diagram_id)
        if not diagram_info:
            return {"error": f"Diagram {diagram_id} not found"}

        diagram_metadata = diagram_info["metadata"]
        steps = diagram_metadata.get("sequence_steps", [])

        # 1. Deterministic, grounded impact from the knowledge graph.
        component_lower = failed_component.lower()
        matched_nums = [
            step.get("num")
            for step in steps
            if component_lower in str(step.get("from", "")).lower()
            or component_lower in str(step.get("to", "")).lower()
        ]

        graph_impact = {
            "matched_steps": matched_nums,
            "affected_steps": [],
            "blocks_critical_path": False,
            "total_impact_count": 0,
        }
        for num in matched_nums:
            step_id = f"{diagram_id}_step_{num}"
            if step_id not in self.graph_manager.graph:
                continue
            impact = self.graph_manager.analyze_failure_impact(diagram_id, step_id)
            blocked_ids = impact["transitively_blocked_steps"]
            blocked_nums = [
                int(sid.split("_step_")[-1])
                for sid in blocked_ids
                if "_step_" in sid
            ]
            graph_impact["affected_steps"] = sorted(
                set(graph_impact["affected_steps"]) | set(blocked_nums)
            )
            graph_impact["blocks_critical_path"] = (
                graph_impact["blocks_critical_path"] or impact["blocks_critical_path"]
            )
        graph_impact["total_impact_count"] = len(graph_impact["affected_steps"])

        if not matched_nums:
            graph_impact["note"] = (
                f"'{failed_component}' was not found among the diagram's actors/steps."
            )

        # 2. LLM narration (business impact + recovery) grounded on the above.
        failure_scenarios = self.graph_manager.get_failure_scenarios(diagram_id)
        narrative = self.llm_client.analyze_failure_impact(
            diagram_metadata=diagram_metadata,
            failure_component=failed_component,
            failure_scenarios=failure_scenarios,
        )

        severity = "CRITICAL" if graph_impact["blocks_critical_path"] else (
            "HIGH" if graph_impact["total_impact_count"] else "LOW"
        )

        return {
            "component": failed_component,
            "affected_steps": graph_impact["affected_steps"],
            "blocks_critical_path": graph_impact["blocks_critical_path"],
            "total_impact_count": graph_impact["total_impact_count"],
            "severity": narrative.get("severity", severity) if isinstance(narrative, dict) else severity,
            "business_impact": narrative.get("business_impact", "") if isinstance(narrative, dict) else "",
            "recovery_strategy": narrative.get("recovery_strategy", "") if isinstance(narrative, dict) else "",
            "graph_analysis": graph_impact,
        }


# Singleton
_rag_system = None


def get_rag_system() -> GraphicalRAGSystem:
    """Get or create RAG system singleton."""
    global _rag_system
    if _rag_system is None:
        _rag_system = GraphicalRAGSystem()
    return _rag_system
