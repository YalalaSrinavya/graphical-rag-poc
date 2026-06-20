"""
Knowledge Graph for storing sequence diagram structure and dependencies.
Uses NetworkX for in-memory graph + SQLite for persistence.
"""
import json
import sqlite3
import uuid
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from enum import Enum

try:
    import networkx as nx
except ImportError:
    raise ImportError("networkx not installed. Run: pip install networkx")

from config import GRAPH_DB_PATH_SQLITE


class RelationshipType(str, Enum):
    """Types of relationships between sequence steps."""
    SEQUENCE = "SEQUENCE"          # Step A must complete before B
    PARALLEL = "PARALLEL"           # Steps can execute simultaneously
    CONDITIONAL = "CONDITIONAL"     # B only executes if A succeeds/certain condition
    FALLBACK = "FALLBACK"           # B is executed if A fails


class FailureImpact(str, Enum):
    """Impact classification of step failure."""
    BLOCKING = "BLOCKING"           # Entire workflow halts
    DEGRADED = "DEGRADED"           # Workflow continues with reduced capability
    NON_CRITICAL = "NON_CRITICAL"   # Step can be retried or skipped


@dataclass
class SequenceStep:
    """Represents a single step in a sequence diagram."""
    step_id: str
    diagram_id: str
    actor: str                      # Component/actor performing the action (e.g., "User", "Bank API")
    action: str                     # Description of the action
    sequence_number: int            # Order in the flow (1, 2, 3, ...)
    can_fail: bool = False
    failure_impact: FailureImpact = FailureImpact.NON_CRITICAL
    dependencies: List[str] = None  # IDs of steps that must complete first
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []


@dataclass
class Edge:
    """Represents a relationship between two steps."""
    from_step: str
    to_step: str
    relationship_type: RelationshipType = RelationshipType.SEQUENCE
    label: str = ""


class SequenceGraphManager:
    """
    Manages the knowledge graph for sequence diagrams.
    
    Structure:
      - Nodes: SequenceStep objects
      - Edges: Relationships with types (SEQUENCE, PARALLEL, CONDITIONAL, FALLBACK)
      - Metadata: Stored in SQLite for persistence
    """

    def __init__(self, db_path: str = str(GRAPH_DB_PATH_SQLITE)):
        """Initialize graph and SQLite backend."""
        self.db_path = db_path
        self.graph = nx.DiGraph()  # Directed graph for sequence flows
        self._init_database()
        self._load_graph_from_db()

    def _load_graph_from_db(self):
        """Rehydrate the in-memory NetworkX graph from persisted SQLite data.

        Without this, graph analysis (failure impact, dependents) only works in
        the same process that uploaded a diagram and breaks after any restart.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT step_id, actor, action, sequence_number, can_fail, "
            "failure_impact, dependencies FROM sequence_steps"
        )
        for step_id, actor, action, seq_num, can_fail, failure_impact, deps in cursor.fetchall():
            self.graph.add_node(
                step_id,
                actor=actor,
                action=action,
                sequence_number=seq_num,
                can_fail=bool(can_fail),
                failure_impact=failure_impact,
                dependencies=json.loads(deps) if deps else [],
            )

        cursor.execute("SELECT from_step, to_step, relationship_type, label FROM edges")
        for from_step, to_step, rel_type, label in cursor.fetchall():
            self.graph.add_edge(from_step, to_step, type=rel_type, label=label)

        conn.close()

    def _init_database(self):
        """Initialize SQLite schema for persistence."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Table: Diagrams
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS diagrams (
                diagram_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Table: Sequence Steps
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sequence_steps (
                step_id TEXT PRIMARY KEY,
                diagram_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                sequence_number INTEGER NOT NULL,
                can_fail BOOLEAN DEFAULT 0,
                failure_impact TEXT DEFAULT 'NON_CRITICAL',
                dependencies TEXT,
                FOREIGN KEY (diagram_id) REFERENCES diagrams(diagram_id)
            )
        """)

        # Table: Edges
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS edges (
                edge_id TEXT PRIMARY KEY,
                from_step TEXT NOT NULL,
                to_step TEXT NOT NULL,
                relationship_type TEXT DEFAULT 'SEQUENCE',
                label TEXT,
                FOREIGN KEY (from_step) REFERENCES sequence_steps(step_id),
                FOREIGN KEY (to_step) REFERENCES sequence_steps(step_id)
            )
        """)

        # Table: Failure Scenarios
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS failure_scenarios (
                scenario_id TEXT PRIMARY KEY,
                diagram_id TEXT NOT NULL,
                affected_step TEXT NOT NULL,
                failure_type TEXT,
                impacted_steps TEXT,
                recovery_path TEXT,
                severity TEXT,
                FOREIGN KEY (diagram_id) REFERENCES diagrams(diagram_id),
                FOREIGN KEY (affected_step) REFERENCES sequence_steps(step_id)
            )
        """)

        conn.commit()
        conn.close()

    def add_diagram(self, diagram_id: str, name: str, description: str = ""):
        """Register a diagram in the system."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO diagrams (diagram_id, name, description) VALUES (?, ?, ?)",
            (diagram_id, name, description)
        )
        conn.commit()
        conn.close()

    def add_step(self, step: SequenceStep) -> str:
        """Add a sequence step to the graph."""
        step_data = {
            "actor": step.actor,
            "action": step.action,
            "sequence_number": step.sequence_number,
            "can_fail": step.can_fail,
            "failure_impact": step.failure_impact.value,
            "dependencies": step.dependencies,
        }

        # Add to NetworkX graph
        self.graph.add_node(step.step_id, **step_data)

        # Persist to SQLite
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO sequence_steps
            (step_id, diagram_id, actor, action, sequence_number, can_fail, failure_impact, dependencies)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                step.step_id,
                step.diagram_id,
                step.actor,
                step.action,
                step.sequence_number,
                int(step.can_fail),
                step.failure_impact.value,
                json.dumps(step.dependencies),
            ),
        )
        conn.commit()
        conn.close()

        return step.step_id

    def add_edge(self, from_step: str, to_step: str, edge_type: RelationshipType = RelationshipType.SEQUENCE, label: str = ""):
        """Add a relationship between two steps."""
        edge_id = str(uuid.uuid4())

        # Add to NetworkX
        self.graph.add_edge(from_step, to_step, type=edge_type.value, label=label)

        # Persist to SQLite
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO edges (edge_id, from_step, to_step, relationship_type, label) VALUES (?, ?, ?, ?, ?)",
            (edge_id, from_step, to_step, edge_type.value, label),
        )
        conn.commit()
        conn.close()

        return edge_id

    def get_sequence_path(self, diagram_id: str) -> List[Dict]:
        """
        Get the linear sequence of steps for a diagram.
        Returns steps ordered by sequence_number.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT * FROM sequence_steps WHERE diagram_id = ? ORDER BY sequence_number",
            (diagram_id,)
        )
        
        columns = [description[0] for description in cursor.description]
        steps = []
        for row in cursor.fetchall():
            step_dict = dict(zip(columns, row))
            step_dict["dependencies"] = json.loads(step_dict["dependencies"])
            steps.append(step_dict)
        
        conn.close()
        return steps

    def get_dependent_steps(self, step_id: str) -> List[str]:
        """Get all steps that depend on the given step."""
        return list(self.graph.successors(step_id))

    def get_upstream_steps(self, step_id: str) -> List[str]:
        """Get all steps that the given step depends on."""
        return list(self.graph.predecessors(step_id))

    def analyze_failure_impact(self, diagram_id: str, failed_step_id: str) -> Dict:
        """
        Analyze the impact of a step failure on the entire workflow.
        
        Returns:
            {
                "failed_step": {...},
                "directly_blocked_steps": [...],
                "blocked_critical_path": bool,
                "recovery_options": [...]
            }
        """
        # Find all steps that depend (directly or transitively) on failed step
        blocked_steps = nx.descendants(self.graph, failed_step_id)
        
        # Get step details
        failed_step_node = self.graph.nodes[failed_step_id]
        
        # Check if any blocked steps are critical
        blocked_critical = any(
            self.graph.nodes[s].get("failure_impact") == FailureImpact.BLOCKING.value
            for s in blocked_steps
        )

        return {
            "failed_step_id": failed_step_id,
            "failed_step_actor": failed_step_node.get("actor"),
            "failed_step_action": failed_step_node.get("action"),
            "directly_blocked_steps": list(self.graph.successors(failed_step_id)),
            "transitively_blocked_steps": list(blocked_steps),
            "blocks_critical_path": blocked_critical,
            "total_impact_count": len(blocked_steps),
        }

    def register_failure_scenario(
        self,
        diagram_id: str,
        affected_step: str,
        failure_type: str,
        severity: str = "MEDIUM",
        recovery_path: Optional[str] = None,
    ) -> str:
        """Register and analyze a potential failure scenario."""
        # Analyze impact
        impact = self.analyze_failure_impact(diagram_id, affected_step)
        impacted_steps = list(impact["transitively_blocked_steps"])

        scenario_id = str(uuid.uuid4())

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO failure_scenarios
            (scenario_id, diagram_id, affected_step, failure_type, impacted_steps, recovery_path, severity)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scenario_id,
                diagram_id,
                affected_step,
                failure_type,
                json.dumps(impacted_steps),
                recovery_path or "",
                severity,
            ),
        )
        conn.commit()
        conn.close()

        return scenario_id

    def get_failure_scenarios(self, diagram_id: str) -> List[Dict]:
        """Retrieve all failure scenarios for a diagram."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT * FROM failure_scenarios WHERE diagram_id = ?",
            (diagram_id,)
        )
        
        columns = [description[0] for description in cursor.description]
        scenarios = []
        for row in cursor.fetchall():
            scenario_dict = dict(zip(columns, row))
            scenario_dict["impacted_steps"] = json.loads(scenario_dict["impacted_steps"])
            scenarios.append(scenario_dict)
        
        conn.close()
        return scenarios


# Singleton instance
_graph_manager_instance = None


def get_graph_manager() -> SequenceGraphManager:
    """Get or create the graph manager singleton."""
    global _graph_manager_instance
    if _graph_manager_instance is None:
        _graph_manager_instance = SequenceGraphManager()
    return _graph_manager_instance
