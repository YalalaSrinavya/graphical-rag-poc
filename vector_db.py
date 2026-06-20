"""
Vector Database initialization and management using ChromaDB.
Handles multimodal embeddings for sequence diagram images and metadata.
"""
import json
from typing import Dict, List, Optional, Any

try:
    import chromadb
except ImportError:
    raise ImportError("chromadb not installed. Run: pip install chromadb")

from config import VECTOR_DB_PATH, TOP_K_DIAGRAMS, SIMILARITY_THRESHOLD
from embeddings import embed_text


class VectorDatabaseManager:
    """
    Manages ChromaDB for storing and retrieving sequence diagram embeddings.
    Each diagram is stored with:
      - Image embedding (from multimodal model)
      - Metadata embeddings (actors, steps, etc.)
      - Original image path and metadata
    """

    def __init__(self, persist_directory: str = str(VECTOR_DB_PATH)):
        """Initialize ChromaDB client with persistence."""
        self.persist_directory = persist_directory
        
        # Initialize Chroma client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Create or get collection for diagrams
        self.diagram_collection = self.client.get_or_create_collection(
            name="sequence_diagrams",
            metadata={"hnsw:space": "cosine"}  # Cosine similarity for embeddings
        )
        
        # Create metadata collection for full-text search
        self.metadata_collection = self.client.get_or_create_collection(
            name="diagram_metadata",
            metadata={"hnsw:space": "cosine"}
        )

    def add_diagram(
        self,
        diagram_id: str,
        diagram_name: str,
        image_path: str,
        image_embedding: List[float],
        metadata: Dict[str, Any],
        tags: List[str] = None,
    ) -> str:
        """
        Add a sequence diagram to the vector database.

        Args:
            diagram_id: Unique identifier for the diagram
            diagram_name: Human-readable name
            image_path: Path to the diagram image file
            image_embedding: Vector embedding of the image (list of floats)
            metadata: Structured metadata (actors, steps, etc.)
            tags: List of semantic tags for filtering

        Returns:
            diagram_id: The stored diagram ID
        """
        if not tags:
            tags = []

        # Ensure image_embedding is a list of floats
        image_embedding = [float(x) for x in image_embedding]

        # Store in diagram collection (image embeddings).
        # The FULL structured metadata is persisted as a JSON string so it can
        # be reconstructed at query time (Chroma metadata values must be
        # scalars, hence the json.dumps).
        self.diagram_collection.add(
            ids=[diagram_id],
            embeddings=[image_embedding],
            documents=[diagram_name],
            metadatas=[{
                "image_path": image_path,
                "tags": json.dumps(tags),
                "num_steps": len(metadata.get("sequence_steps", [])),
                "actors_count": len(metadata.get("actors", [])),
                "full_metadata": json.dumps(metadata),
            }]
        )

        # Create metadata document for text search (concatenate all metadata)
        metadata_text = self._prepare_metadata_text(diagram_name, metadata, tags)
        metadata_embedding = embed_text(metadata_text)

        self.metadata_collection.add(
            ids=[f"{diagram_id}_metadata"],
            embeddings=[metadata_embedding],
            documents=[metadata_text],
            metadatas=[{"diagram_id": diagram_id, "diagram_name": diagram_name}]
        )

        return diagram_id

    def query_diagrams_by_image(
        self,
        query_embedding: List[float],
        top_k: int = TOP_K_DIAGRAMS,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """
        Query diagrams by image similarity.

        Args:
            query_embedding: Embedding vector of query image
            top_k: Number of results to return
            threshold: Minimum similarity score

        Returns:
            List of matching diagrams with scores
        """
        results = self.diagram_collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        diagrams = []
        if results and results["ids"] and len(results["ids"]) > 0:
            for idx, (doc_id, distance) in enumerate(
                zip(results["ids"][0], results["distances"][0])
            ):
                # ChromaDB returns distance; convert to similarity
                similarity = 1 - distance
                if similarity >= threshold:
                    diagrams.append({
                        "diagram_id": doc_id,
                        "name": results["documents"][0][idx],
                        "similarity": similarity,
                        "metadata": results["metadatas"][0][idx],
                    })

        return diagrams

    def query_diagrams_by_text(
        self,
        query_text: str,
        top_k: int = TOP_K_DIAGRAMS,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        """
        Query diagrams by semantic text similarity (actors, actions, tags).

        Args:
            query_text: Natural language query (e.g., "banking database failure impact")
            top_k: Number of results to return
            threshold: Minimum similarity score

        Returns:
            List of matching diagrams with scores
        """
        query_embedding = embed_text(query_text)

        results = self.metadata_collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        diagrams = []
        if results and results["ids"] and len(results["ids"]) > 0:
            for idx, (doc_id, distance) in enumerate(
                zip(results["ids"][0], results["distances"][0])
            ):
                similarity = 1 - distance
                if similarity >= threshold:
                    metadata = results["metadatas"][0][idx]
                    diagrams.append({
                        "diagram_id": metadata["diagram_id"],
                        "name": metadata["diagram_name"],
                        "similarity": similarity,
                        "text_snippet": results["documents"][0][idx][:200],  # First 200 chars
                    })

        return diagrams

    def get_diagram_by_id(self, diagram_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific diagram by ID, with full metadata reconstructed."""
        results = self.diagram_collection.get(ids=[diagram_id], include=["metadatas", "documents"])

        if results and results["ids"]:
            stored = results["metadatas"][0] or {}
            metadata: Dict[str, Any] = {}
            if stored.get("full_metadata"):
                try:
                    metadata = json.loads(stored["full_metadata"])
                except json.JSONDecodeError:
                    metadata = {}
            # Always expose the image path for multimodal reasoning.
            metadata["image_path"] = stored.get("image_path", metadata.get("image_path", ""))
            return {
                "diagram_id": results["ids"][0],
                "name": results["documents"][0],
                "metadata": metadata,
            }
        return None

    def list_diagrams(self) -> List[Dict[str, Any]]:
        """List all indexed diagrams (id, name, image_path)."""
        results = self.diagram_collection.get(include=["metadatas", "documents"])
        diagrams = []
        for idx, diagram_id in enumerate(results.get("ids", [])):
            meta = results["metadatas"][idx] or {}
            diagrams.append({
                "diagram_id": diagram_id,
                "name": results["documents"][idx],
                "image_path": meta.get("image_path", ""),
                "num_steps": meta.get("num_steps", 0),
            })
        return diagrams

    def delete_diagram(self, diagram_id: str) -> bool:
        """Delete a diagram and its metadata."""
        try:
            self.diagram_collection.delete(ids=[diagram_id])
            self.metadata_collection.delete(ids=[f"{diagram_id}_metadata"])
            return True
        except Exception as e:
            print(f"Error deleting diagram {diagram_id}: {e}")
            return False

    @staticmethod
    def _prepare_metadata_text(name: str, metadata: Dict, tags: List[str]) -> str:
        """Convert structured metadata to a searchable text document."""
        parts = [name]
        
        if "description" in metadata:
            parts.append(metadata["description"])
        
        if "actors" in metadata:
            parts.append(f"Actors: {', '.join(metadata['actors'])}")
        
        if "steps_count" in metadata:
            parts.append(f"Steps: {metadata['steps_count']}")
        
        if "critical_components" in metadata:
            parts.append(f"Critical Components: {', '.join(metadata['critical_components'])}")

        for step in metadata.get("sequence_steps", []):
            parts.append(
                f"{step.get('from', '')} {step.get('to', '')} {step.get('action', '')}"
            )

        if tags:
            parts.append(f"Tags: {', '.join(tags)}")
        
        return " ".join(parts)



# Singleton instance
_vector_db_instance = None


def get_vector_db() -> VectorDatabaseManager:
    """Get or create the vector database singleton."""
    global _vector_db_instance
    if _vector_db_instance is None:
        _vector_db_instance = VectorDatabaseManager()
    return _vector_db_instance
