"""
Vector Database initialization and management using ChromaDB.
Handles multimodal embeddings for sequence diagram images and metadata.
"""
import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Any
import hashlib

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    raise ImportError("chromadb not installed. Run: pip install chromadb")

from config import VECTOR_DB_PATH, EMBEDDING_DIMENSION, TOP_K_DIAGRAMS, SIMILARITY_THRESHOLD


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

        # Store in diagram collection (image embeddings)
        self.diagram_collection.add(
            ids=[diagram_id],
            embeddings=[image_embedding],
            documents=[diagram_name],
            metadatas=[{
                "image_path": image_path,
                "tags": json.dumps(tags),
                "num_steps": metadata.get("steps_count", 0),
                "actors_count": len(metadata.get("actors", [])),
            }]
        )

        # Create metadata document for text search (concatenate all metadata)
        metadata_text = self._prepare_metadata_text(diagram_name, metadata, tags)
        metadata_embedding = self._generate_text_embedding(metadata_text)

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
        query_embedding = self._generate_text_embedding(query_text)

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
        """Retrieve a specific diagram by ID."""
        results = self.diagram_collection.get(ids=[diagram_id], include=["embeddings", "metadatas", "documents"])
        
        if results and results["ids"]:
            return {
                "diagram_id": results["ids"][0],
                "name": results["documents"][0],
                "metadata": results["metadatas"][0],
            }
        return None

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
        
        if tags:
            parts.append(f"Tags: {', '.join(tags)}")
        
        return " ".join(parts)

    @staticmethod
    def _generate_text_embedding(text: str) -> List[float]:
        """
        Generate embedding for text using a lightweight model.
        For POC, we use a simple hash-based embedding. 
        In production, replace with SentenceTransformer or HuggingFace.
        
        TODO: Replace with actual embedding model:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embedding = model.encode(text).tolist()
        """
        # Simple mock: hash text and generate pseudo-embedding
        hash_obj = hashlib.sha256(text.encode())
        hash_bytes = hash_obj.digest()
        
        # Convert hash bytes to a 384-dimensional vector
        embedding = []
        for i in range(0, len(hash_bytes), 2):
            if i + 1 < len(hash_bytes):
                val = (hash_bytes[i] + hash_bytes[i + 1]) / 256.0
                embedding.append(val - 0.5)  # Normalize to [-0.5, 0.5]
        
        # Pad or truncate to EMBEDDING_DIMENSION
        if len(embedding) < EMBEDDING_DIMENSION:
            embedding.extend([0.0] * (EMBEDDING_DIMENSION - len(embedding)))
        else:
            embedding = embedding[:EMBEDDING_DIMENSION]
        
        return embedding


# Singleton instance
_vector_db_instance = None


def get_vector_db() -> VectorDatabaseManager:
    """Get or create the vector database singleton."""
    global _vector_db_instance
    if _vector_db_instance is None:
        _vector_db_instance = VectorDatabaseManager()
    return _vector_db_instance
