"""
Configuration and constants for Graphical RAG System
"""
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DIAGRAMS_DIR = DATA_DIR / "diagrams"
VECTOR_DB_PATH = DATA_DIR / "vector_db"
GRAPH_DB_PATH = DATA_DIR / "graph_db"

# Create directories if they don't exist
for directory in [DATA_DIR, DIAGRAMS_DIR, VECTOR_DB_PATH, GRAPH_DB_PATH]:
    directory.mkdir(parents=True, exist_ok=True)

# LLM Configuration
LLM_PROVIDER = "ollama"  # Options: "anthropic", "openai", "ollama"
LLM_MODEL = "llava"
OLLAMA_MODEL = "llava"  # For local Ollama

# Vector DB Configuration
VECTOR_DB_TYPE = "chroma"  # Options: "chroma", "lance"
VECTOR_DB_EMBED_MODEL = "nomic-embed-text"  # Small, fast embedding model
EMBEDDING_DIMENSION = 384

# Knowledge Graph Configuration
GRAPH_DB_PATH_SQLITE = DATA_DIR / "sequence_flows.db"

# Image Processing
MAX_IMAGE_SIZE = (2048, 2048)
SUPPORTED_IMAGE_FORMATS = {".png", ".jpg", ".jpeg"}

# Query Configuration
TOP_K_DIAGRAMS = 3  # Retrieve top 3 most relevant diagrams
SIMILARITY_THRESHOLD = 0.7  # For vector similarity search
