"""
Configuration and constants for Graphical RAG System.

This project is designed to run **100% locally and for free** using Ollama.
Every model below is served by a local Ollama instance (no paid APIs required).

You can override any value with an environment variable (or a .env file).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a local .env file if present (never committed).
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DIAGRAMS_DIR = DATA_DIR / "diagrams"
VECTOR_DB_PATH = DATA_DIR / "vector_db"
GRAPH_DB_PATH = DATA_DIR / "graph_db"

# Create directories if they don't exist
for directory in [DATA_DIR, DIAGRAMS_DIR, VECTOR_DB_PATH, GRAPH_DB_PATH]:
    directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM Configuration (local Ollama)
# ---------------------------------------------------------------------------
# Provider: "ollama" (local, free) or "anthropic" (paid, optional).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

# Ollama server URL.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Two specialised local models:
#   - VISION model  : looks at the diagram image (e.g. llava).
#   - TEXT model    : pure-text reasoning + structured JSON (e.g. qwen2.5).
VISION_MODEL = os.getenv("VISION_MODEL", "llava")
TEXT_MODEL = os.getenv("TEXT_MODEL", "qwen2.5")

# Backwards-compatible alias used by the Anthropic client.
LLM_MODEL = os.getenv("LLM_MODEL", "claude-3-5-sonnet-20241022")

# ---------------------------------------------------------------------------
# Embeddings (local Ollama)
# ---------------------------------------------------------------------------
# Local embedding model used for semantic retrieval.
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Output dimension of EMBED_MODEL. nomic-embed-text -> 768.
# Only used for the deterministic offline fallback; real embeddings define
# the collection dimension on first insert.
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))

# Vector DB Configuration
VECTOR_DB_TYPE = "chroma"

# Knowledge Graph Configuration
GRAPH_DB_PATH_SQLITE = DATA_DIR / "sequence_flows.db"

# Image Processing
MAX_IMAGE_SIZE = (2048, 2048)
SUPPORTED_IMAGE_FORMATS = {".png", ".jpg", ".jpeg"}

# Query Configuration
TOP_K_DIAGRAMS = int(os.getenv("TOP_K_DIAGRAMS", "3"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))

# Use the vision model to parse diagrams into structured metadata.
# If False (or if vision parsing fails), falls back to OCR + heuristics.
USE_VISION_METADATA = os.getenv("USE_VISION_METADATA", "true").lower() == "true"
