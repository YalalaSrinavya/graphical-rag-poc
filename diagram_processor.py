"""
Image embedding and multimodal reasoning utilities.
Generates embeddings for sequence diagrams and coordinates with LLM.
"""
import base64
import json
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import requests

try:
    from PIL import Image
    import pytesseract
except ImportError:  # pragma: no cover
    Image = None
    pytesseract = None
    print("Warning: PIL and pytesseract not installed. OCR will be skipped.")

from config import (
    MAX_IMAGE_SIZE,
    SUPPORTED_IMAGE_FORMATS,
    OLLAMA_BASE_URL,
    VISION_MODEL,
    USE_VISION_METADATA,
)
from embeddings import embed_text


class DiagramProcessor:
    """
    Processes sequence diagram images to extract metadata and generate embeddings.
    
    In a production system, replace mock embeddings with:
      - CLIP (OpenAI)
      - Llama-Vision (local via Ollama)
      - LLaVA (HuggingFace)
    """

    def __init__(self):
        self.supported_formats = SUPPORTED_IMAGE_FORMATS

    def validate_image(self, image_path: str) -> Tuple[bool, str]:
        """Validate that the image exists and is in a supported format."""
        path = Path(image_path)
        
        if not path.exists():
            return False, f"Image file not found: {image_path}"
        
        if path.suffix.lower() not in self.supported_formats:
            return False, f"Unsupported format: {path.suffix}. Supported: {self.supported_formats}"
        
        return True, "Valid"

    def extract_text_from_image(self, image_path: str) -> str:
        """Extract text from a diagram using OCR (pytesseract), if available."""
        if Image is None or pytesseract is None:
            return ""
        try:
            img = Image.open(image_path)
            img.thumbnail(MAX_IMAGE_SIZE)
            return pytesseract.image_to_string(img).strip()
        except Exception as e:
            print(f"Warning: OCR unavailable for {image_path}: {e}")
            return ""

    def generate_image_embedding(self, image_path: str) -> List[float]:
        """
        Generate a semantic embedding to index the diagram for retrieval.

        We embed the textual content of the diagram (OCR text, falling back to
        the file name) using the local Ollama embedding model. This keeps the
        image and metadata collections in the same vector space and makes
        similarity meaningful (unlike the previous hash-based placeholder).
        """
        text = self.extract_text_from_image(image_path)
        if not text:
            text = Path(image_path).stem.replace("_", " ")
        return embed_text(text)

    def extract_metadata(self, image_path: str) -> Dict:
        """
        Extract structured metadata from a sequence diagram.

        Strategy:
          1. If USE_VISION_METADATA, ask the local vision model (LLaVA) to read
             the diagram and emit structured JSON.
          2. Fall back to OCR/heuristics, then to a generic skeleton.
        """
        if USE_VISION_METADATA:
            vision_metadata = self._extract_metadata_with_vision(image_path)
            if vision_metadata:
                return vision_metadata

        extracted_text = self.extract_text_from_image(image_path)
        if "PhonePe" in extracted_text or "phonpe" in image_path.lower():
            return self._mock_phonpe_metadata()
        elif "HDFC" in extracted_text or "hdfc" in image_path.lower():
            return self._mock_hdfc_metadata()
        return self._mock_generic_metadata(extracted_text)

    def _extract_metadata_with_vision(self, image_path: str) -> Optional[Dict]:
        """Use the local LLaVA vision model to parse a diagram into JSON."""
        try:
            image_b64 = self.image_to_base64(image_path)
        except Exception as e:
            print(f"Warning: could not read image for vision parsing: {e}")
            return None

        prompt = (
            "You are reading a software sequence diagram. Extract its structure "
            "and respond with ONLY valid JSON (no prose) using exactly this schema:\n"
            "{\n"
            '  "title": "...",\n'
            '  "description": "...",\n'
            '  "actors": ["..."],\n'
            '  "critical_components": ["..."],\n'
            '  "sequence_steps": [\n'
            '    {"num": 1, "from": "...", "to": "...", "action": "...", "failure_critical": true}\n'
            "  ]\n"
            "}\n"
            "List every actor and every message/step you can see, in order."
        )

        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": VISION_MODEL,
                    "prompt": prompt,
                    "images": [image_b64],
                    "stream": False,
                    "format": "json",
                },
                timeout=300,
            )
            response.raise_for_status()
            raw = response.json().get("response", "")
        except Exception as e:
            print(f"Warning: vision metadata extraction failed ({e}). Falling back.")
            return None

        metadata = self._parse_metadata_json(raw)
        if metadata and metadata.get("sequence_steps"):
            return metadata
        return None

    @staticmethod
    def _parse_metadata_json(raw: str) -> Optional[Dict]:
        """Parse and normalise the JSON returned by the vision model."""
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return None

        steps = []
        for i, step in enumerate(data.get("sequence_steps", []), start=1):
            if not isinstance(step, dict):
                continue
            steps.append({
                "num": step.get("num", i),
                "from": step.get("from", "Unknown"),
                "to": step.get("to", "Unknown"),
                "action": step.get("action", ""),
                "failure_critical": bool(step.get("failure_critical", False)),
            })

        return {
            "title": data.get("title", "Sequence Diagram"),
            "description": data.get("description", ""),
            "actors": data.get("actors", []),
            "steps_count": len(steps),
            "critical_components": data.get("critical_components", []),
            "sequence_steps": steps,
        }

    @staticmethod
    def _mock_phonpe_metadata() -> Dict:
        """Mock metadata for PhonePe checkout flow."""
        return {
            "title": "PhonePe Checkout Flow",
            "description": "End-to-end payment checkout from app open to success",
            "actors": ["User", "PhonePe App", "Bank API", "Payment Gateway", "Card Network"],
            "steps_count": 8,
            "critical_components": ["Bank API", "Payment Gateway", "Card Network"],
            "sequence_steps": [
                {"num": 1, "from": "User", "to": "PhonePe App", "action": "Open PhonePe app", "failure_critical": False},
                {"num": 2, "from": "User", "to": "PhonePe App", "action": "Select contact and payment method", "failure_critical": False},
                {"num": 3, "from": "PhonePe App", "to": "Bank API", "action": "Request banking details", "failure_critical": True},
                {"num": 4, "from": "Bank API", "to": "PhonePe App", "action": "Return account info", "failure_critical": True},
                {"num": 5, "from": "PhonePe App", "to": "Payment Gateway", "action": "Submit payment transaction", "failure_critical": True},
                {"num": 6, "from": "Payment Gateway", "to": "Card Network", "action": "Route card transaction", "failure_critical": True},
                {"num": 7, "from": "Card Network", "to": "PhonePe App", "action": "Return transaction status", "failure_critical": True},
                {"num": 8, "from": "PhonePe App", "to": "User", "action": "Display success/failure confirmation", "failure_critical": False},
            ]
        }

    @staticmethod
    def _mock_hdfc_metadata() -> Dict:
        """Mock metadata for HDFC net banking flow."""
        return {
            "title": "HDFC Net Banking Login Flow",
            "description": "HDFC net banking authentication and account access",
            "actors": ["User", "HDFC Web Portal", "Authentication Service", "Account Database", "2FA Service"],
            "steps_count": 6,
            "critical_components": ["Authentication Service", "Account Database"],
            "sequence_steps": [
                {"num": 1, "from": "User", "to": "HDFC Web Portal", "action": "Navigate to net banking", "failure_critical": False},
                {"num": 2, "from": "User", "to": "Authentication Service", "action": "Enter credentials", "failure_critical": False},
                {"num": 3, "from": "Authentication Service", "to": "Account Database", "action": "Verify login", "failure_critical": True},
                {"num": 4, "from": "2FA Service", "to": "User", "action": "Send OTP", "failure_critical": True},
                {"num": 5, "from": "User", "to": "2FA Service", "action": "Submit OTP", "failure_critical": True},
                {"num": 6, "from": "HDFC Web Portal", "to": "User", "action": "Display account dashboard", "failure_critical": False},
            ]
        }

    @staticmethod
    def _mock_generic_metadata(text: str) -> Dict:
        """Generate generic metadata from extracted text."""
        return {
            "title": "System Flow Diagram",
            "description": text[:200],
            "actors": ["Component A", "Component B", "Component C"],
            "steps_count": 5,
            "critical_components": ["Component A", "Component B"],
            "sequence_steps": []
        }

    def image_to_base64(self, image_path: str) -> str:
        """Convert image to base64 for transmission to LLM APIs."""
        with open(image_path, 'rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')


# Singleton
_processor_instance = None


def get_diagram_processor() -> DiagramProcessor:
    """Get or create processor singleton."""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = DiagramProcessor()
    return _processor_instance
