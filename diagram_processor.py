"""
Image embedding and multimodal reasoning utilities.
Generates embeddings for sequence diagrams and coordinates with LLM.
"""
import base64
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import hashlib

try:
    from PIL import Image
    import pytesseract
except ImportError:
    print("Warning: PIL and pytesseract not installed. Image processing will use mock implementations.")

from config import MAX_IMAGE_SIZE, SUPPORTED_IMAGE_FORMATS, EMBEDDING_DIMENSION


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
        """
        Extract text from diagram using OCR (pytesseract).
        
        For POC, returns mock extracted text.
        In production: Use Tesseract or cloud OCR APIs.
        """
        try:
            img = Image.open(image_path)
            # Resize to avoid OCR slowdown
            img.thumbnail(MAX_IMAGE_SIZE)
            text = pytesseract.image_to_string(img)
            return text.strip()
        except Exception as e:
            print(f"Warning: Could not extract text from {image_path}: {e}")
            # Return mock structured text for demo
            return """
            PhonePe Checkout Flow
            Actors: User, App, Bank API, Payment Gateway
            Steps:
            1. User opens app
            2. User selects payment method
            3. App requests bank details
            4. Bank API validates credentials
            5. Payment Gateway processes transaction
            6. Success confirmation sent to user
            """

    def generate_image_embedding(self, image_path: str) -> List[float]:
        """
        Generate a multimodal embedding for the diagram image.
        
        Mock implementation: Creates a deterministic embedding based on file content.
        
        Production implementation options:
        1. CLIP model:
           from transformers import CLIPProcessor, CLIPModel
           model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
           processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
           image = Image.open(image_path)
           inputs = processor(images=image, return_tensors="pt")
           outputs = model(**inputs)
           embedding = outputs.image_embeds[0].detach().numpy().tolist()
        
        2. Llama-Vision via Ollama:
           Use the embedding endpoint from the model
        """
        try:
            with open(image_path, 'rb') as f:
                file_content = f.read()
            
            # Create deterministic embedding from file hash
            hash_obj = hashlib.sha256(file_content)
            hash_digest = hash_obj.digest()
            
            embedding = []
            for i in range(0, len(hash_digest), 2):
                if i + 1 < len(hash_digest):
                    val = (hash_digest[i] + hash_digest[i + 1]) / 512.0
                    embedding.append(val - 0.5)
            
            # Pad to EMBEDDING_DIMENSION
            if len(embedding) < EMBEDDING_DIMENSION:
                embedding.extend([0.0] * (EMBEDDING_DIMENSION - len(embedding)))
            else:
                embedding = embedding[:EMBEDDING_DIMENSION]
            
            return embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return [0.0] * EMBEDDING_DIMENSION

    def extract_metadata(self, image_path: str) -> Dict:
        """
        Extract structured metadata from sequence diagram.
        
        Returns:
            {
                "title": "PhonePe Checkout Flow",
                "actors": ["User", "App", "Bank API", "Payment Gateway"],
                "steps_count": 6,
                "critical_components": ["Bank API", "Payment Gateway"],
                "sequence_steps": [
                    {"num": 1, "from": "User", "to": "App", "action": "..."},
                    ...
                ]
            }
        """
        extracted_text = self.extract_text_from_image(image_path)
        
        # Mock: For POC, return hardcoded metadata for demo diagrams
        # In production, use Claude/LLaVA to parse the diagram structure
        
        if "PhonePe" in extracted_text or "phonpe" in image_path.lower():
            return self._mock_phonpe_metadata()
        elif "HDFC" in extracted_text or "hdfc" in image_path.lower():
            return self._mock_hdfc_metadata()
        else:
            # Generic fallback
            return self._mock_generic_metadata(extracted_text)

    @staticmethod
    def _mock_phonpe_metadata() -> Dict:
        """Mock metadata for PhonePe checkout flow."""
        return {
            "title": "PhonePe Checkout Flow",
            "description": "End-to-end payment checkout from app open to success",
            "actors": ["User", "PhonePe App", "Bank API", "Payment Gateway", "Card Network"],
            "steps_count": 7,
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
