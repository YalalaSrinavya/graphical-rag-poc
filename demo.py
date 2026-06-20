"""
Demo script showing end-to-end Graphical RAG usage.
This demonstrates uploading diagrams and querying the system.
"""
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_system import get_rag_system
from config import DIAGRAMS_DIR


def _ensure_sample_image(image_path: Path, label: str):
    """Create a simple placeholder diagram image if it doesn't exist.

    Metadata for the known demo diagrams is provided by the diagram processor,
    so even a placeholder image lets the full pipeline run end-to-end offline.
    """
    if image_path.exists():
        return
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (480, 200), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle([5, 5, 475, 195], outline="black")
        draw.text((20, 90), f"[sample diagram] {label}", fill="black")
        img.save(image_path)
        print(f"  Created placeholder image: {image_path}")
    except Exception as e:
        print(f"  Could not create placeholder image ({e}).")


def demo_usage():
    """
    Complete demo of the Graphical RAG system.
    """
    print("\n" + "="*80)
    print("GRAPHICAL RAG SYSTEM - PROOF OF CONCEPT DEMO")
    print("="*80)

    rag = get_rag_system()

    # Note: For the demo to fully work, you would need actual diagram images.
    # Here we demonstrate the API flow even without real images.

    print("\n[PART 1: DIAGRAM UPLOAD & INDEXING]")
    print("-" * 80)
    
    diagrams_to_upload = [
        {
            "name": "PhonePe Checkout Flow",
            "description": "Complete payment flow from app open to transaction success",
            "tags": ["payment", "banking", "checkout", "mobile"],
            "image_filename": "phonpe_checkout.png",
        },
        {
            "name": "HDFC Net Banking Login",
            "description": "Authentication and account access in HDFC net banking",
            "tags": ["banking", "authentication", "web", "hdfc"],
            "image_filename": "hdfc_login.png",
        },
    ]

    uploaded_diagrams = {}

    for diagram_info in diagrams_to_upload:
        try:
            image_path = DIAGRAMS_DIR / diagram_info["image_filename"]

            # Auto-create a placeholder image so the demo always runs offline.
            _ensure_sample_image(image_path, diagram_info["name"])

            print(f"\nUploading: {diagram_info['name']}")
            diagram_id = rag.upload_diagram(
                diagram_name=diagram_info["name"],
                image_path=str(image_path),
                description=diagram_info["description"],
                tags=diagram_info["tags"],
            )
            uploaded_diagrams[diagram_info["name"]] = diagram_id
            
        except Exception as e:
            print(f"✗ Error uploading {diagram_info['name']}: {e}")

    if not uploaded_diagrams:
        print("\n⚠ No diagrams were uploaded. See instructions below.\n")
        print("INSTRUCTIONS TO RUN FULL DEMO:")
        print("-" * 80)
        print("1. Create sample sequence diagram images and place them in:")
        print(f"   {DIAGRAMS_DIR}/")
        print("\n2. Name them as:")
        print("   - phonpe_checkout.png")
        print("   - hdfc_login.png")
        print("\n3. Make sure to have ChromaDB and dependencies installed:")
        print("   pip install chromadb pillow pytesseract networkx")
        print("\n4. For full LLM reasoning, set ANTHROPIC_API_KEY environment variable:")
        print("   export ANTHROPIC_API_KEY='your-key-here'")
        print("\n5. Re-run this script.")
        print("="*80 + "\n")
        return

    print("\n\n[PART 2: QUERY & REASONING]")
    print("-" * 80)

    # Example queries
    queries = [
        {
            "question": "If the Banking Database goes down, what is the impact on the PhonePe checkout flow?",
            "diagram_name": "PhonePe Checkout Flow",
        },
        {
            "question": "What are the critical components in the HDFC login process that would block user access?",
            "diagram_name": "HDFC Net Banking Login",
        },
        {
            "question": "How does the payment flow handle card network failures?",
            "diagram_name": "PhonePe Checkout Flow",
        },
    ]

    for query_info in queries:
        try:
            print(f"\n\nQUERY: {query_info['question']}")
            print("-" * 80)
            
            result = rag.query(
                question=query_info["question"],
                query_type="text",
            )
            
            print(f"\n[RETRIEVED DIAGRAMS]")
            for i, diag in enumerate(result.retrieved_diagrams, 1):
                print(f"{i}. {diag['name']} (similarity: {diag.get('similarity', 0):.2f})")
            
            print(f"\n[REASONING]")
            print(result.reasoning[:500] + "..." if len(result.reasoning) > 500 else result.reasoning)
            
            print(f"\n[GROUNDING EVIDENCE]")
            for evidence in result.grounding_evidence:
                print(f"  • {evidence}")
            
        except Exception as e:
            print(f"✗ Query failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n\n[PART 3: FAILURE ANALYSIS]")
    print("-" * 80)

    if uploaded_diagrams:
        for diagram_name, diagram_id in list(uploaded_diagrams.items())[:1]:
            try:
                print(f"\nAnalyzing failure scenarios in: {diagram_name}")
                print("-" * 80)
                
                failure_components = ["Banking DB", "Payment Gateway", "Bank API"]
                
                for component in failure_components:
                    print(f"\n  Component: {component}")
                    impact = rag.analyze_failure_scenario(diagram_id, component)
                    
                    if "error" not in impact:
                        print(f"    Severity: {impact.get('severity', 'UNKNOWN')}")
                        print(f"    Affected Steps: {impact.get('affected_steps', [])}")
                        print(f"    Business Impact: {impact.get('business_impact', 'N/A')[:100]}...")
                    else:
                        print(f"    Error: {impact['error']}")
                
            except Exception as e:
                print(f"✗ Failure analysis failed: {e}")

    print("\n\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print("\nKEY FEATURES DEMONSTRATED:")
    print("✓ Vector database indexing (ChromaDB)")
    print("✓ Knowledge graph construction (NetworkX + SQLite)")
    print("✓ Multimodal diagram embedding")
    print("✓ LLM-based reasoning over diagrams")
    print("✓ Failure impact analysis")
    print("✓ Grounded response generation")

    print("\n\nNEXT STEPS:")
    print("1. Customize queries in the queries[] list above")
    print("2. Add your own sequence diagram images to " + str(DIAGRAMS_DIR))
    print("3. Modify metadata extraction in diagram_processor.py for your diagrams")
    print("4. Integrate with your own database or diagram format")
    print("5. Add function calling for agentic diagram selection (see edge cases section)")
    print("\n")


def test_imports():
    """Test that all dependencies are importable."""
    print("Checking dependencies...\n")
    
    dependencies = {
        "chromadb": "Vector database",
        "networkx": "Knowledge graph",
        "PIL": "Image processing",
        "requests": "Ollama HTTP client",
        "dotenv": "Config loading",
        "pytesseract": "OCR (optional)",
    }

    for module, purpose in dependencies.items():
        try:
            __import__(module)
            print(f"OK  {module:14} - {purpose}")
        except ImportError:
            print(f"--  {module:14} - {purpose} (NOT INSTALLED)")

    print("\nTo install dependencies:  pip install -r requirements.txt")
    print("Local models (Ollama):    ollama pull nomic-embed-text qwen2.5 llava")


if __name__ == "__main__":
    test_imports()
    demo_usage()
