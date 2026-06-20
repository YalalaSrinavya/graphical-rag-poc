# Installation & Setup Guide

## Step-by-Step Setup

### 1. Clone or Navigate to Project

```bash
cd "C:\Users\yalal\OneDrive\Desktop\Graphical_RAG_POC"
```

### 2. Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
venv\Scripts\activate

# Or using conda
conda create -n graphical_rag python=3.10
conda activate graphical_rag
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note for Windows users**: If you get errors with pytesseract, install Tesseract manually:

- Download: https://github.com/UB-Mannheim/tesseract/wiki
- Install to default location: `C:\Program Files\Tesseract-OCR`
- Add to Python (pytesseract will find it automatically, or set explicitly):

```python
import pytesseract
pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

### 4. Set Up Environment Variables

```bash
# For Claude API integration (required for full LLM reasoning)
set ANTHROPIC_API_KEY=sk-ant-your-key-here

# Or add to .env file:
# ANTHROPIC_API_KEY=sk-ant-your-key-here
```

For local Ollama (optional):
```bash
# Ensure Ollama is running
# ollama run llama2-vision
```

### 5. Verify Installation

```bash
python -c "import chromadb; import networkx; import PIL; print('✓ Core dependencies OK')"
```

### 6. Create Diagram Directory Structure

```bash
mkdir data\diagrams
mkdir data\vector_db
mkdir data\graph_db
```

### 7. Add Sample Diagrams (Optional)

Place `.png` or `.jpg` sequence diagram images in:
```
data/diagrams/
  ├── phonpe_checkout.png
  ├── hdfc_login.png
  └── upi_transaction.png
```

### 8. Run Demo

```bash
python demo.py
```

## Troubleshooting Installation

### Issue: "ModuleNotFoundError: No module named 'chromadb'"

**Solution**:
```bash
pip install chromadb==0.4.24
```

### Issue: "pytesseract.TesseractNotFoundError"

**Solution (Windows)**:
1. Download Tesseract OCR: https://github.com/UB-Mannheim/tesseract/wiki
2. Install to: `C:\Program Files\Tesseract-OCR`
3. In your Python code, add:
```python
import pytesseract
pytesseract.pytesseract.pytesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

**Solution (macOS)**:
```bash
brew install tesseract
```

**Solution (Linux)**:
```bash
sudo apt-get install tesseract-ocr
```

### Issue: "anthropic.APIConnectionError"

**Solution**:
- Get API key from: https://console.anthropic.com/
- Set environment variable: `export ANTHROPIC_API_KEY='sk-ant-...'`
- Verify: `python -c "import os; print(os.getenv('ANTHROPIC_API_KEY'))"`

### Issue: "networkx compatibility error"

**Solution**:
```bash
pip install --upgrade networkx==3.2
```

### Issue: "PIL cannot open image"

**Solution**: Ensure image format is supported (.png, .jpg, .jpeg)
```bash
# Convert images to PNG if needed
# Using ImageMagick:
magick convert input.bmp output.png
```

## Project Structure After Installation

```
Graphical_RAG_POC/
├── config.py                      # Configuration
├── vector_db.py                   # ChromaDB wrapper
├── knowledge_graph.py             # NetworkX + SQLite
├── diagram_processor.py           # Image processing
├── llm_client.py                  # LLM integrations
├── rag_system.py                  # Main orchestrator
├── demo.py                        # Demo script
├── requirements.txt               # Python dependencies
├── README.md                      # Main documentation
├── INSTALLATION.md               # This file
├── EDGE_CASES.md                 # Advanced scenarios
├── ARCHITECTURE.md               # (See below)
└── data/
    ├── diagrams/                 # Your sequence diagrams
    ├── vector_db/                # ChromaDB storage
    └── graph_db/
        └── sequence_flows.db     # SQLite graph database
```

## Quick Start After Installation

### Minimal Test

```python
from rag_system import get_rag_system

rag = get_rag_system()

# Query without diagrams (will show connection OK)
result = rag.query(
    question="What is a sequence diagram?",
    query_type="text"
)

print(result.reasoning)
```

### With Your Diagrams

```python
from rag_system import get_rag_system

rag = get_rag_system()

# Upload your diagram
diagram_id = rag.upload_diagram(
    diagram_name="My System Flow",
    image_path="data/diagrams/my_diagram.png",
    tags=["payment", "banking"]
)

# Query it
result = rag.query(
    question="If component X fails, what happens?",
    query_type="text"
)

print(result.reasoning)
print(result.grounding_evidence)
```

## Recommended Additional Tools

### For Diagram Creation
- **Draw.io**: https://draw.io (free, exports to PNG)
- **Lucidchart**: https://lucidchart.com
- **Miro**: https://miro.com

### For Local LLM (Optional)
- **Ollama**: https://ollama.ai (for local vision models)
- **LM Studio**: https://lmstudio.ai

### For Database Inspection
- **SQLite Browser**: https://sqlitebrowser.org
- **DB Browser for SQLite**: Any SQL IDE

## Environment Variables Checklist

| Variable | Required | Example |
|----------|----------|---------|
| `ANTHROPIC_API_KEY` | Yes (for Claude) | `sk-ant-...` |
| `OLLAMA_BASE_URL` | Optional | `http://localhost:11434` |
| `PYTHONPATH` | Optional | Add project root |

## Performance Tips

1. **Vector DB**: First query is slow (building indices). Subsequent queries are fast.
2. **LLM**: Claude API calls take 2-5 seconds. Local Ollama is faster but less accurate.
3. **Image Processing**: Large diagrams (>5MB) may be slow. Resize to ~1024x768 for best performance.

## Next Steps

1. ✓ Installation complete
2. → Read [README.md](README.md) for feature overview
3. → Run `python demo.py` to see system in action
4. → Check [EDGE_CASES.md](EDGE_CASES.md) for advanced usage
5. → Customize `config.py` for your environment

## Support

- See [README.md](README.md) for documentation
- See [EDGE_CASES.md](EDGE_CASES.md) for advanced scenarios
- Check code comments in `*.py` files for implementation details

---

**Ready to build Graphical RAG for your sequence diagrams!** 🚀
