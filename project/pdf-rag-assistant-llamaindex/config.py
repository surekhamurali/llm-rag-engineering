from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DOCUMENT_DIR = BASE_DIR / "documents"
STORAGE_DIR = BASE_DIR / "storage"

LLM_MODEL = "llama3.2:1b"
EMBED_MODEL = "nomic-embed-text"

TOP_K = 3
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

OLLAMA_BASE_URL = "http://localhost:11434"