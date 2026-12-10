import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "vector_db"

# Ollama configuration
LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "llama3.2:1b"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text"
)

# Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", 3))

# FAISS storage
FAISS_INDEX_PATH = VECTOR_DB_DIR / "faiss.index"
METADATA_PATH = VECTOR_DB_DIR / "metadata.json"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)