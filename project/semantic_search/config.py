from pathlib import Path

EMBED_MODEL = "nomic-embed-text"

BASE_DIR = Path(__file__).parent

DOCUMENT_DIR = BASE_DIR / "documents"

INDEX_PATH = BASE_DIR / "faiss_index.bin"

METADATA_PATH = BASE_DIR / "metadata.json"

CHUNK_SIZE = 80

CHUNK_OVERLAP = 15

TOP_K = 9



# projects/
# └── semantic-search/
#     ├── documents/
#     │   ├── python.txt
#     │   ├── machine_learning.txt
#     │   ├── computer_vision.txt
#     │   └── rag.txt
#     │
#     ├── ingest.py
#     ├── search.py
#     ├── config.py
#     ├── requirements.txt
#     └── README.md