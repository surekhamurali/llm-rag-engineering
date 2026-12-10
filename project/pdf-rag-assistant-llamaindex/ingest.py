from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from config import (
    DOCUMENT_DIR,
    STORAGE_DIR,
    LLM_MODEL,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    OLLAMA_BASE_URL,
)


def configure_llamaindex():
    # Local LLM for answer generation
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120.0,
    )

    # Local embedding model
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )

    # Text splitting configuration
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def ingest_documents():
    configure_llamaindex()

    if not DOCUMENT_DIR.exists():
        raise FileNotFoundError(f"Document folder not found: {DOCUMENT_DIR}")

    # Step 1: Load PDFs
    documents = SimpleDirectoryReader(
        input_dir=str(DOCUMENT_DIR),
        required_exts=[".pdf"],
    ).load_data()

    if not documents:
        print("No PDF documents found.")
        return

    print(f"Loaded {len(documents)} document pages.")

    # Step 2: Create vector index
    index = VectorStoreIndex.from_documents(documents)

    # Step 3: Save index and metadata locally
    index.storage_context.persist(
        persist_dir=str(STORAGE_DIR)
    )

    print("Ingestion completed successfully.")
    print(f"Index saved to: {STORAGE_DIR}")


if __name__ == "__main__":
    ingest_documents()