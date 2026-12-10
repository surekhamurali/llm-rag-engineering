from llama_index.core import (
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from config import (
    STORAGE_DIR,
    LLM_MODEL,
    EMBED_MODEL,
    TOP_K,
    OLLAMA_BASE_URL,
)


def configure_llamaindex():
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120.0,
    )

    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def load_index():
    configure_llamaindex()

    if not STORAGE_DIR.exists():
        raise FileNotFoundError(
            "Index not found. Run python ingest.py first."
        )

    storage_context = StorageContext.from_defaults(
        persist_dir=str(STORAGE_DIR)
    )

    index = load_index_from_storage(storage_context)

    return index


def ask_question(query):
    index = load_index()

    query_engine = index.as_query_engine(
        similarity_top_k=TOP_K
    )

    response = query_engine.query(query)

    print("\nAnswer:")
    print(response)

    print("\nRetrieved source chunks:")

    for i, source_node in enumerate(response.source_nodes, start=1):
        print(f"\nSource {i}")

        print("Metadata:", source_node.node.metadata)
        print("Similarity score:", source_node.score)
        print("Text:")
        print(source_node.node.get_content())


if __name__ == "__main__":
    print("PDF Question Answering using LlamaIndex")

    while True:
        question = input("\nAsk a question (or type 'exit'): ")

        if question.lower().strip() == "exit":
            break

        if question.strip():
            ask_question(question)