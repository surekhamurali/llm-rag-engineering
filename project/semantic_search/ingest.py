import json

import faiss
import numpy as np
import ollama

from config import (
    DOCUMENT_DIR,
    EMBED_MODEL,
    INDEX_PATH,
    METADATA_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def load_documents():

    documents = []

    for file_path in DOCUMENT_DIR.glob("*.txt"):

        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "filename": file_path.name,
            "text": text
        })

    return documents


def create_chunks(text, chunk_size, overlap):

    words = text.split()

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

    return chunks


def generate_embeddings(texts):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    embeddings = np.array(
        response["embeddings"],
        dtype="float32"
    )

    return embeddings


def main():

    documents = load_documents()

    if not documents:
        raise ValueError("No text documents found.")

    all_chunks = []

    for document in documents:

        chunks = create_chunks(
            document["text"],
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        for chunk_id, chunk in enumerate(chunks):

            all_chunks.append({
                "filename": document["filename"],
                "chunk_id": chunk_id,
                "text": chunk
            })

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = generate_embeddings(texts)

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, str(INDEX_PATH))

    # Save chunk metadata separately
    with open(METADATA_PATH, "w", encoding="utf-8") as file:

        json.dump(all_chunks, file, indent=4)

    print("Document ingestion completed!")
    print("Total documents:", len(documents))
    print("Total chunks:", len(all_chunks))
    print("Embedding dimension:", dimension)


if __name__ == "__main__":
    main()