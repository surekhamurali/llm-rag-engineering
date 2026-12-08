import json

import faiss
import numpy as np
import ollama

from config import (
    EMBED_MODEL,
    INDEX_PATH,
    METADATA_PATH,
    TOP_K
)


def load_index():

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return index, metadata


def generate_query_embedding(query):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=query
    )

    embedding = np.array(
        response["embeddings"],
        dtype="float32"
    )

    faiss.normalize_L2(embedding)

    return embedding


def semantic_search(query, index, metadata):

    query_embedding = generate_query_embedding(query)

    scores, indices = index.search(
        query_embedding,
        min(TOP_K, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "filename": metadata[idx]["filename"],
            "chunk_id": metadata[idx]["chunk_id"],
            "text": metadata[idx]["text"],
            "similarity": float(score)
        })

    return results


def main():

    index, metadata = load_index()

    print("\nSemantic Search Application")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Please enter a question.")
            continue

        results = semantic_search(
            query,
            index,
            metadata
        )

        print("\nSearch Results:")

        for result in results:

            print("\n----------------------------")

            print("Document:", result["filename"])

            print("Chunk:", result["chunk_id"])

            print("Similarity:", round(result["similarity"], 4))

            print("Text:", result["text"])


if __name__ == "__main__":
    main()