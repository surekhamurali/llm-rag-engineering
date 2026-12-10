import faiss
import numpy as np

from embeddings import generate_embeddings

from vector_store import load_vector_store

from config import TOP_K


def retrieve_documents(question):

    index, chunks = load_vector_store()

    # Generate embedding for user question
    query_embedding = generate_embeddings([question])

    query_vector = np.array(
        query_embedding,
        dtype="float32"
    )

    # Normalize query vector
    faiss.normalize_L2(query_vector)

    # Search FAISS
    scores, indices = index.search(
        query_vector,
        TOP_K
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({

            "text": chunks[idx]["text"],

            "page": chunks[idx]["page"],

            "source": chunks[idx]["source"],

            "score": float(score)

        })

    return results