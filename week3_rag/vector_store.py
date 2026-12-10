import json

import faiss
import numpy as np

from config import (
    FAISS_INDEX_PATH,
    METADATA_PATH
)


def create_vector_store(chunks, embeddings):

    vectors = np.array(
        embeddings,
        dtype="float32"
    )

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings
    index.add(vectors)

    # Save FAISS index
    faiss.write_index(
        index,
        str(FAISS_INDEX_PATH)
    )

    # Save document metadata
    with open(METADATA_PATH, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("FAISS vector database created successfully!")


def load_vector_store():

    index = faiss.read_index(
        str(FAISS_INDEX_PATH)
    )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:

        chunks = json.load(file)

    return index, chunks