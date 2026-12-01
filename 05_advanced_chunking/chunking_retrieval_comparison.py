import re

import faiss
import ollama
import numpy as np


MODEL = "nomic-embed-text"

documents = [
    """
    Python is a popular programming language.
    Python supports functions and classes.
    Python is widely used in software development.
    Python functions help organize reusable code.

    Computer vision allows computers to understand images.
    Object detection identifies objects in images.
    YOLO is commonly used for real-time object detection.
    YOLO can detect multiple objects in a single image.

    Deep learning uses neural networks.
    CNNs are widely used for image classification.
    Neural networks learn patterns from training data.
    """
]


def fixed_chunking(text, chunk_size=40, overlap=10):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunks.append(" ".join(words[start:end]))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def sentence_chunking(text, sentences_per_chunk=2):

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    chunks = []

    for i in range(0, len(sentences), sentences_per_chunk):

        chunks.append(
            " ".join(
                sentences[i:i + sentences_per_chunk]
            )
        )

    return chunks


def generate_embeddings(texts):

    response = ollama.embed(
        model=MODEL,
        input=texts,
    )

    return np.array(
        response["embeddings"],
        dtype=np.float32,
    )


def build_faiss_index(chunks):

    embeddings = generate_embeddings(chunks)

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])

    index.add(embeddings)

    return index


def search(query, chunks, index, top_k=3):

    query_embedding = generate_embeddings([query])

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(
        query_embedding,
        top_k,
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append(
            (chunks[idx], float(score))
        )

    return results


def main():

    text = documents[0]

    strategies = {
        "Fixed-size": fixed_chunking(text, 40, 10),
        "Sentence-based": sentence_chunking(text, 2),
    }

    query = "How does YOLO perform object detection?"

    print("Query:", query)

    for strategy_name, chunks in strategies.items():

        print("\n" + "=" * 60)
        print("Strategy:", strategy_name)
        print("Number of chunks:", len(chunks))

        index = build_faiss_index(chunks)

        results = search(
            query,
            chunks,
            index,
            top_k=3,
        )

        for rank, (chunk, score) in enumerate(
            results,
            start=1,
        ):

            print(f"\nResult {rank}")
            print("Similarity:", round(score, 4))
            print("Text:", chunk)


if __name__ == "__main__":
    main()