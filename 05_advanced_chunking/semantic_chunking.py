import re

import ollama
import numpy as np


MODEL = "nomic-embed-text"

SIMILARITY_THRESHOLD = 0.30


def split_sentences(text):
    """Split text into sentences."""

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def generate_embeddings(sentences):
    """Generate embeddings for sentences using Ollama."""

    response = ollama.embed(
        model=MODEL,
        input=sentences,
    )

    return np.array(
        response["embeddings"],
        dtype=np.float32,
    )


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity."""

    denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / denominator
    )


def semantic_chunking(text, threshold=SIMILARITY_THRESHOLD):

    sentences = split_sentences(text)

    if not sentences:
        return []

    if len(sentences) == 1:
        return [sentences[0]]

    embeddings = generate_embeddings(sentences)

    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):

        similarity = cosine_similarity(
            embeddings[i - 1],
            embeddings[i],
        )

        print(
            f"Similarity between sentence {i} "
            f"and {i + 1}: {similarity:.4f}"
        )

        if similarity >= threshold:

            current_chunk.append(sentences[i])

        else:

            chunks.append(" ".join(current_chunk))

            current_chunk = [sentences[i]]

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def main():

    text = """
    Python is a popular programming language.
    Python supports functions and classes.
    Python is widely used in software development.

    Computer vision allows computers to understand images.
    Object detection identifies objects in images.
    YOLO is commonly used for real-time object detection.

    Deep learning uses neural networks.
    CNNs are widely used for image classification.
    """

    chunks = semantic_chunking(text)

    print("\nSemantic chunks:\n")

    for index, chunk in enumerate(chunks, start=1):

        print(f"Chunk {index}:")
        print(chunk)
        print("-" * 60)


if __name__ == "__main__":
    main()