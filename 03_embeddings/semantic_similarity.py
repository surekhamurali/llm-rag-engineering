import ollama
import numpy as np

MODEL = "nomic-embed-text"

sentences = [
    "I love programming in Python.",
    "I love programming in Python.",
    "Python is my favourite programming language.",
    "I enjoy cooking Italian food.",
    "I develop applications using Python.",
    "Deep learning is used in computer vision.",
]


def get_embeddings(texts):
    response = ollama.embed(
        model=MODEL,
        input=texts,
    )

    return response["embeddings"]


def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)

    return np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )


embeddings = get_embeddings(sentences)

query_index = 0
query_vector = embeddings[query_index]

print("Query:", sentences[query_index])
print("\nSimilarity results:\n")

for index, vector in enumerate(embeddings):

    if index == query_index:
        continue

    score = cosine_similarity(query_vector, vector)

    print(f"Sentence: {sentences[index]}")
    print(f"Similarity: {score:.4f}")
    print("-" * 50)