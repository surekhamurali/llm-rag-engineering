import ollama

texts = [
    "I love programming in Python.",
    "Python is my favourite programming language.",
    "I enjoy cooking Italian food.",
    "I develop applications using Python.",
]

response = ollama.embed(
    # model="nomic-embed-text",
    model="embeddinggemma",
    input=texts,
)

embeddings = response["embeddings"]

for index, text in enumerate(texts):
    print(f"\nSentence {index + 1}: {text}")
    print("Vector dimensions:", len(embeddings[index]))