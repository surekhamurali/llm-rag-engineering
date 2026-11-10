import ollama

EMBED_MODEL = "nomic-embed-text"

texts = [
    "I love programming in Python.",
    "Python is my favourite programming language.",
    "I enjoy cooking Italian food.",
]

response = ollama.embed(
    model=EMBED_MODEL,
    input=texts,
)

embeddings = response["embeddings"]

for text, vector in zip(texts, embeddings):
    print("\nText:", text)
    print("Vector dimensions:", len(vector))
    print("First 10 values:", vector[:10])