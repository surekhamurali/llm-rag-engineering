import ollama

response = ollama.embed(
    model="nomic-embed-text",
    input="Computer vision is an exciting field.",
)

vector = response["embeddings"][0]

print("Embedding vector:", vector)
print("Number of dimensions:", len(vector))
print("Data type:", type(vector))