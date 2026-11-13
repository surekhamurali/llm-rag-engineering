def fixed_size_chunking(text, chunk_size=30, overlap=5):
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = words[start:end]
        chunks.append(" ".join(chunk))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


text = """
Python is a popular programming language.
It is widely used in artificial intelligence,
machine learning, data science and automation.
Python supports functions, classes and modules.
It is also used for developing web applications.
"""

chunks = fixed_size_chunking(
    text,
    chunk_size=20,
    overlap=3,
)

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}:")
    print(chunk)