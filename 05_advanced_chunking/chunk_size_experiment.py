def chunk_text(text, chunk_size=100, overlap=20):

    words = text.split()

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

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
Python is a programming language used in software development.
It is popular in artificial intelligence and machine learning.
Python provides libraries such as NumPy, Pandas and OpenCV.
Computer vision enables computers to understand images and videos.
YOLO is widely used for real-time object detection.
Deep learning uses neural networks to learn complex patterns.
RAG combines information retrieval with language models.
FAISS is a library used for efficient vector similarity search.
""" * 10


configurations = [
    (50, 0),
    (50, 10),
    (100, 20),
    (150, 30),
    (200, 40),
]


for chunk_size, overlap in configurations:

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    print("\nConfiguration:")
    print("Chunk size:", chunk_size)
    print("Overlap:", overlap)
    print("Number of chunks:", len(chunks))

    average_length = sum(
        len(chunk.split()) for chunk in chunks
    ) / len(chunks)

    print("Average words per chunk:", round(average_length, 2))