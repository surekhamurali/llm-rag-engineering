import re


def sentence_chunking(text, sentences_per_chunk=2):

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []

    for i in range(0, len(sentences), sentences_per_chunk):

        chunk = " ".join(
            sentences[i:i + sentences_per_chunk]
        )

        chunks.append(chunk)

    return chunks


text = """
Python is a programming language.
It is easy to learn.
Python is widely used in machine learning.
Computer vision helps computers understand images.
YOLO is used for object detection.
"""

chunks = sentence_chunking(
    text,
    sentences_per_chunk=2,
)

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}:")
    print(chunk)