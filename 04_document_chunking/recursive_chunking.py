def recursive_chunking(text, max_chunk_size=100):

    separators = ["\n\n", "\n", ". ", " "]

    def split_text(text, separator_index=0):

        if len(text) <= max_chunk_size:
            return [text]

        if separator_index >= len(separators):
            return [
                text[i:i + max_chunk_size]
                for i in range(0, len(text), max_chunk_size)
            ]

        separator = separators[separator_index]

        parts = text.split(separator)

        chunks = []
        current_chunk = ""

        for part in parts:

            candidate = (
                current_chunk + separator + part
                if current_chunk
                else part
            )

            if len(candidate) <= max_chunk_size:
                current_chunk = candidate

            else:
                if current_chunk:
                    chunks.append(current_chunk)

                if len(part) > max_chunk_size:
                    chunks.extend(
                        split_text(part, separator_index + 1)
                    )
                    current_chunk = ""
                else:
                    current_chunk = part

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    return split_text(text)


text = """
Python is a programming language used for software development.

It supports functions, classes and modules.

Computer vision is a field of artificial intelligence.
It allows computers to understand images and videos.

YOLO is a popular object detection model.
"""

chunks = recursive_chunking(
    text,
    max_chunk_size=100,
)

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}:")
    print(chunk)
    print("Characters:", len(chunk))