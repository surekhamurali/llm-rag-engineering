from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_text(documents):

    chunks = []

    for document in documents:

        words = document["text"].split()

        start = 0

        while start < len(words):

            end = start + CHUNK_SIZE

            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            chunks.append({

                "text": chunk_text,

                "page": document["page"],

                "source": document["source"]

            })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks