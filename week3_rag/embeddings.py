import ollama

from config import EMBEDDING_MODEL


def generate_embeddings(texts):

    response = ollama.embed(

        model=EMBEDDING_MODEL,

        input=texts

    )

    return response["embeddings"]