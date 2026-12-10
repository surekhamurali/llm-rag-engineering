import ollama


MODEL = "llama3.2:1b"


def generate_answer(question, context):

    prompt = f"""
    You are a helpful technical assistant.

    Answer the question using only the provided context.

    If the answer is not available in the context,
    say that the document does not contain enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2
        }
    )

    return response["message"]["content"]


if __name__ == "__main__":

    context = """
    YOLO is a real-time object detection algorithm.
    It predicts object locations and classes.
    """

    question = "What is YOLO?"

    answer = generate_answer(question, context)

    print(answer)