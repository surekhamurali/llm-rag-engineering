import ollama

from config import LLM_MODEL


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return "I could not find relevant information in the PDF."

    # Prepare context
    context = ""

    for i, chunk in enumerate(retrieved_chunks):

        context += f"""
        Source {i + 1}
        File: {chunk['source']}
        Page: {chunk['page']}

        Content:
        {chunk['text']}

        """

    prompt = f"""
    You are a helpful AI assistant.

    Answer the user's question using ONLY
    the information provided in the context.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the provided document.

    Include page references when possible.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = ollama.chat(

        model=LLM_MODEL,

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