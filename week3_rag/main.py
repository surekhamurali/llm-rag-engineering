import argparse

from pdf_loader import load_pdf

from chunking import split_text

from embeddings import generate_embeddings

from vector_store import create_vector_store

from retriever import retrieve_documents

from generator import generate_answer


def ingest_pdf(pdf_path):

    print("\n1. Loading PDF...")

    documents = load_pdf(pdf_path)

    if not documents:
        print("No extractable text found in the PDF.")
        return

    print(f"Extracted {len(documents)} pages.")

    print("\n2. Splitting text into chunks...")

    chunks = split_text(documents)

    if not chunks:
        print("No text chunks generated.")
        return

    print(f"Created {len(chunks)} chunks.")

    print("\n3. Generating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    print(f"Generated {len(embeddings)} embeddings.")

    print("\n4. Creating FAISS vector database...")

    create_vector_store(chunks, embeddings)

    print("\nPDF ingestion completed successfully!")


def ask_question(question):

    print("\n1. Retrieving relevant documents...")

    retrieved_chunks = retrieve_documents(question)

    if not retrieved_chunks:
        print("No relevant documents found.")
        return

    print(f"Retrieved {len(retrieved_chunks)} chunks.")

    print("\n2. Generating answer using Ollama...")

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    print("\n========== ANSWER ==========\n")

    print(answer)

    print("\n========== SOURCES ==========\n")

    for chunk in retrieved_chunks:

        print(
            f"File: {chunk['source']} | "
            f"Page: {chunk['page']} | "
            f"Similarity: {chunk['score']:.4f}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="PDF RAG Application using Ollama and FAISS"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest")

    ingest_parser.add_argument(
        "pdf_path",
        help="Path to PDF file"
    )

    # Ask command
    ask_parser = subparsers.add_parser("ask")

    ask_parser.add_argument(
        "question",
        help="Question about the PDF"
    )

    args = parser.parse_args()

    if args.command == "ingest":

        ingest_pdf(args.pdf_path)

    elif args.command == "ask":

        ask_question(args.question)


if __name__ == "__main__":

    main()