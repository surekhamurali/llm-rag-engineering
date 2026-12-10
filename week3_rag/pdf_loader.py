from pypdf import PdfReader


def load_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    documents = []

    for page_number, page in enumerate(reader.pages):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "text": text.strip(),
                "page": page_number + 1,
                "source": str(pdf_path)
            })

    return documents