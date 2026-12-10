
from pathlib import Path
from pypdf import PdfReader


def read_pdf(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    reader = PdfReader(str(file_path))

    extracted_text = ""

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

        print(f"Page {page_number} processed")

    return extracted_text


if __name__ == "__main__":

    pdf_path = Path(__file__).parent / "sample.pdf"

    text = read_pdf(pdf_path)

    if text.strip():
        print("\nPDF Content:")
        print(text)
    else:
        print("No extractable text found in PDF.")
