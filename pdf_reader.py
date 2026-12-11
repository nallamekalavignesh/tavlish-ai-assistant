
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError


def read_pdf(file_path):

    file_path = Path(file_path)

    # STEP 1: Check file existence

    if not file_path.exists():

        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )


    # STEP 2: Check file extension

    if file_path.suffix.lower() != ".pdf":

        raise ValueError(
            "Invalid file format. Please upload a PDF."
        )


    # STEP 3: Check empty file

    if file_path.stat().st_size == 0:

        raise ValueError(
            "The uploaded PDF file is empty."
        )


    # STEP 4: Open PDF safely

    try:

        reader = PdfReader(str(file_path))

        # Check password protection

        if reader.is_encrypted:

            try:
                reader.decrypt("")

            except Exception:

                raise ValueError(
                    "This PDF is password protected."
                )


        # Check pages

        if len(reader.pages) == 0:

            raise ValueError(
                "This PDF contains no pages."
            )


    except PdfReadError as e:

        raise ValueError(
            f"Invalid or corrupted PDF file: {e}"
        ) from e


    # STEP 5: Extract text

    extracted_text = ""

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            page_text = page.extract_text()

            if page_text:

                extracted_text += page_text + "\n"

            print(
                f"Page {page_number} processed"
            )

        except Exception as e:

            print(
                f"Page {page_number} extraction failed: {e}"
            )


    # STEP 6: Check extracted content

    if not extracted_text.strip():

        print(
            "Warning: No readable text found in PDF."
        )


    return extracted_text


# STEP 7: Independent Testing

if __name__ == "__main__":

    pdf_path = Path(__file__).parent / "sample.pdf"

    try:

        text = read_pdf(pdf_path)

        if text.strip():

            print("\nPDF Content:")
            print(text)

        else:

            print(
                "No extractable text found in PDF."
            )

    except Exception as e:

        print(f"PDF Processing Error: {e}")
