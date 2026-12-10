
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pdf_reader import read_pdf


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"


# STEP 1: Load all documents
def load_documents():

    documents = []

    # Load knowledge.txt
    txt_path = BASE_DIR / "knowledge.txt"

    if txt_path.exists():

        text = txt_path.read_text(encoding="utf-8")

        if text.strip():
            documents.append({
                "source": txt_path.name,
                "content": text
            })

    # Load all PDF files
    if DOCUMENTS_DIR.exists():

        pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

        for pdf_path in pdf_files:

            if pdf_path.stat().st_size == 0:
                print(f"Skipping empty PDF: {pdf_path.name}")
                continue

            try:

                pdf_text = read_pdf(pdf_path)

                if pdf_text.strip():

                    documents.append({
                        "source": pdf_path.name,
                        "content": pdf_text
                    })

                    print(f"Loaded: {pdf_path.name}")

            except Exception as error:

                print(f"Error reading {pdf_path.name}: {error}")

    return documents


# STEP 2: Create chunks with source names
def create_chunks(documents):

    chunks = []

    for document in documents:

        lines = document["content"].splitlines()

        for line in lines:

            line = line.strip()

            if line:

                chunks.append({
                    "source": document["source"],
                    "text": line
                })

    return chunks


# STEP 3: Retrieve top 3 relevant chunks
def retrieve_information(question):

    documents = load_documents()

    if not documents:
        return "No document content available."

    chunks = create_chunks(documents)

    if not chunks:
        return "No document content available."

    texts = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(stop_words="english")

    try:

        document_vectors = vectorizer.fit_transform(texts)

    except ValueError:

        return "Unable to process document text."

    question_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    top_indices = similarities.argsort()[::-1][:3]

    results = []

    print("\n========== SEARCH RESULTS ==========")

    for index in top_indices:

        score = similarities[index]

        if score >= 0.1:

            matched_chunk = chunks[index]

            print(f"\nSource: {matched_chunk['source']}")
            print(f"Score: {score:.4f}")
            print(f"Text: {matched_chunk['text']}")

            results.append(
                f"Source: {matched_chunk['source']}\n"
                f"Information: {matched_chunk['text']}"
            )

    if not results:

        return "No relevant information found in the documents."

    return "\n\n".join(results)


# STEP 4: Test independently
if __name__ == "__main__":

    print("===== TAVLISH MULTI-PDF SEARCH =====")

    while True:

        question = input(
            "\nAsk your question (exit to stop): "
        ).strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        result = retrieve_information(question)

        print("\n========== FINAL RESULT ==========")
        print(result)
