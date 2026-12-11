
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pdf_reader import read_pdf


# STEP 1: Project paths
BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"


# STEP 2: Chunking settings
CHUNK_SIZE = 100

OVERLAP = 20


# STEP 3: Retrieval settings
TOP_K = 2

SIMILARITY_THRESHOLD = 0.1


# STEP 4: Load all documents
def load_documents():

    documents = []

    # Load knowledge.txt
    txt_path = BASE_DIR / "knowledge.txt"

    if txt_path.exists():

        text = txt_path.read_text(
            encoding="utf-8"
        )

        if text.strip():

            documents.append({

                "source": txt_path.name,

                "content": text

            })

            print(f"Loaded: {txt_path.name}")

    # Load all PDF files
    if DOCUMENTS_DIR.exists():

        pdf_files = list(
            DOCUMENTS_DIR.glob("*.pdf")
        )

        for pdf_path in pdf_files:

            # Skip empty PDFs
            if pdf_path.stat().st_size == 0:

                print(
                    f"Skipping empty PDF: {pdf_path.name}"
                )

                continue

            try:

                pdf_text = read_pdf(pdf_path)

                if pdf_text.strip():

                    documents.append({

                        "source": pdf_path.name,

                        "content": pdf_text

                    })

                    print(
                        f"Loaded: {pdf_path.name}"
                    )

            except Exception as error:

                print(
                    f"Error reading {pdf_path.name}: {error}"
                )

    return documents


# STEP 5: Create smart chunks
def create_chunks(documents):

    chunks = []

    for document in documents:

        # Split content into paragraphs
        paragraphs = document["content"].split("\n\n")

        current_words = []

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            paragraph_words = paragraph.split()

            # Case 1: Paragraph is larger than CHUNK_SIZE
            if len(paragraph_words) > CHUNK_SIZE:

                # Save existing chunk
                if current_words:

                    chunks.append({

                        "source": document["source"],

                        "text": " ".join(current_words)

                    })

                    current_words = []

                # Split large paragraph into smaller chunks
                start = 0

                while start < len(paragraph_words):

                    end = start + CHUNK_SIZE

                    chunk_words = paragraph_words[start:end]

                    chunks.append({

                        "source": document["source"],

                        "text": " ".join(chunk_words)

                    })

                    # Move forward while keeping overlap
                    start += CHUNK_SIZE - OVERLAP

                # Keep overlap from the final chunk
                current_words = paragraph_words[-OVERLAP:]

            # Case 2: Small paragraph
            else:

                # Merge paragraph if it fits
                if len(current_words) + len(paragraph_words) <= CHUNK_SIZE:

                    current_words.extend(paragraph_words)

                else:

                    # Save current chunk
                    if current_words:

                        chunks.append({

                            "source": document["source"],

                            "text": " ".join(current_words)

                        })

                    # Carry previous words as overlap
                    overlap_words = current_words[-OVERLAP:]

                    # Ensure chunk size never exceeds the limit
                    if len(overlap_words) + len(paragraph_words) <= CHUNK_SIZE:

                        current_words = overlap_words + paragraph_words

                    else:

                        current_words = paragraph_words

        # Save remaining words
        if current_words:

            chunks.append({

                "source": document["source"],

                "text": " ".join(current_words)

            })

    print(
        f"\nTotal chunks created: {len(chunks)}"
    )

    return chunks


# STEP 6: Split multiple questions
def split_questions(user_message):

    questions = [

        question.strip()

        for question in user_message.replace(
            "\n", "?"
        ).split("?")

        if question.strip()

    ]

    return questions


# STEP 7: Retrieve relevant information
def retrieve_information(user_message):

    # Load documents
    documents = load_documents()

    if not documents:

        return "No document content available."

    # Create chunks
    chunks = create_chunks(documents)

    if not chunks:

        return "No document content available."

    # Extract chunk text
    texts = [

        chunk["text"]

        for chunk in chunks

    ]

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    try:

        document_vectors = vectorizer.fit_transform(
            texts
        )

    except ValueError:

        return "Unable to process document text."

    # Split user message into individual questions
    questions = split_questions(user_message)

    all_results = []

    # Process each question separately
    for question in questions:

        print("\n================================")

        print(
            f"Question: {question}"
        )

        print("================================")

        # Convert question into TF-IDF vector
        question_vector = vectorizer.transform(
            [question]
        )

        # Calculate cosine similarity
        similarities = cosine_similarity(
            question_vector,
            document_vectors
        )[0]

        # Get top K chunks
        top_indices = similarities.argsort()[::-1][:TOP_K]

        question_results = []

        # Process retrieved chunks
        for index in top_indices:

            score = similarities[index]

            matched_chunk = chunks[index]

            print(
                f"\nSimilarity Score: {score:.4f}"
            )

            print(
                f"Source: {matched_chunk['source']}"
            )

            # Check similarity threshold
            if score >= SIMILARITY_THRESHOLD:

                print(
                    f"Text: {matched_chunk['text']}"
                )

                question_results.append(

                    f"Source: {matched_chunk['source']}\n"

                    f"Information: {matched_chunk['text']}"

                )

            else:

                print(
                    "Chunk rejected: Low similarity score"
                )

        # Save results for each question
        if question_results:

            all_results.append(

                f"Question: {question}\n"

                + "\n\n".join(question_results)

            )

        else:

            all_results.append(

                f"Question: {question}\n"

                "No relevant information found in the documents."

            )

    return "\n\n--------------------------\n\n".join(
        all_results
    )


# STEP 8: Test independently
if __name__ == "__main__":

    print(
        "===== TAVLISH SMART RAG SEARCH ====="
    )

    while True:

        user_message = input(
            "\nAsk your question (exit to stop): "
        ).strip()

        if user_message.lower() == "exit":

            print("Goodbye!")

            break

        if not user_message:

            continue

        result = retrieve_information(
            user_message
        )

        print(
            "\n========== FINAL RESULT =========="
        )

        print(result)
