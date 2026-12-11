
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from rag import load_documents, create_chunks


# STEP 1: Load Embedding Model

model = SentenceTransformer("all-MiniLM-L6-v2")


# STEP 2: Similarity Settings

TOP_K = 2
SIMILARITY_THRESHOLD = 0.35


# STEP 3: Global Variables

chunks = []
document_embeddings = None


# STEP 4: Refresh Documents and Embeddings

def refresh_documents():

    global chunks, document_embeddings

    print("Refreshing documents...")

    # Load latest documents
    documents = load_documents()

    # Create chunks
    new_chunks = create_chunks(documents)

    if not new_chunks:

        chunks = []
        document_embeddings = None

        print("No documents available.")

        return False

    # Extract text from chunks
    texts = [
        chunk["text"]
        for chunk in new_chunks
    ]

    # Generate embeddings
    print("Generating document embeddings...")

    new_embeddings = model.encode(texts)

    # Update global data
    chunks = new_chunks
    document_embeddings = new_embeddings

    print("Documents refreshed successfully!")

    return True


# STEP 5: Initial Document Loading

refresh_documents()


# STEP 6: Semantic Search

def semantic_search(user_question):

    if not chunks or document_embeddings is None:

        return "No document content available."

    # Generate question embedding
    question_embedding = model.encode(
        [user_question]
    )

    # Calculate cosine similarity
    similarities = cosine_similarity(
        question_embedding,
        document_embeddings
    )[0]

    # Get top matching chunks
    top_indices = similarities.argsort()[::-1][:TOP_K]

    results = []

    for index in top_indices:

        score = similarities[index]

        if score < SIMILARITY_THRESHOLD:
            continue

        results.append(
            f"Source: {chunks[index]['source']}\n"
            f"Similarity: {score:.4f}\n"
            f"Information: {chunks[index]['text']}"
        )

    if not results:

        return "No relevant information found in documents."

    return "\n\n".join(results)


# STEP 7: Independent Testing

if __name__ == "__main__":

    print("===== TAVLISH SEMANTIC SEARCH =====")

    while True:

        question = input(
            "\nAsk a question (exit to stop): "
        ).strip()

        if question.lower() == "exit":

            print("Goodbye!")
            break

        if not question:
            continue

        result = semantic_search(question)

        print("\n========== SEARCH RESULTS ==========")

        print(result)
