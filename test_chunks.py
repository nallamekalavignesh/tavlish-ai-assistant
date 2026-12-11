
from rag import load_documents, create_chunks

documents = load_documents()

chunks = create_chunks(documents)

for index, chunk in enumerate(chunks, start=1):

    print(f"\n========== CHUNK {index} ==========")

    print("Source:", chunk["source"])

    print("Word Count:", len(chunk["text"].split()))

    print("Content:")
    print(chunk["text"])

    print("=" * 50)
