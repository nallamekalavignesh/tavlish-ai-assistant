
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Prepare sentences
sentences = [
    "Java is used for backend development.",
    "Java helps developers build server-side applications.",
    "Python is used for machine learning."
]

# Step 3: Generate embeddings
embeddings = model.encode(sentences)

# Step 4: Calculate similarity
similarity = cosine_similarity(embeddings)

# Step 5: Display results
for i in range(len(sentences)):

    print("\nSentence:", sentences[i])

    for j in range(len(sentences)):

        print(
            f"Similarity with Sentence {j+1}: "
            f"{similarity[i][j]:.4f}"
        )
