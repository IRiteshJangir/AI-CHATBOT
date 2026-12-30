
from google import genai
from dotenv import load_dotenv
import os
import numpy as np

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Gemini embedding model
MODEL = "gemini-embedding-001"


# --------------------------------
# STEP 1: Sample document database
# --------------------------------

documents = [
    "Python is a popular programming language used in AI development.",
    "JavaScript is used for frontend and backend web development.",
    "React is a JavaScript library for building user interfaces.",
    "FastAPI is a Python framework for building backend APIs.",
    "Machine learning helps computers learn patterns from data.",
    "MongoDB is a NoSQL database used to store application data.",
    "HTML and CSS are used to structure and style web pages.",
    "Artificial Intelligence enables machines to perform intelligent tasks.",
    "Node.js allows JavaScript to run outside the browser.",
    "NumPy is a Python library for numerical computing."
]


# --------------------------------
# STEP 2: Generate embeddings
# --------------------------------

def get_embedding(text):

    response = client.models.embed_content(
        model=MODEL,
        contents=text
    )

    return response.embeddings[0].values


# --------------------------------
# STEP 3: Convert documents to vectors
# --------------------------------

print("Generating document embeddings...")

document_embeddings = []

for document in documents:

    embedding = get_embedding(document)

    document_embeddings.append(embedding)

document_embeddings = np.array(document_embeddings)

print("All document embeddings generated!")
print("Document vectors shape:", document_embeddings.shape)


# --------------------------------
# STEP 4: Cosine similarity
# --------------------------------

def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


# --------------------------------
# STEP 5: Semantic search function
# --------------------------------

def semantic_search(query, top_k=3):

    print("\nSearching:", query)

    # Generate query vector
    query_embedding = get_embedding(query)

    # Calculate similarity with every document
    scores = []

    for index, document_embedding in enumerate(document_embeddings):

        score = cosine_similarity(
            query_embedding,
            document_embedding
        )

        scores.append((index, score))

    # Sort highest similarity first
    scores.sort(key=lambda item: item[1], reverse=True)

    # Display top results
    print("\n========== SEARCH RESULTS ==========")

    for rank, (index, score) in enumerate(scores[:top_k], start=1):

        print(f"\nRank: {rank}")
        print(f"Similarity: {score:.4f}")
        print(f"Document: {documents[index]}")


# --------------------------------
# STEP 6: User interaction
# --------------------------------

while True:

    query = input("\nEnter your search query (or exit): ").strip()

    if query.lower() == "exit":
        print("Search engine stopped.")
        break

    if not query:
        print("Please enter a search query.")
        continue

    semantic_search(query)

# Close Gemini client
client.close()
