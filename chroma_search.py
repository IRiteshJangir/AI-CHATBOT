
import os
import chromadb
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini client
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file!")

client = genai.Client(api_key=api_key)

MODEL = "gemini-embedding-001"


# STEP 1: Create persistent ChromaDB client

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)


# STEP 2: Create or access collection

# Use a separate collection for Gemini embeddings.
# Do not mix OpenAI and Gemini embeddings.

collection = chroma_client.get_or_create_collection(
    name="ai_learning_documents_gemini",
    metadata={"hnsw:space": "cosine"}
)


# STEP 3: Generate embeddings using Gemini

def get_embedding(text):

    response = client.models.embed_content(
        model=MODEL,
        contents=text
    )

    return response.embeddings[0].values


# STEP 4: Add documents

documents = [
    "Python is a popular programming language used in AI.",
    "JavaScript is used for frontend and backend development.",
    "React is a JavaScript library for building user interfaces.",
    "FastAPI is a Python framework for building APIs.",
    "Machine learning helps computers learn from data.",
    "MongoDB is a NoSQL database.",
    "Artificial Intelligence enables machines to perform intelligent tasks.",
    "Node.js allows JavaScript to run outside the browser.",
    "NumPy is used for numerical computing in Python.",
    "LangChain helps developers build LLM applications."
]


def add_documents():

    existing_ids = set(
        collection.get()["ids"]
    )

    new_documents = []
    new_embeddings = []
    new_ids = []

    for index, document in enumerate(documents):

        doc_id = f"doc_{index}"

        if doc_id in existing_ids:
            continue

        embedding = get_embedding(document)

        new_documents.append(document)
        new_embeddings.append(embedding)
        new_ids.append(doc_id)

    if new_ids:

        collection.add(
            ids=new_ids,
            documents=new_documents,
            embeddings=new_embeddings
        )

        print("Documents added successfully!")

    else:
        print("Documents already exist!")


# STEP 5: Semantic search

def search_documents(query):

    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    print("\n========== SEARCH RESULTS ==========")

    for index, document in enumerate(results["documents"][0]):

        distance = results["distances"][0][index]

        print(f"\nRank: {index + 1}")
        print("Document:", document)
        print("Cosine Distance:", round(distance, 4))


# STEP 6: Program execution

if __name__ == "__main__":

    try:
        add_documents()

        print("\nTotal documents:", collection.count())

        while True:

            query = input("\nEnter query (or exit): ").strip()

            if query.lower() == "exit":
                print("Search stopped!")
                break

            if not query:
                print("Please enter a query.")
                continue

            search_documents(query)

    finally:
        client.close()
