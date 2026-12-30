
# import numpy as np

# vector_a = np.array([1, 2, 3])
# vector_b = np.array([2, 4, 6])
# vector_c = np.array([-1, -2, -3])

# def cosine_similarity(a, b):

#     dot_product = np.dot(a, b)

#     magnitude_a = np.linalg.norm(a)
#     magnitude_b = np.linalg.norm(b)

#     similarity = dot_product / (magnitude_a * magnitude_b)

#     return similarity

# print("A and B Similarity:",
#       cosine_similarity(vector_a, vector_b))

# print("A and C Similarity:",
#       cosine_similarity(vector_a, vector_c))



# import os
# from google import genai
# from dotenv import load_dotenv
# import numpy as np

# load_dotenv()

# client = genai.Client(
#     api_key=os.getenv("GEMINI_API_KEY")
# )

# # Function to generate real embedding
# def get_embedding(text):

#     response = client.models.embed_content(
#         model="gemini-embedding-001",
#         contents=text
#     )

#     return response.embeddings[0].values


# # Our sample sentences
# text1 = "I love learning Python programming."
# text2 = "Python is a very interesting programming language."
# text3 = "I want to buy a new car."

# # Generate embeddings
# embedding1 = get_embedding(text1)
# embedding2 = get_embedding(text2)
# embedding3 = get_embedding(text3)

# # Calculate cosine similarity
# def cosine_similarity(a, b):

#     return np.dot(a, b) / (
#         np.linalg.norm(a) * np.linalg.norm(b)
#     )


# print("Embedding dimensions:", len(embedding1))

# print("\nSimilarity between text 1 and text 2:")
# print(cosine_similarity(embedding1, embedding2))

# print("\nSimilarity between text 1 and text 3:")
# print(cosine_similarity(embedding1, embedding3))

# # Close client
# client.close()



import os
import numpy as np
from dotenv import load_dotenv
from google import genai

# Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY .env file mein nahi mili!")

client = genai.Client(api_key=api_key)

# Generate embeddings
def get_embedding(text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return response.embeddings[0].values


# Calculate cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


# Three new sentences
# sentences = [
#     "Python is a popular programming language.",
#     "JavaScript is used for frontend and backend development.",
#     "Artificial Intelligence helps machines perform intelligent tasks."
# ]

sentences = [
    "Python is a popular programming language.",
    "Python is widely used for software development.",
    "I enjoy writing code in Python.",
    "The weather is very pleasant today.",
    "I want to learn machine learning."
]

# Generate embeddings
embeddings = []

for sentence in sentences:
    embedding = get_embedding(sentence)
    embeddings.append(embedding)

    print("\nSentence:", sentence)
    print("Embedding dimensions:", len(embedding))


# Compare similarity scores
print("\n========== SIMILARITY SCORES ==========")

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = cosine_similarity(
            embeddings[i],
            embeddings[j]
        )

        print(f"\nSentence {i+1} vs Sentence {j+1}")
        print("Similarity Score:", round(float(score), 4))

client.close()
