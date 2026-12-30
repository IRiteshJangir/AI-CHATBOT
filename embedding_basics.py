
import numpy as np

vector_a = np.array([1, 2, 3])
vector_b = np.array([2, 4, 6])
vector_c = np.array([-1, -2, -3])

def cosine_similarity(a, b):

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    similarity = dot_product / (magnitude_a * magnitude_b)

    return similarity

print("A and B Similarity:",
      cosine_similarity(vector_a, vector_b))

print("A and C Similarity:",
      cosine_similarity(vector_a, vector_c))
