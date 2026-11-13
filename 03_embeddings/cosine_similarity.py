import numpy as np

A = np.array([1, 0])
B = np.array([0, 1])

dot_product = np.dot(A, B)

magnitude_A = np.linalg.norm(A)
magnitude_B = np.linalg.norm(B)

cosine_similarity = dot_product / (magnitude_A * magnitude_B)

print("Dot product:", dot_product)
print("Magnitude A:", magnitude_A)
print("Magnitude B:", magnitude_B)
print("Cosine similarity:", cosine_similarity)