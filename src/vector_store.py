
import faiss
import numpy as np
import json
import os

# 1. Load embeddings
embeddings = np.load("data/embeddings.npy")

print("Embeddings loaded:", embeddings.shape)

# 2. Convert embeddings to float32
embeddings = embeddings.astype("float32")

# 3. Get embedding dimensions
dimension = embeddings.shape[1]

# 4. Create FAISS index
index = faiss.IndexFlatIP(dimension)

# 5. Add embeddings to the index
index.add(embeddings)

print("\nFAISS index created successfully!")
print("Number of vectors:", index.ntotal)

# 6. Save FAISS index
faiss.write_index(index, "data/faiss_index.bin")

print("FAISS index saved successfully!")
