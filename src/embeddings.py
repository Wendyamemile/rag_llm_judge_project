
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load text chunks
with open("data/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks loaded:", len(chunks))

# 2. Load the embedding model
print("\nLoading Sentence Transformer model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# 3. Extract text from chunks
texts = [chunk["text"] for chunk in chunks]

# 4. Generate embeddings
print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
)

# 5. Verify embeddings
print("\nEmbedding generation completed!")

print("Embedding shape:", embeddings.shape)
print("Number of chunks:", len(chunks))
print("Embedding dimension:", embeddings.shape[1])

# 6. Save embeddings
np.save("data/embeddings.npy", embeddings)

# Save corresponding chunk metadata
with open("data/chunk_metadata.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=4)

print("\nEmbeddings saved successfully!")
