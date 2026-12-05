
import faiss
import numpy as np
import json

from sentence_transformers import SentenceTransformer

# 1. Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Load FAISS index
index = faiss.read_index("data/faiss_index.bin")

# 3. Load chunk metadata
with open("data/chunk_metadata.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)


def retrieve_documents(query, top_k=3):

    # Generate query embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Convert to float32
    query_embedding = query_embedding.astype("float32")

    # Search FAISS
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "chunk_id": chunks[idx]["chunk_id"],
            "document_title": chunks[idx]["document_title"],
            "text": chunks[idx]["text"],
            "similarity_score": float(score)
        })

    return results


# 4. Test retrieval
if __name__ == "__main__":

    question = "How do neural networks work?"

    results = retrieve_documents(question, top_k=3)

    print("\nUser question:", question)

    print("\nRetrieved documents:")

    for i, result in enumerate(results, 1):

        print(f"\nResult {i}")
        print("Document:", result["document_title"])
        print("Chunk ID:", result["chunk_id"])
        print("Similarity:", round(result["similarity_score"], 4))
        print("Text:", result["text"][:500])
        print("-" * 60)
