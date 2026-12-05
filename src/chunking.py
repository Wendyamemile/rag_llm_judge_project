
import json
import os

# Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Load documents
with open("data/documents.json", "r", encoding="utf-8") as file:
    documents = json.load(file)

all_chunks = []

# Process each document
for document in documents:

    title = document["title"]
    text = document["text"]

    # Split text into words
    words = text.split()

    start = 0
    chunk_number = 1

    while start < len(words):

        end = start + CHUNK_SIZE

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunk = {
            "chunk_id": f"{title}_{chunk_number}",
            "document_title": title,
            "text": chunk_text,
            "word_count": len(chunk_words)
        }

        all_chunks.append(chunk)

        chunk_number += 1

        # Move forward with overlap
        start += CHUNK_SIZE - CHUNK_OVERLAP

# Save chunks
os.makedirs("data", exist_ok=True)

with open("data/chunks.json", "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, ensure_ascii=False, indent=4)

print("Chunking completed successfully!")
print("Total documents:", len(documents))
print("Total chunks:", len(all_chunks))

print("\nFirst chunk preview:")
print(all_chunks[0]["text"][:500])
