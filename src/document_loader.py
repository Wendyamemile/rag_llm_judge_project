
import wikipediaapi
import os
import json

# Get the main project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Create data folder if it doesn't exist
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Initialize Wikipedia API
wiki = wikipediaapi.Wikipedia(
    user_agent="RAGProject/1.0 (educational project)",
    language="en"
)

# Select 15 topics
topics = [
    "Artificial intelligence",
    "Machine learning",
    "Deep learning",
    "Natural language processing",
    "Neural network",
    "Computer vision",
    "Supervised learning",
    "Unsupervised learning",
    "Reinforcement learning",
    "Data mining",
    "Big data",
    "Robotics",
    "Generative artificial intelligence",
    "Large language model",
    "Information retrieval"
]

documents = []

# Download Wikipedia articles
for topic in topics:

    page = wiki.page(topic)

    if page.exists():

        document = {
            "title": page.title,
            "text": page.text
        }

        documents.append(document)

        print(f"Downloaded: {page.title}")

    else:
        print(f"Article not found: {topic}")

# Save documents
output_path = os.path.join(DATA_DIR, "documents.json")

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(documents, file, ensure_ascii=False, indent=4)

print("\nTotal documents collected:", len(documents))
print("Documents saved successfully!")
print("Saved location:", output_path)
