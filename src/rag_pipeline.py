import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import faiss
import json
import torch

from sentence_transformers import SentenceTransformer
from transformers import pipeline
from llm_judge import evaluate_answer

import re

def clean_answer(answer):
    if not answer:
        return ""

    answer = answer.strip()

    # Remove repeated "The answer is:" prefixes
    answer = re.sub(
        r"(?i)(the answer is:\s*)+",
        "",
        answer
    )

    # Remove an exactly repeated second half
    words = answer.split()
    midpoint = len(words) // 2

    if len(words) % 2 == 0:
        first_half = " ".join(words[:midpoint])
        second_half = " ".join(words[midpoint:])

        if first_half.rstrip(".") == second_half.rstrip("."):
            answer = first_half

    return answer.strip()

# ==========================================
# 1. SELECT COMPUTING DEVICE
# ==========================================

device = -1  # Force CPU temporarily

print("Using CPU for language model generation.")


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)


# ==========================================
# 3. LOAD LANGUAGE MODEL
# ==========================================


print("Loading Qwen language model...")

generator = pipeline(
    "text-generation",
    model="Qwen/Qwen3-0.6B",
    device=-1
)

print("Qwen language model loaded successfully!")


# ==========================================
# 4. LOAD FAISS INDEX
# ==========================================

index = faiss.read_index(
    "data/faiss_index.bin"
)


# ==========================================
# 5. LOAD CHUNK METADATA
# ==========================================

with open(
    "data/chunk_metadata.json",
    "r",
    encoding="utf-8"
) as file:
    chunks = json.load(file)


# ==========================================
# 6. RETRIEVAL FUNCTION
# ==========================================

def retrieve_documents(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype("float32")

    scores, indices = index.search(
        query_embedding,
        top_k
    )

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


# ==========================================
# 7. BUILD RAG PROMPT
# ==========================================


def build_prompt(question, retrieved_chunks):

    context = "\n\n".join(
        [
            f"Source: {chunk['document_title']}\n"
            f"Content: {chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    prompt = f"""
You are a precise question-answering assistant.

Your task is to answer the question using only the provided context.

STRICT RULES:
1. Provide exactly ONE answer.
2. Do not repeat any sentence or paragraph.
3. Do not write "The answer is:".
4. Do not generate multiple versions of the answer.
5. Do not repeat the question.
6. Use clear, complete sentences.
7. Do not invent facts or use outside knowledge.
8. If the context is insufficient, say so clearly.
9. Stop immediately after completing your answer.

CONTEXT:
{context}

QUESTION:
{question}

Write one concise, complete answer:

"""

    return prompt



# ==========================================
# 8. GENERATE ANSWER
# ==========================================


def generate_answer(question):

    # 1. Retrieve relevant documents
    retrieved_chunks = retrieve_documents(
        question,
        top_k=3
    )

    if not retrieved_chunks:
        return {
            "question": question,
            "retrieved_chunks": [],
            "answer": "No relevant information was retrieved.",
            "evaluation": None
        }

    # 2. Build context
    prompt = build_prompt(
        question,
        retrieved_chunks
    )

    context = "\n\n".join(
        [
            f"Source: {chunk['document_title']}\n"
            f"Content: {chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    # 3. Generate answer
    response = generator(
        prompt,
        max_new_tokens=150,
        do_sample=False,
        repetition_penalty=1.15,
        no_repeat_ngram_size=4,
        return_full_text=False
    )

    answer = clean_answer(
    response[0]["generated_text"]
    )

    # 4. Evaluate generated answer
    evaluation = evaluate_answer(
        question=question,
        context=context,
        answer=answer
    )

    # 5. Return complete result
    return {
        "question": question,
        "retrieved_chunks": retrieved_chunks,
        "answer": answer,
        "evaluation": evaluation
    }



# ==========================================
# 9. TEST RAG PIPELINE
# ==========================================


if __name__ == "__main__":

    question = "What is deep learning?"

    result = generate_answer(question)

    print("\n" + "=" * 60)
    print("RAG SYSTEM RESULTS")
    print("=" * 60)

    print("\nQUESTION:")
    print(result["question"])

    print("\nRETRIEVED SOURCES:")

    for chunk in result["retrieved_chunks"]:
        print("-", chunk["document_title"])
        print(
            "Similarity:",
            round(chunk["similarity_score"], 4)
        )

    print("\nGENERATED ANSWER:")
    print(result["answer"])

    print("\nLLM JUDGE EVALUATION:")

    print(result["evaluation"])

    print("\n" + "=" * 60)
