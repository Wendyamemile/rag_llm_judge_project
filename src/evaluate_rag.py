
import csv
import os
import statistics

from rag_pipeline import generate_answer


# ==========================================
# 1. EVALUATION QUESTIONS
# ==========================================

evaluation_questions = [
    "What is artificial intelligence?",
    "What is machine learning?",
    "What is deep learning?",
    "What are artificial neural networks?",
    "What is natural language processing?",
]


# ==========================================
# 2. RUN EVALUATION
# ==========================================

results = []

print("\nSTARTING RAG EVALUATION")
print("=" * 60)

for i, question in enumerate(evaluation_questions, start=1):

    print(f"\nQuestion {i}/{len(evaluation_questions)}")
    print("Question:", question)

    try:
        result = generate_answer(question)

        evaluation = result.get("evaluation") or {}

        if "error" in evaluation:
            print("Judge error:", evaluation["error"])

        row = {
            "question": question,
            "answer": result.get("answer", ""),
            "groundedness_score": evaluation.get(
                "groundedness_score", ""
            ),
            "relevance_score": evaluation.get(
                "relevance_score", ""
            ),
            "accuracy_score": evaluation.get(
                "accuracy_score", ""
            ),
            "overall_score": evaluation.get(
                "overall_score", ""
            ),
            "reason": evaluation.get("reason", ""),
            "retrieved_sources": "; ".join(
                chunk["document_title"]
                for chunk in result.get("retrieved_chunks", [])
            ),
            "evaluation_status": (
                "Success" if "error" not in evaluation
                and all(
                    isinstance(evaluation.get(field), int)
                    and 1 <= evaluation[field] <= 5
                    for field in [
                        "groundedness_score",
                        "relevance_score",
                        "accuracy_score"
                    ]
                )
                else "Failed"
            )
        }

    except Exception as error:

        print("Evaluation error:", error)

        row = {
            "question": question,
            "answer": "",
            "groundedness_score": "",
            "relevance_score": "",
            "accuracy_score": "",
            "overall_score": "",
            "reason": str(error),
            "retrieved_sources": "",
            "evaluation_status": "Failed"
        }

    results.append(row)

    print("Answer:", row["answer"][:250])
    print("Status:", row["evaluation_status"])


# ==========================================
# 3. SAVE RESULTS TO CSV
# ==========================================

os.makedirs("results", exist_ok=True)

output_file = "results/evaluation_results.csv"

fieldnames = [
    "question",
    "answer",
    "groundedness_score",
    "relevance_score",
    "accuracy_score",
    "overall_score",
    "reason",
    "retrieved_sources",
    "evaluation_status"
]

with open(
    output_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# ==========================================
# 4. CALCULATE AVERAGE SCORES
# ==========================================

successful_results = [
    row for row in results
    if row["evaluation_status"] == "Success"
]

failed_results = [
    row for row in results
    if row["evaluation_status"] == "Failed"
]

score_fields = [
    "groundedness_score",
    "relevance_score",
    "accuracy_score",
    "overall_score"
]

print("\n" + "=" * 60)
print("EVALUATION SUMMARY")
print("=" * 60)

for field in score_fields:

    valid_scores = [
        float(row[field])
        for row in successful_results
        if row[field] != ""
    ]

    if valid_scores:
        average = statistics.mean(valid_scores)
        print(f"{field}: {average:.2f}/5")
    else:
        print(f"{field}: No valid scores")

total = len(results)
success_count = len(successful_results)
failed_count = len(failed_results)

success_rate = (
    success_count / total * 100 if total else 0
)

print("\nTotal questions:", total)
print("Successful evaluations:", success_count)
print("Failed evaluations:", failed_count)
print(f"Evaluation success rate: {success_rate:.2f}%")

print("\nResults saved to:", output_file)
print("\nEVALUATION COMPLETED!")
