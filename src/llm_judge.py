
import os
import json
import re

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import pipeline

torch.set_num_threads(1)

print("Loading Qwen judge model...", flush=True)

judge_model = pipeline(
    "text-generation",
    model="Qwen/Qwen3-0.6B",
    device=-1
)

print("Judge model loaded successfully!", flush=True)



def evaluate_answer(question, context, answer):

    judge_prompt = f"""
You are an impartial evaluator of a RAG system.

Evaluate the generated answer using ONLY the retrieved context.

QUESTION:
{question}

CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Score each criterion from 1 to 5.

Groundedness:
5 = All claims are supported by context.
4 = Almost all claims are supported.
3 = Some claims are unsupported.
2 = Most claims are unsupported.
1 = No meaningful support.

Relevance:
5 = Directly answers the question.
4 = Mostly answers the question.
3 = Partially answers the question.
2 = Barely addresses the question.
1 = Does not answer the question.

Accuracy:
5 = Correct and consistent with context.
4 = Mostly correct.
3 = Contains some errors.
2 = Contains major errors.
1 = Completely incorrect.

Return exactly ONE valid JSON object.
Do not use Markdown.
Do not include explanations outside JSON.
Do not generate repeated answers.

Required format:
{{
  "groundedness_score": 5,
  "relevance_score": 5,
  "accuracy_score": 5,
  "reason": "Brief explanation"
}}
"""

    # Disable Qwen3 thinking mode
    tokenizer = judge_model.tokenizer

    messages = [
        {
            "role": "user",
            "content": "/no_think\n" + judge_prompt
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    response = judge_model(
        formatted_prompt,
        max_new_tokens=300,
        do_sample=False,
        return_full_text=False,
        pad_token_id=tokenizer.eos_token_id
    )

    judge_text = response[0]["generated_text"].strip()

    # Extract JSON
    decoder = json.JSONDecoder()
    evaluation = None

    for match in re.finditer(r"\{", judge_text):
        try:
            evaluation, _ = decoder.raw_decode(
                judge_text[match.start():]
            )
            break
        except json.JSONDecodeError:
            continue

    if evaluation is None:
        return {
            "error": "No valid JSON object found",
            "raw_response": judge_text
        }

    # Validate scores
    score_fields = [
        "groundedness_score",
        "relevance_score",
        "accuracy_score"
    ]

    try:
        for field in score_fields:
            value = evaluation[field]

            if type(value) is not int or not 1 <= value <= 5:
                raise ValueError(f"Invalid score: {field}")

        if not isinstance(evaluation["reason"], str):
            raise ValueError("Reason must be a string")

        evaluation["overall_score"] = round(
            sum(evaluation[field] for field in score_fields) / 3,
            2
        )

        return evaluation

    except (KeyError, ValueError) as error:
        return {
            "error": str(error),
            "raw_response": judge_text
        }


