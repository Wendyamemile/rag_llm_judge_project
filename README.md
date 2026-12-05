# Mini-RAG Q&A System with LLM-as-a-Judge Evaluation

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG) question-answering system with an automated evaluation framework using Large Language Models (LLMs).

The system retrieves relevant information from a knowledge base using semantic search and FAISS, generates answers using an LLM, and evaluates answer quality using an LLM-as-a-Judge approach.

The goal is to demonstrate how retrieval-based AI systems can generate context-grounded answers and how their performance can be systematically evaluated.

## Objectives

- Build a complete RAG question-answering pipeline.
- Load and process multiple text documents.
- Generate semantic embeddings using Sentence Transformers.
- Implement efficient similarity search using FAISS.
- Generate answers using retrieved context.
- Evaluate generated answers using an LLM-as-a-Judge.
- Measure groundedness, relevance, and accuracy.
- Export evaluation results into a CSV report.

## System Architecture

The project follows this workflow:

1. **Document Loading:** Collect and load knowledge-base documents.
2. **Text Chunking:** Divide documents into smaller overlapping chunks.
3. **Embedding Generation:** Convert text chunks into numerical vectors.
4. **Vector Indexing:** Store embeddings in a FAISS index.
5. **Information Retrieval:** Retrieve the most relevant chunks for a user question.
6. **Answer Generation:** Provide retrieved context to an LLM to generate an answer.
7. **LLM-as-a-Judge:** Evaluate the generated answer against the retrieved context.
8. **Results Analysis:** Calculate evaluation scores and save results to CSV.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| Hugging Face Transformers | LLM integration |
| Qwen3-0.6B | Answer generation and evaluation |
| Pandas / CSV | Results analysis and storage |

## Project Configuration

- Knowledge base: 15 Wikipedia-based topics
- Chunk size: 500 words
- Chunk overlap: 50 words
- Embedding model: all-MiniLM-L6-v2
- Vector database: FAISS
- Similarity search: Inner product
- Retrieved chunks: Top 3
- Evaluation questions: 10

## Evaluation Framework

The project uses an LLM-as-a-Judge approach to evaluate generated answers based on three criteria.

**1. Groundedness**

Measures whether the generated answer is supported by the retrieved context.

**2. Relevance**

Measures whether the answer directly addresses the user's question.

**3. Accuracy**

Measures whether the answer is factually correct and consistent with the retrieved context.

Each criterion receives a score from 1 to 5.

The overall score is calculated as:

Overall Score = (Groundedness + Relevance + Accuracy) / 3

The evaluation framework also generates explanations for individual scores.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd rag_llm_judge_project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

macOS / Linux:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the RAG system

```bash
python main.py
```

### 6. Run the evaluation

```bash
python evaluate.py
```

## Evaluation Results

The evaluation script tests the RAG system using 10 questions covering fundamental AI and machine learning concepts.

Evaluation metrics include:

- Groundedness Score
- Relevance Score
- Accuracy Score
- Overall Score
- Evaluation Success Rate

Results are automatically saved to:

```text
results/evaluation_results.csv
```

The CSV file contains generated answers, evaluation scores, explanations, and retrieved document sources.

## Key Learning Outcomes

Through this project, I gained practical experience in:

- Building end-to-end RAG pipelines.
- Understanding semantic search and vector databases.
- Working with transformer-based embedding models.
- Implementing FAISS similarity search.
- Integrating open-source LLMs.
- Designing automated LLM evaluation frameworks.
- Analyzing answer quality using quantitative metrics.

## Limitations and Future Improvements

- Expand the knowledge base with more diverse documents.
- Compare different embedding models.
- Experiment with different retrieval strategies.
- Improve answer generation and reduce hallucinations.
- Compare multiple LLM judges.
- Introduce human evaluation to validate automated scores.
- Evaluate retrieval quality separately using metrics such as Recall@K and MRR.

**Evaluation limitation:** The same Qwen3-0.6B model is used for answer generation and judging. This may introduce evaluation bias. Future work will compare independent judge models and human assessments.

## Author

Developed as a hands-on machine learning and AI project to explore Retrieval-Augmented Generation, semantic search, and automated LLM evaluation.

## License

This project is intended for educational and research purposes.
