# Nutrition RAG

A question-answering app for nutrition. It answers **only** from official documents and
shows the source and page for every answer.

**Sources:** USDA Dietary Guidelines 2020-2025 (PDF), the WHO Healthy Diet fact sheet,
and the Harvard Nutrition Source (4 pages). About 73,000 words in total.

## How it works

1. **Guardrail:** off-topic or medical-advice questions are politely refused.
2. **Memory:** follow-up questions are rewritten as full questions.
3. **Query rewriting:** vague questions like "is rice bad?" are made more specific.
4. **Retrieval:** the 5 most relevant text chunks are found.
5. **Answer:** an LLM (Groq) answers using only those chunks and cites them.

## Project files

| File | What it does |
|------|--------------|
| `data/loader.py` | Downloads and caches the source text |
| `rag/chunker.py` | Splits text into chunks (5 strategies) |
| `rag/embedder.py` | Turns text into vectors (all-MiniLM-L6-v2) |
| `rag/vectorstore.py` | Stores and searches vectors (ChromaDB) |
| `rag/hybrid.py` | Keyword search (BM25) + merging with vector search |
| `rag/reranker.py` | Re-orders results with a cross-encoder |
| `rag/retriever.py` | Connects the search pieces |
| `rag/generator.py` | Writes the answer with Groq |
| `rag/query_rewriter.py` | Improves vague questions |
| `rag/guardrails.py` | Blocks off-topic and medical-advice questions |
| `rag/memory.py` | Handles follow-up questions |
| `evaluation/metrics.py` | Tests retrieval (keyword hit rate) |
| `evaluation/ragas_eval.py` | Tests answer quality (LLM as judge) |
| `app.py` | Streamlit web app |

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file with your free Groq key from [console.groq.com](https://console.groq.com):

```
GROQ_API_KEY=your_key_here
```

## Run

```bash
streamlit run app.py
```

The first run downloads the documents and builds the search index (a few minutes).

To run the evaluations from the terminal:

```bash
python -m evaluation.metrics
python -m evaluation.ragas_eval
```

## Results

### Retrieval: does the right information appear in the top 5 chunks? (20 questions)

| Chunking strategy | Vector | Hybrid | Vector + Re-ranking |
|-------------------|:------:|:------:|:-------------------:|
| fixed_256  | 90% | 80% | |
| fixed_512  | 90% | 95% | **100%** |
| fixed_1024 | 95% | 95% | |
| recursive  | 95% | 90% | |
| enriched   | 90% | 90% | |

Search time: vector about 40 ms, hybrid about 50 ms, re-ranking about 260 ms.

### Answer quality (10 questions, fixed_512, scored 0 to 1)

| Metric | Without re-ranking | With re-ranking |
|--------|:------------------:|:---------------:|
| Faithfulness (no made-up facts) | 1.00 | 1.00 |
| Answer relevancy | 1.00 | 1.00 |
| Context precision (relevant chunks) | 0.65 | **0.71** |
| Context recall (needed info found) | 1.00 | 0.95 |

### Key findings

- All chunking strategies perform similarly (90-95%).
- Re-ranking finds the right information most reliably (100%) but is about 6 times slower.
- Re-ranking also gives the LLM cleaner context (precision 0.65 → 0.71).
- The LLM judge found no made-up facts in the test answers.

## Notes

- LLM: `openai/gpt-oss-20b` on Groq (change it in `rag/generator.py`).
- The test sets are small (20 and 10 questions), so small differences may be noise.
