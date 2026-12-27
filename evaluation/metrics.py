"""
evaluation/metrics.py: Retrieval evaluation: keyword hit rate on 20 test questions.
Run: python -m evaluation.metrics
"""

import json
import os
import time

from rag.chunker import STRATEGIES

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# (question, keyword). Keywords are matched case-insensitively.
# Mix of USDA, WHO and Harvard topics, and of numeric facts and concepts.
TEST_QUESTIONS = [
    ("What is the recommended limit for added sugars?", "10 percent"),
    ("How much sodium should adults eat per day at most?", "2,300"),
    ("Why should I avoid trans fats?", "trans fat"),
    ("Should I choose whole grains or refined grains?", "whole grain"),
    ("What nutrient in whole grains helps digestion?", "fiber"),
    ("How much protein does an adult need per kilogram of body weight?", "0.8"),
    ("What vitamin should women who could become pregnant take?", "folic acid"),
    ("How long should infants be exclusively breastfed?", "breastfe"),
    ("Which nutrients do older adults often not get enough of?", "vitamin b12"),
    ("Is it okay to drink alcohol?", "alcohol"),
    ("What is the Healthy Eating Plate?", "healthy eating plate"),
    ("Which nutrients are Americans not consuming enough of?", "potassium"),
    ("How much salt does the WHO recommend per day?", "5 g"),
    ("Is red meat bad for health?", "red meat"),
    ("Why should I limit sugary drinks like soda?", "sugar-sweetened"),
    ("How much fruit and vegetables should I eat daily according to WHO?", "400 g"),
    ("What are good sources of vitamin D?", "vitamin d"),
    ("Can people who are lactose intolerant still get dairy nutrients?", "lactose"),
    ("How much seafood should adults eat each week?", "seafood"),
    ("Is processed meat linked to cancer?", "processed meat"),
]


def is_hit(hits, keyword):
    return any(keyword.lower() in h["text"].lower() for h in hits)


def run_evaluation(retriever, strategy, mode, label, top_k=5):
    """
    Shared loop for all search modes. `mode` is "Vector", "Hybrid" or
    "Vector + Re-ranking". Saves results/{label}.json and returns the result.
    """
    retriever.build(strategy)
    # Warm-up query: the first call pays one-off setup costs (building the
    # BM25 index, loading the re-ranker) that would unfairly inflate the
    # latency of question #1.
    retriever.search_by_mode("warm up", mode, strategy)

    details = []
    for question, keyword in TEST_QUESTIONS:
        start = time.perf_counter()
        hits = retriever.search_by_mode(question, mode, strategy, top_k=top_k)
        latency_ms = (time.perf_counter() - start) * 1000
        details.append({
            "question": question,
            "keyword": keyword,
            "hit": is_hit(hits, keyword),
            "avg_score": sum(h["score"] for h in hits) / len(hits),
            "latency_ms": latency_ms,
            "top_sources": [h["label"] for h in hits],
        })

    n = len(details)
    result = {
        "label": label,
        "strategy": strategy,
        "hit_rate": sum(d["hit"] for d in details) / n,  # True counts as 1, False as 0
        "avg_score": sum(d["avg_score"] for d in details) / n,
        "avg_latency_ms": sum(d["latency_ms"] for d in details) / n,
        "details": details,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{label}.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def evaluate(retriever, strategy):
    """Vector-only search. Saves results/{strategy}.json."""
    return run_evaluation(retriever, strategy, "Vector", label=strategy)


def evaluate_hybrid(retriever, strategy):
    """Hybrid (vector + BM25 with RRF). Saves results/hybrid_{strategy}.json."""
    return run_evaluation(retriever, strategy, "Hybrid", label=f"hybrid_{strategy}")


def evaluate_reranking(retriever, strategy):
    """Vector + cross-encoder. Saves results/rerank_{strategy}.json."""
    return run_evaluation(retriever, strategy, "Vector + Re-ranking", label=f"rerank_{strategy}")


def load_all_results():
    """
    Load every retrieval result file for the comparison table.
    Skips ragas_*.json: those have a different format (see ragas_eval.py).
    Uses .get() for keys that older/other result files might not have.
    """
    rows = []
    if not os.path.isdir(RESULTS_DIR):
        return rows
    for name in sorted(os.listdir(RESULTS_DIR)):
        if not name.endswith(".json") or name.startswith("ragas_"):
            continue
        with open(os.path.join(RESULTS_DIR, name)) as f:
            r = json.load(f)
        label = r.get("label", name[:-5])
        # The file name prefix tells us which search mode produced it.
        if label.startswith("hybrid_"):
            mode = "Hybrid"
        elif label.startswith("rerank_"):
            mode = "Vector + Re-ranking"
        else:
            mode = "Vector"
        rows.append({
            "strategy": r.get("strategy", label),
            "mode": mode,
            "hit_rate": r.get("hit_rate"),
            "avg_score": r.get("avg_score"),
            "avg_latency_ms": r.get("avg_latency_ms"),
        })
    return rows


def print_result(r):
    misses = [d["keyword"] for d in r["details"] if not d["hit"]]
    print(f"{r['label']:<20} hit rate {r['hit_rate']:.0%}   avg score {r['avg_score']:.3f}   "
          f"latency {r['avg_latency_ms']:.0f} ms   misses: {misses}")


if __name__ == "__main__":
    from rag.retriever import Retriever

    retriever = Retriever()
    print("== Vector search ==")
    for s in STRATEGIES:
        print_result(evaluate(retriever, s))
    print("\n== Hybrid search (vector + BM25, RRF) ==")
    for s in STRATEGIES:
        print_result(evaluate_hybrid(retriever, s))
    print("\n== Vector + re-ranking ==")
    print_result(evaluate_reranking(retriever, "fixed_512"))
