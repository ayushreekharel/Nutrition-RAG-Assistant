"""
evaluation/ragas_eval.py: RAGAS-style evaluation (4 metrics) with Groq as the judge.
Run: python -m evaluation.ragas_eval
"""

import json
import os
import re
import time

from rag.generator import MODEL, REASONING, Generator, format_context, get_client

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
STRATEGY = "fixed_512"
JUDGE_MODEL = MODEL  # same model as the generator (see rag/generator.py)
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
SHORT_NAMES = {"faithfulness": "F", "answer_relevancy": "AR",
               "context_precision": "CP", "context_recall": "CR"}  # for progress printouts

# Ground truths are paraphrased from statements that really are in the
# source documents (checked against data/nutrition_text.txt).
RAGAS_QUESTIONS = [
    ("What is the recommended limit for added sugars?",
     "Added sugars should be less than 10 percent of calories per day starting at age 2, "
     "and foods and beverages with added sugars should be avoided for those younger than age 2."),
    ("How much sodium should people consume per day?",
     "Sodium should be limited to less than 2,300 milligrams per day, and even less for children younger than age 14."),
    ("What is the recommended limit for saturated fat?",
     "Saturated fat should be less than 10 percent of calories per day starting at age 2."),
    ("How many fruits and vegetables does the WHO recommend per day?",
     "Everyone older than 10 years should eat at least 400 grams of fruits and vegetables per day."),
    ("How much salt does the WHO recommend adults eat per day?",
     "Adults should limit salt intake to less than 5 grams per day (2 grams of sodium per day)."),
    ("What does the WHO recommend about free sugars?",
     "Free sugars should be limited to less than 10% of total energy intake (about 50 g or 12 teaspoons "
     "at 2000 calories per day), and further reducing to below 5% has additional health benefits."),
    ("How much total fat does the WHO recommend for adults?",
     "Total fat should be limited to 30% or less of total daily energy intake, and unsaturated fats are "
     "preferable to saturated fats."),
    ("How much protein do adults need?",
     "Adults should get a minimum of 0.8 grams of protein per kilogram of body weight per day."),
    ("How much alcohol is considered moderate drinking?",
     "If alcohol is consumed, men should limit intake to 2 drinks or less per day and women to 1 drink or less per day."),
    ("How long should infants be exclusively fed human milk?",
     "For about the first 6 months of life, infants should be fed exclusively human milk."),
]

# Each prompt ends by asking for ONLY a number, so the reply is easy to parse.
JUDGE_PROMPTS = {
    "faithfulness": """You are grading an AI answer for faithfulness.
Context:
{context}

Answer:
{answer}

Break the answer into individual factual claims. What fraction of the claims
are directly supported by the context? If the answer says the information was
not found, score 1 only if the context truly lacks it.
Reply with ONLY a number between 0 and 1.""",

    "answer_relevancy": """You are grading whether an answer addresses a question.
Question: {question}

Answer:
{answer}

How completely and directly does the answer address the question?
1 = fully answers it, 0 = irrelevant or a refusal.
Reply with ONLY a number between 0 and 1.""",

    "context_precision": """You are grading search results.
Question: {question}

Retrieved context chunks:
{context}

What fraction of the context chunks contain information useful for answering the question?
Reply with ONLY a number between 0 and 1.""",

    "context_recall": """You are grading search results.
Ground truth answer:
{ground_truth}

Retrieved context:
{context}

What fraction of the facts in the ground truth answer can be found in the retrieved context?
Reply with ONLY a number between 0 and 1.""",
}


class Judge:
    def __init__(self):
        self.client = get_client()

    def score(self, metric, **fields):
        prompt = JUDGE_PROMPTS[metric].format(**fields)
        response = self.client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,   # deterministic grading: same input -> same score
            # We only want a number, but the model's hidden reasoning also
            # uses tokens (see rag/generator.py), so leave room for it.
            max_tokens=300,
            **REASONING,
        )
        return parse_score(response.choices[0].message.content)


def parse_score(text):
    """Pull the first number out of the reply and clamp it to [0, 1]. None if no number."""
    match = re.search(r"\d*\.?\d+", text)
    if not match:
        return None
    return max(0.0, min(1.0, float(match.group())))


def average(values):
    """Mean of the scores, skipping None (judge replies we couldn't parse)."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def run_ragas(retriever, use_reranking, generator=None, judge=None, progress=None):
    """
    Retrieve -> generate -> judge for every question.
    Saves results/ragas_{label}.json and returns the summary dict.
    `progress` is an optional callback(fraction) used by the Streamlit app.
    """
    if use_reranking:
        label, mode = "with_reranking", "Vector + Re-ranking"
    else:
        label, mode = "without_reranking", "Vector"

    # Create the generator / judge only if the caller didn't pass one in
    # (the app passes its cached generator to avoid making a new one).
    if generator is None:
        generator = Generator()
    if judge is None:
        judge = Judge()
    retriever.build(STRATEGY)

    details = []
    for i, (question, ground_truth) in enumerate(RAGAS_QUESTIONS):
        chunks = retriever.search_by_mode(question, mode, STRATEGY, top_k=5)
        answer = generator.generate(question, chunks, temperature=0)["answer"]
        context = format_context(chunks)

        scores = {
            "faithfulness": judge.score("faithfulness", context=context, answer=answer),
            "answer_relevancy": judge.score("answer_relevancy", question=question, answer=answer),
            "context_precision": judge.score("context_precision", question=question, context=context),
            "context_recall": judge.score("context_recall", ground_truth=ground_truth, context=context),
        }
        row = {"question": question, "ground_truth": ground_truth, "answer": answer}
        row.update(scores)  # add the 4 metric scores to the same row
        details.append(row)

        score_text = "  ".join(f"{SHORT_NAMES[m]}={scores[m]}" for m in METRICS)
        print(f"[{label}] {i + 1}/{len(RAGAS_QUESTIONS)} {score_text}")
        if progress is not None:
            progress((i + 1) / len(RAGAS_QUESTIONS))  # e.g. moves the app's progress bar

    summary = {"label": label, "strategy": STRATEGY}
    for m in METRICS:
        summary[m] = average([d[m] for d in details])  # mean over the 10 questions
    summary["details"] = details

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"ragas_{label}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_ragas_results():
    """Return {label: summary} for whichever ragas_*.json files exist."""
    out = {}
    for label in ["without_reranking", "with_reranking"]:
        path = os.path.join(RESULTS_DIR, f"ragas_{label}.json")
        if os.path.exists(path):
            with open(path) as f:
                out[label] = json.load(f)
    return out


if __name__ == "__main__":
    from rag.retriever import Retriever

    retriever = Retriever()
    generator, judge = Generator(), Judge()
    results = {}
    for use_rr in [False, True]:
        r = run_ragas(retriever, use_rr, generator, judge)
        results[r["label"]] = r
        time.sleep(5)  # small pause between runs to stay under Groq's rate limit

    print(f"\n{'metric':<18} {'without':>8} {'with':>8} {'delta':>8}")
    for m in METRICS:
        a, b = results["without_reranking"][m], results["with_reranking"][m]
        print(f"{m:<18} {a:8.2f} {b:8.2f} {b - a:+8.2f}")
