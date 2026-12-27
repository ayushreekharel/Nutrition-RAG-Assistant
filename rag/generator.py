"""
rag/generator.py: Answer a question with Groq using ONLY the retrieved chunks, with citations.
Run: python -m rag.generator
"""

import os

from dotenv import load_dotenv
from groq import Groq

# Reads GROQ_API_KEY from the .env file into the environment.
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

MODEL = "openai/gpt-oss-20b"

# gpt-oss is a "reasoning" model: it thinks before answering. "low" keeps
# that short, so answers stay fast and cheap. NOTE: the hidden reasoning
# tokens count toward max_tokens, so never set max_tokens very small.
REASONING = {"reasoning_effort": "low"}

SYSTEM_PROMPT = """You are a nutrition assistant that answers ONLY from the provided context.

Rules:
1. Use ONLY facts stated in the context. Do not use outside knowledge.
2. If the context answers the question only partly or indirectly, answer with
   what the context does say (e.g. for "is rice bad?", explain what the context
   says about white rice / refined grains vs whole grains).
   Only if the context contains NOTHING relevant, reply exactly:
   "I couldn't find this in the official documents I have access to."
3. After each fact, cite its source in square brackets exactly as labelled,
   e.g. [USDA Guidelines - Page 31] or [WHO Healthy Diet Fact Sheet].
4. Be concise: 2-5 sentences or a short bullet list.
5. Do not give personal medical advice."""


def get_client():
    """Create a Groq client, or raise a clear error if the key is missing."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file in the project root.")
    # max_retries: the free Groq tier has a tokens-per-minute limit. The SDK
    # automatically waits and retries when it gets a "429 rate limit" reply,
    # so evaluation runs with many calls finish instead of crashing.
    return Groq(api_key=key, max_retries=8)


def format_context(chunks):
    """
    Turn chunks into one text block. Each chunk is preceded by its source
    label so the model can copy that label into its citations.
    """
    return "\n\n".join(f"[{c['label']}]\n{c['text']}" for c in chunks)


def format_sources(chunks):
    """Unique list of sources, in retrieval order, for the 'Sources' footer."""
    seen = []
    for c in chunks:
        if c["label"] not in seen:
            seen.append(c["label"])
    return seen


class Generator:
    def __init__(self, model=MODEL):
        self.client = get_client()
        self.model = model

    def generate(self, question, chunks, temperature=0.1):
        """
        Returns {"answer": str, "sources": [labels]}.
        Low temperature = less creative, more literal answers, which is
        what we want for factual, grounded Q&A.
        """
        user_msg = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            max_tokens=1000,
            **REASONING,
        )
        return {
            "answer": response.choices[0].message.content.strip(),
            "sources": format_sources(chunks),
        }


if __name__ == "__main__":
    from rag.retriever import Retriever

    q = "How much added sugar is recommended per day?"
    hits = Retriever().search(q, "fixed_512", top_k=5)
    result = Generator().generate(q, hits)
    print("Q:", q)
    print("\nA:", result["answer"])
    print("\nSources:", ", ".join(result["sources"]))
