"""
rag/query_rewriter.py: Expand vague questions ("is rice bad?") into better search queries.
Run: python -m rag.query_rewriter
"""

from rag.generator import MODEL, REASONING, get_client

REWRITE_PROMPT = """Rewrite the user's nutrition question as ONE clear, specific question
that would match passages in official dietary guidelines.
- Keep the original meaning; do not answer it.
- Add 2-4 closely related terms the guidelines would use
  (e.g. "is rice bad?" -> "Is rice healthy? How do refined grains like white rice
  compare with whole grains like brown rice?").
- Plain English, at most 30 words. No search operators (OR/AND), no document names.

Question: {question}
Rewritten question:"""


def rewrite_query(question):
    """Return an expanded search query, or the original question if anything goes wrong."""
    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": REWRITE_PROMPT.format(question=question)}],
            temperature=0,
            max_tokens=400,
            **REASONING,
        )
        # Keep only the first non-empty line, in case the model adds extras.
        lines = [l for l in response.choices[0].message.content.strip().splitlines() if l.strip()]
        rewritten = lines[0].strip().strip('"') if lines else ""
        # Fall back if the model returned nothing useful.
        return rewritten if len(rewritten) > 3 else question
    except Exception as e:
        print(f"Query rewrite failed ({e}); using original question.")
        return question


if __name__ == "__main__":
    for q in ["is rice bad?", "eggs ok?", "how much salt", "What are good sources of protein?"]:
        print(f"{q!r}\n  -> {rewrite_query(q)!r}\n")
