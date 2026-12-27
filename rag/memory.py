"""
rag/memory.py: Remember recent turns and rewrite follow-up questions as standalone ones.
Run: python -m rag.memory
"""

from rag.generator import MODEL, REASONING, get_client

MAX_TURNS = 3

CONDENSE_PROMPT = """Here is a conversation between a user and a nutrition assistant,
followed by the user's new question.

{history}

New question: {question}

If the new question depends on the conversation (e.g. uses "it", "that", "those", or is
a short follow-up like "what about for kids?"), rewrite it as a complete standalone
question. If it is already standalone, return it unchanged.
Reply with ONLY the question."""


class ConversationMemory:
    def __init__(self, max_turns=MAX_TURNS):
        self.max_turns = max_turns
        self.turns = []  # list of {"question": ..., "answer": ...}

    def add_turn(self, question, answer):
        self.turns.append({"question": question, "answer": answer})
        self.turns = self.turns[-self.max_turns:]  # keep only the newest turns

    def clear(self):
        self.turns = []

    def last_question(self):
        return self.turns[-1]["question"] if self.turns else None

    def _history_text(self):
        # Truncate long answers: the rewrite only needs the gist of each turn.
        return "\n".join(f"User: {t['question']}\nAssistant: {t['answer'][:400]}" for t in self.turns)

    def make_standalone(self, question):
        """Rewrite a follow-up into a standalone question (no-op on the first turn)."""
        if not self.turns:
            return question  # nothing to refer back to, so skip the LLM call
        try:
            response = get_client().chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": CONDENSE_PROMPT.format(
                    history=self._history_text(), question=question)}],
                temperature=0,
                max_tokens=400,
                **REASONING,
            )
            standalone = response.choices[0].message.content.strip().strip('"')
            return standalone or question
        except Exception as e:
            print(f"Follow-up rewrite failed ({e}); using original question.")
            return question


if __name__ == "__main__":
    memory = ConversationMemory()
    memory.add_turn("How much calcium do adults need?",
                    "Adults need about 1,000 mg of calcium per day [USDA Guidelines - Page 140].")
    for q in ["What foods have that much?", "What about for teenagers?", "Is coffee healthy?"]:
        print(f"{q!r}\n  -> {memory.make_standalone(q)!r}")
