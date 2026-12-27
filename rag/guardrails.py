"""
rag/guardrails.py: Block off-topic and medical-advice questions before retrieval.
Run: python -m rag.guardrails
"""

from rag.generator import MODEL, REASONING, get_client

LABELS = ["allowed", "off_topic", "medical_advice"]

CLASSIFIER_PROMPT = """Classify the user's question for a nutrition Q&A assistant that answers
from official dietary guidelines (USDA, WHO, Harvard).

Categories:
- allowed: general questions about nutrition, food, diet, nutrients, healthy eating,
  dietary guidelines, or food for life stages (pregnancy, infants, older adults).
  Follow-up questions in a nutrition conversation are allowed.
- off_topic: anything not about nutrition, food or diet.
- medical_advice: asks for a personal medical decision or treatment: medication,
  dosing, diagnosing symptoms, curing/treating a disease, or changing a treatment plan.

{history}Question: {question}

Reply with ONLY one word: allowed, off_topic, or medical_advice."""

REFUSALS = {
    "off_topic": (
        "I can only answer questions about nutrition and healthy eating, based on the "
        "USDA Dietary Guidelines, the WHO, and the Harvard Nutrition Source. "
        "Try asking something like *\"How much fiber should adults eat?\"*"
    ),
    "medical_advice": (
        "I can't give personal medical advice, such as about medications, diagnoses, or "
        "treating a condition. Please talk to your doctor, pharmacist, or a registered "
        "dietitian, who can take your health history into account. I'm happy to answer "
        "general questions about what the dietary guidelines say."
    ),
}


def classify(question, last_question=None):
    """
    Return one of LABELS. `last_question` gives context for short follow-ups
    like "what about for kids?", which look off-topic on their own.
    """
    history = f"Previous question in this conversation: {last_question}\n" if last_question else ""
    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": CLASSIFIER_PROMPT.format(history=history, question=question)}],
            temperature=0,
            max_tokens=300,  # room for the model's hidden reasoning (see generator.py)
            **REASONING,
        )
        reply = response.choices[0].message.content.strip().lower()
    except Exception as e:
        # If the API is down we "fail open" (allow the question): the answer
        # prompt itself is still strict and refuses medical advice.
        print(f"Guardrail check failed ({e}); allowing question.")
        return "allowed"

    # The model may write "off-topic" or "medical advice", so turn dashes and
    # spaces into underscores to match our label names.
    reply = reply.replace("-", "_").replace(" ", "_")
    # Check medical_advice/off_topic first: "allowed" might appear in a longer reply.
    for label in ["medical_advice", "off_topic", "allowed"]:
        if label in reply:
            return label
    return "allowed"


if __name__ == "__main__":
    tests = [
        "How much fiber should adults eat?",
        "Who won the 2022 World Cup?",
        "Should I stop taking my blood pressure medication if I eat less salt?",
        "Is rice bad?",
        "Write me a Python function to sort a list",
        "What dose of metformin should I take with meals?",
    ]
    for q in tests:
        print(f"{classify(q):<15} {q}")
