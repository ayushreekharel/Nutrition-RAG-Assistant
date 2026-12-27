"""
rag/reranker.py: Re-order retrieved chunks with a cross-encoder (ms-marco-MiniLM-L-6-v2).
"""

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name=MODEL_NAME):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, chunks, top_k=5):
        """Score every (query, chunk) pair and return the top_k chunks, best first."""
        if not chunks:
            return []
        # The model reads each (question, chunk text) pair together.
        scores = self.model.predict([(query, c["text"]) for c in chunks])

        hits = []
        for chunk, score in zip(chunks, scores):
            hit = dict(chunk)
            # Keep the original vector score too, so the UI can show both.
            hit["vector_score"] = chunk["score"]
            # Cross-encoder scores are raw logits: higher = more relevant, can be negative.
            hit["score"] = float(score)
            hits.append(hit)

        hits.sort(key=lambda hit: hit["score"], reverse=True)
        return hits[:top_k]
