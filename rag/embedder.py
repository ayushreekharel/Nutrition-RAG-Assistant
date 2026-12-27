"""
rag/embedder.py: Turn text into vectors with all-MiniLM-L6-v2.
Run: python -m rag.embedder
"""

from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name=MODEL_NAME):
        # Loading the model takes a few seconds, so we do it once here
        # and reuse the same object for every call.
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        """
        Embed a list of strings. Returns a list of lists of floats.

        normalize_embeddings=True scales every vector to length 1. Then
        cosine similarity is just a dot product, and scores from different
        queries are on the same 0-1-ish scale.
        """
        vectors = self.model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,  # progress bar only for big jobs
        )
        # ChromaDB wants plain Python lists, not numpy arrays.
        return vectors.tolist()

    def embed_query(self, query):
        """Embed one string (a user's question)."""
        return self.embed([query])[0]


if __name__ == "__main__":
    emb = Embedder()
    a, b, c = emb.embed([
        "How much protein should I eat?",
        "Daily protein intake recommendations",
        "The weather is sunny today",
    ])

    def dot(x, y):
        """Dot product. Because the vectors are normalised, this IS the cosine similarity."""
        return sum(i * j for i, j in zip(x, y))

    print(f"Vector length: {len(a)}")
    print(f"similar sentences:   {dot(a, b):.3f}   (should be high)")
    print(f"unrelated sentences: {dot(a, c):.3f}   (should be low)")
