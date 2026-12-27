"""
rag/retriever.py: Glue: build(), search(), hybrid_search(), search_with_reranking(), search_by_mode().
Run: python -m rag.retriever
"""

import time

from data.loader import load_text
from rag.chunker import STRATEGIES, chunk_text
from rag.embedder import Embedder
from rag.hybrid import BM25Index, rrf_fuse
from rag.vectorstore import VectorStore

# The three retrieval modes, by the names shown in the app.
SEARCH_MODES = ["Vector", "Hybrid", "Vector + Re-ranking"]


class Retriever:
    def __init__(self):
        self.text = load_text()
        self.embedder = Embedder()
        self.store = VectorStore()
        # Chunks kept in memory per strategy. Re-chunking is fast
        # (well under a second), and later we need the full chunk list for
        # BM25 and the "Browse Chunks" tab anyway.
        self.chunks = {}
        self.bm25 = {}          # strategy -> BM25Index, built on first hybrid search
        self.reranker = None    # loaded only when first needed, see get_reranker()

    def build(self, strategy, force=False):
        """
        Make sure a strategy's chunks exist in memory AND in ChromaDB.
        Embedding is the slow part, so it is skipped if the collection is
        already on disk with the right number of chunks.
        """
        chunks = chunk_text(self.text, strategy)
        self.chunks[strategy] = chunks

        already_built = (
            self.store.has_collection(strategy)
            and self.store.count(strategy) == len(chunks)  # guards against stale data
        )
        if already_built and not force:
            return chunks

        print(f"Embedding {len(chunks)} chunks for '{strategy}'...")
        vectors = self.embedder.embed([c["embed_text"] for c in chunks])
        self.store.add_chunks(strategy, chunks, vectors)
        return chunks

    def build_all(self):
        for strategy in STRATEGIES:
            self.build(strategy)

    def ensure_built(self, strategy):
        """Build a strategy only if this Retriever hasn't loaded it yet."""
        if strategy not in self.chunks:
            self.build(strategy)

    def search(self, query, strategy="fixed_512", top_k=5):
        """Plain vector search. Each hit gets a 'latency' (seconds) for display."""
        self.ensure_built(strategy)
        start = time.perf_counter()
        hits = self.store.query(strategy, self.embedder.embed_query(query), top_k=top_k)
        latency = time.perf_counter() - start
        for h in hits:
            h["latency"] = latency
        return hits

    def hybrid_search(self, query, strategy="fixed_512", top_k=5, candidates=20):
        """
        Vector top-20 + BM25 top-20, merged with Reciprocal Rank Fusion.
        Taking 20 from each (not 5) gives RRF a chance to promote a chunk
        that both methods rank as "pretty good" even if neither ranks it first.
        """
        self.ensure_built(strategy)
        if strategy not in self.bm25:
            self.bm25[strategy] = BM25Index(self.chunks[strategy])

        start = time.perf_counter()
        vector_hits = self.store.query(strategy, self.embedder.embed_query(query), top_k=candidates)
        bm25_hits = self.bm25[strategy].search(query, top_k=candidates)
        hits = rrf_fuse([vector_hits, bm25_hits], top_k=top_k)
        latency = time.perf_counter() - start
        for h in hits:
            h["latency"] = latency
        return hits

    def get_reranker(self):
        """
        Load the cross-encoder only the first time it's needed ("lazy loading").
        That way, people who never use re-ranking don't pay for the extra
        model download and memory.
        """
        if self.reranker is None:
            from rag.reranker import Reranker  # imported here for the same reason
            self.reranker = Reranker()
        return self.reranker

    def search_with_reranking(self, query, strategy="fixed_512", top_k=5, candidates=20):
        """Vector search for 20 candidates, then the cross-encoder keeps the best top_k."""
        self.ensure_built(strategy)
        reranker = self.get_reranker()  # load before timing, so latency is per-query only
        start = time.perf_counter()
        candidates_hits = self.store.query(strategy, self.embedder.embed_query(query), top_k=candidates)
        hits = reranker.rerank(query, candidates_hits, top_k=top_k)
        latency = time.perf_counter() - start
        for h in hits:
            h["latency"] = latency
        return hits

    def search_by_mode(self, query, mode, strategy="fixed_512", top_k=5):
        """
        Run one of the 3 search modes, chosen by its name:
        "Vector", "Hybrid" or "Vector + Re-ranking" (the names shown in the app).
        """
        if mode == "Vector":
            return self.search(query, strategy, top_k=top_k)
        elif mode == "Hybrid":
            return self.hybrid_search(query, strategy, top_k=top_k)
        elif mode == "Vector + Re-ranking":
            return self.search_with_reranking(query, strategy, top_k=top_k)
        else:
            raise ValueError(f"Unknown search mode: {mode}")


if __name__ == "__main__":
    r = Retriever()
    r.build_all()
    for s in STRATEGIES:
        print(f"{s:<11} {r.store.count(s):>5} chunks in ChromaDB")

    question = "How much added sugar is recommended per day?"
    print(f"\nQ: {question}  (strategy: fixed_512)")
    for mode in SEARCH_MODES:
        print(f"-- {mode}")
        for h in r.search_by_mode(question, mode, "fixed_512"):
            print(f"  {h['score']:7.3f} [{h['label']}] {h['text'][:80]!r}")
