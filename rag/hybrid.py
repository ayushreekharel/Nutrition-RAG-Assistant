"""
rag/hybrid.py: BM25 keyword search + Reciprocal Rank Fusion (RRF) to merge it with vector search.
"""

import re

from rank_bm25 import BM25Okapi

RRF_K = 60


def tokenize(text):
    """Lowercase and split into words/numbers. BM25 needs a list of tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, chunks):
        self.chunks = chunks
        # Index embed_text, so the enriched strategy's prefix can help BM25 too.
        self.bm25 = BM25Okapi([tokenize(c["embed_text"]) for c in chunks])

    def search(self, query, top_k=20):
        """Return the top_k chunks with the highest BM25 score, best first."""
        scores = self.bm25.get_scores(tokenize(query))  # one score per chunk

        hits = []
        for chunk, score in zip(self.chunks, scores):
            hit = dict(chunk)             # copy, so we don't modify the stored chunk
            hit["score"] = float(score)
            hits.append(hit)

        # Sort by score, highest first, and keep the top_k.
        hits.sort(key=lambda hit: hit["score"], reverse=True)
        return hits[:top_k]


def rrf_fuse(result_lists, top_k=5, k=RRF_K):
    """
    Merge several ranked lists of chunk dicts with RRF.
    Returns the top_k chunks with score = RRF score.
    """
    rrf_scores = {}  # chunk id -> RRF score so far
    chunk_by_id = {}  # chunk id -> chunk dict

    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):  # ranks start at 1
            chunk_id = chunk["id"]
            if chunk_id not in rrf_scores:
                rrf_scores[chunk_id] = 0.0
                chunk_by_id[chunk_id] = chunk
            rrf_scores[chunk_id] += 1 / (k + rank)

    fused = []
    for chunk_id, score in rrf_scores.items():
        hit = dict(chunk_by_id[chunk_id])
        hit["score"] = score
        fused.append(hit)

    fused.sort(key=lambda hit: hit["score"], reverse=True)
    return fused[:top_k]
