"""
rag/vectorstore.py: Store and search chunk vectors in ChromaDB (cosine, one collection per strategy).
Run: python -m rag.vectorstore
"""

import os

import chromadb

# chroma_db/ lives in the project root (one level above this rag/ folder).
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db")


class VectorStore:
    def __init__(self, db_path=DB_PATH):
        self.client = chromadb.PersistentClient(path=db_path)

    def _collection_name(self, strategy):
        return f"chunks_{strategy}"

    def has_collection(self, strategy):
        """True if this strategy was already embedded and saved."""
        names = [c.name for c in self.client.list_collections()]
        return self._collection_name(strategy) in names

    def add_chunks(self, strategy, chunks, vectors):
        """(Re)create the collection for a strategy and store all chunks."""
        name = self._collection_name(strategy)
        # Delete old data first so rebuilding never leaves duplicate chunks.
        if self.has_collection(strategy):
            self.client.delete_collection(name)
        collection = self.client.create_collection(name, metadata={"hnsw:space": "cosine"})

        # Chroma metadata values can't be None, so store missing pages as -1.
        metadatas = []
        for c in chunks:
            page = c["page"]
            if page is None:
                page = -1
            metadatas.append({
                "source": c["source"],
                "page": page,
                "label": c["label"],
                "text": c["text"],  # clean text for the LLM
            })

        # Chroma limits how many items one add() call may contain,
        # so insert in batches.
        batch = 1000
        for i in range(0, len(chunks), batch):
            collection.add(
                ids=[c["id"] for c in chunks[i:i + batch]],
                embeddings=vectors[i:i + batch],
                documents=[c["embed_text"] for c in chunks[i:i + batch]],  # what was embedded
                metadatas=metadatas[i:i + batch],
            )

    def query(self, strategy, query_vector, top_k=5):
        """Return the top_k most similar chunks as a list of dicts with a 'score'."""
        collection = self.client.get_collection(self._collection_name(strategy))
        result = collection.query(query_embeddings=[query_vector], n_results=top_k)

        # Chroma returns lists-of-lists (one inner list per query). We sent
        # one query, so we take element [0] of each.
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        hits = []
        for i in range(len(ids)):
            meta = metadatas[i]
            page = meta["page"]
            if page == -1:  # -1 was our stand-in for "no page" (see add_chunks)
                page = None
            hits.append({
                "id": ids[i],
                "text": meta["text"],
                "embed_text": documents[i],
                "source": meta["source"],
                "page": page,
                "label": meta["label"],
                # Cosine distance = 1 - cosine similarity, so we convert back:
                # higher score = more similar, which is easier to read.
                "score": 1 - distances[i],
            })
        return hits

    def count(self, strategy):
        return self.client.get_collection(self._collection_name(strategy)).count()


if __name__ == "__main__":
    # Small self-test using a throwaway collection.
    from rag.embedder import Embedder

    emb = Embedder()
    store = VectorStore()
    toy = [
        {"id": "t0", "text": "Adults need about 0.8 g of protein per kg of body weight.",
         "embed_text": "Adults need about 0.8 g of protein per kg of body weight.",
         "source": "Test", "page": None, "label": "Test"},
        {"id": "t1", "text": "Whole grains contain fiber, which supports digestion.",
         "embed_text": "Whole grains contain fiber, which supports digestion.",
         "source": "Test", "page": 3, "label": "Test - Page 3"},
    ]
    store.add_chunks("selftest", toy, emb.embed([c["embed_text"] for c in toy]))
    for hit in store.query("selftest", emb.embed_query("how much protein do I need"), top_k=2):
        print(f"{hit['score']:.3f}  {hit['text']}")
    store.client.delete_collection("chunks_selftest")
