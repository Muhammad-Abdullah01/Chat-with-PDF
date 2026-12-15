import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_client = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(ROOT / "data" / "chroma"))
    return _client


def retrieve(question: str, k: int = 3, collection: str = "chunks_100_30", section: str | None = None):
    col = _get_client().get_collection(collection)
    q = _get_model().encode([question], normalize_embeddings=True)
    kwargs = {"query_embeddings": q.tolist(), "n_results": k}
    if section:
        kwargs["where"] = {"section": section}
    res = col.query(**kwargs)

    hits = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                    res["metadatas"][0], res["distances"][0]):
        hits.append({
            "chunk_id": cid,
            "score": round(1 - dist, 3),          # cosine similarity, higher is better
            "page_start": meta["page_start"],
            "page_end": meta["page_end"],
            "section": meta["section"],
            "text": doc,
        })
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--collection", default="chunks_100_30")
    ap.add_argument("--section", default=None)
    args = ap.parse_args()

    for h in retrieve(args.question, args.k, args.collection, args.section):
        print(f"\n[{h['chunk_id']}] score={h['score']}  p.{h['page_start']}-{h['page_end']}")
        print(h["text"][:300] + "...")