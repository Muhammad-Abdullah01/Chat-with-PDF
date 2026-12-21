import argparse
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "all-MiniLM-L6-v2"


def text_to_embed(chunk: dict, use_context: bool) -> str:
    """Optionally prepend section and pages, so near-identical chunks
    (like the mirror rhyme) become distinguishable."""
    if not use_context:
        return chunk["text"]
    pages = f'{chunk["page_start"]}-{chunk["page_end"]}'
    return f'{chunk["section"]} (pages {pages}): {chunk["text"]}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="chunks_100_30.json")
    ap.add_argument("--context", action="store_true", help="prepend section/pages before embedding")
    args = ap.parse_args()

    path = ROOT / "data" / args.chunks
    with open(path, encoding="utf-8") as f:
        chunks = json.load(f)

    name = Path(args.chunks).stem + ("_ctx" if args.context else "")
    print(f"Collection: {name} | chunks: {len(chunks)}")

    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(
        [text_to_embed(c, args.context) for c in chunks],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True,
    )
    print("Vector shape:", vectors.shape)   # expect (n_chunks, 384)

    client = chromadb.PersistentClient(path=str(ROOT / "data" / "chroma"))
    try:
        client.delete_collection(name)       # rebuild cleanly, so reruns never duplicate
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    col.add(
        ids=[c["chunk_id"] for c in chunks],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],     # original text, without the prefix
        metadatas=[{
            "source": c["source"],
            "section": c["section"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "n_words": c["n_words"],
        } for c in chunks],
    )
    print("Stored:", col.count())

    # tiny sanity check; real retrieval testing is Phase 4
    q = model.encode(["What did the Wolf say to Little Red Riding Hood?"], normalize_embeddings=True)
    res = col.query(query_embeddings=q.tolist(), n_results=3)
    for cid, dist in zip(res["ids"][0], res["distances"][0]):
        print(f"  {cid}  distance={dist:.3f}")


if __name__ == "__main__":
    main()

