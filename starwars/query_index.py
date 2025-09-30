import argparse, json, sys
from pathlib import Path

def _imports():
    global np, faiss, SentenceTransformer
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    return np, faiss, SentenceTransformer

def read_meta(meta_path: Path):
    metas = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    return metas

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=Path("index"))
    ap.add_argument("--model", type=str, default="BAAI/bge-m3")
    ap.add_argument("--query", type=str, required=True)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    np, faiss, SentenceTransformer = _imports()
    idx_path = args.index / "faiss.index"
    meta_path = args.index / "meta.jsonl"
    if not idx_path.exists() or not meta_path.exists():
        print("Index or meta.jsonl not found.")
        sys.exit(1)

    index = faiss.read_index(str(idx_path))
    metas = read_meta(meta_path)
    model = SentenceTransformer(args.model)
    q = model.encode([args.query], normalize_embeddings=True).astype("float32")
    D, I = index.search(q, args.topk)

    print(f"Top-{args.topk} for: {args.query}\n")
    for rank, (score, idx) in enumerate(zip(D[0], I[0]), start=1):
        m = metas[int(idx)]
        print(f"[{rank}] score={float(score):.4f} | {m['title']} (chunk {m['chunk_index']}, chars={m['chars']})")
        print(f"    source: {m['file']}")

if __name__ == "__main__":
    main()
