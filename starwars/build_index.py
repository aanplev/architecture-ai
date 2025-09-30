import argparse, os, time, json, hashlib, re
from pathlib import Path
from typing import List, Dict, Any, Tuple
from tqdm import tqdm

def _imports():
    global np, faiss, SentenceTransformer
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    return np, faiss, SentenceTransformer

def read_files(root: Path) -> List[Path]:
    files = []
    for ext in ("*.md", "*.txt"):
        files.extend(root.rglob(ext))
    return sorted(files)

def to_words(text: str) -> List[Tuple[str,int,int]]:
    # возвращает список (слово, start_char, end_char)
    out = []
    for m in re.finditer(r"\S+", text, flags=re.UNICODE):
        out.append((m.group(0), m.start(), m.end()))
    return out

def chunk_by_words(text: str, min_w=120, max_w=220, overlap_w=30):
    words = to_words(text)
    n = len(words)
    i = 0
    chunks = []
    while i < n:
        # таргет по верхней границе, но не меньше min_w
        j = min(n, i + max_w)
        if j - i < min_w and j < n:
            j = min(n, i + min_w)
        start_char = words[i][1] if n else 0
        end_char = words[j-1][2] if j > i else start_char
        chunk_text = text[start_char:end_char].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "start_char": start_char,
                "end_char": end_char,
                "start_word": i,
                "end_word": j-1,
                "word_count": j - i
            })
        if j == n:
            break
        # overlap по словам
        i = max(0, j - overlap_w)
    return chunks

def build_meta(file_path: Path, ch: Dict[str,Any], idx_in_file: int) -> Dict[str, Any]:
    h = hashlib.sha1((str(file_path) + "::" + str(idx_in_file)).encode("utf-8")).hexdigest()[:16]
    return {
        "id": h,
        "file": str(file_path),
        "title": file_path.stem,
        "chunk_index": idx_in_file,
        "chars": ch["end_char"] - ch["start_char"],
        "start_char": ch["start_char"],
        "end_char": ch["end_char"],
        "start_word": ch["start_word"],
        "end_word": ch["end_word"],
        "word_count": ch["word_count"]
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", type=Path, default=Path("knowledge_base"))
    ap.add_argument("--out", type=Path, default=Path("index"))
    ap.add_argument("--model", type=str, default="BAAI/bge-m3")
    ap.add_argument("--min_words", type=int, default=120)
    ap.add_argument("--max_words", type=int, default=220)
    ap.add_argument("--overlap_words", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    files = read_files(args.kb)
    if not files:
        print(f"No files in {args.kb}"); return

    texts, metas = [], []
    for fp in files:
        s = fp.read_text(encoding="utf-8", errors="ignore")
        chunks = chunk_by_words(s, args.min_words, args.max_words, args.overlap_words)
        for i, ch in enumerate(chunks):
            texts.append(ch["text"])
            metas.append(build_meta(fp, ch, i))

    print(f"Prepared {len(texts)} chunks (≈{args.min_words}-{args.max_words} слов). Loading model {args.model}...")
    np, faiss, SentenceTransformer = _imports()
    model = SentenceTransformer(args.model)

    embs = []
    for i in tqdm(range(0, len(texts), args.batch), desc="Embedding"):
        batch = texts[i:i+args.batch]
        X = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        embs.append(X.astype("float32"))
    X = np.vstack(embs)
    dim = X.shape[1]

    index = faiss.IndexFlatIP(dim)          # cosine (векторы нормализованы)
    index.add(X)

    faiss.write_index(index, str(args.out / "faiss.index"))
    with (args.out / "meta.jsonl").open("w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    stats = {
        "model": args.model, "dim": int(dim),
        "files": len(files), "chunks": len(texts),
        "min_words": args.min_words, "max_words": args.max_words,
        "overlap_words": args.overlap_words,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("✅ Done:", args.out)

if __name__ == "__main__":
    main()
