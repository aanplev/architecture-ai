#!/usr/bin/env python3
# rag_repl.py — консольный RAG-бот (bge-m3 + FAISS + Ollama/OpenAI)

import argparse, json, os
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests

from prompts import SYSTEM_PROMPT, FEW_SHOTS


# ---------- Helpers ----------

def safe_answer_no_context():
    return (
        "Шаги:\n"
        "1) Проверил базу знаний (top-k фрагментов).\n"
        "2) Релевантные фрагменты не найдены.\n"
        "Ответ:\n"
        "Не знаю по базе. Уточните вопрос или дайте больше контекста.\n"
        "Ссылки:"
    )


# ---------- Retrieval layer ----------

def load_index(index_dir: Path):
    idx_path = index_dir / "faiss.index"
    meta_path = index_dir / "meta.jsonl"
    if not idx_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Index or meta.jsonl not found in {index_dir}")
    index = faiss.read_index(str(idx_path))
    metas = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    return index, metas


def get_chunk_text(meta: Dict[str, Any]) -> str:
    """Восстановить текст чанка из исходного файла"""
    file_path = Path(meta["file"])
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    start_char = meta.get("start_char", None)
    end_char = meta.get("end_char", None)
    if start_char is not None and end_char is not None:
        start_char = max(0, int(start_char))
        end_char = min(len(text), int(end_char))
        return text[start_char:end_char].strip()
    return text.strip()


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    v = model.encode([query], normalize_embeddings=True)
    return v.astype("float32")


def search(index, metas, model, query: str, topk: int = 6) -> List[Dict[str, Any]]:
    q = embed_query(model, query)
    D, I = index.search(q, topk)
    hits = []
    for score, idx in zip(D[0], I[0]):
        m = dict(metas[int(idx)])
        m["score"] = float(score)
        m["text"] = get_chunk_text(m)
        hits.append(m)
    return hits


def rerank_optional(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Placeholder: можно подключить CrossEncoder для переранжировки
    return hits


# ---------- Prompt building ----------

def build_context_blocks(hits: List[Dict[str, Any]], max_chars: int = 2200) -> Tuple[str, List[str]]:
    blocks = []
    ids = []
    total = 0
    for i, h in enumerate(hits, 1):
        doc_id = f"{Path(h['file']).stem}#{h.get('chunk_index', i)}"
        snippet = h["text"].strip()
        if not snippet:
            continue
        snippet = snippet[:max_chars]
        block = f"[{doc_id}] {snippet}"
        if total + len(block) > 8000:
            break
        blocks.append(block)
        ids.append(doc_id)
        total += len(block)
    return "\n\n".join(blocks), ids


def build_prompt(user_query: str, context: str) -> List[Dict[str, str]]:
    messages = []
    messages.append({"role": "system", "content": SYSTEM_PROMPT})
    # few-shot
    for ex in FEW_SHOTS:
        messages.append({"role": "user", "content": ex["q"]})
        messages.append({"role": "assistant", "content": ex["a"]})
    # основной ввод
    user_content = (
        "Контекст — это единственный источник истины. "
        "Если ответа нет в контексте, скажи «Не знаю по базе».\n\n"
        f"Контекст:\n{context}\n\n"
        f"Вопрос пользователя: {user_query}\n"
        "Отвечай строго по контексту, кратко и по делу."
    )
    messages.append({"role": "user", "content": user_content})
    return messages


# ---------- LLM backends ----------

def call_ollama(messages: List[Dict[str,str]], model: str = "llama3") -> str:
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
    payload = {"model": model, "messages": messages, "stream": False}
    r = requests.post(url, json=payload, timeout=600)
    r.raise_for_status()
    data = r.json()
    return data.get("message", {}).get("content", "").strip()


def call_openai(messages: List[Dict[str,str]], model: str = "gpt-4o-mini") -> str:
    import openai
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    openai.api_key = api_key
    resp = openai.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


# ---------- REPL ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=Path("index"), help="Папка индекса (faiss.index + meta.jsonl)")
    ap.add_argument("--kb", type=Path, default=Path("knowledge_base"), help="Папка базы знаний (полные тексты)")
    ap.add_argument("--embed_model", type=str, default="BAAI/bge-m3", help="Модель эмбеддингов для запросов")
    ap.add_argument("--backend", choices=["ollama","openai"], default="ollama", help="LLM-бэкенд")
    ap.add_argument("--llm_model", type=str, default="llama3", help="Имя модели LLM (ollama: llama3/qwen2.5:7b; openai: gpt-4o-mini)")
    ap.add_argument("--topk", type=int, default=6)
    args = ap.parse_args()

    print(f"Loading FAISS index from: {args.index}")
    index, metas = load_index(args.index)
    print(f"Loading embedder: {args.embed_model}")
    embedder = SentenceTransformer(args.embed_model)

    print("\nRAG REPL. Печатай вопрос и жми Enter. Выход: Ctrl+C или пустая строка.")
    while True:
        try:
            query = input("\nQ> ").strip()
            if not query:
                break
            hits = search(index, metas, embedder, query, topk=args.topk)
            hits = rerank_optional(query, hits)

            # если нет релевантных текстов
            if not hits or all(not h.get("text") for h in hits):
                print("\n---")
                print(safe_answer_no_context())
                print("\nИсточники: —")
                continue

            context, ids = build_context_blocks(hits)
            messages = build_prompt(query, context)

            if args.backend == "ollama":
                answer = call_ollama(messages, model=args.llm_model)
            else:
                answer = call_openai(messages, model=args.llm_model)

            print("\n---")
            print(answer)
            print("\nИсточники:", ", ".join(f"[{i}]" for i in ids) if ids else "—")

        except KeyboardInterrupt:
            print("\nВыход.")
            break
        except Exception as e:
            print("Ошибка:", e)


if __name__ == "__main__":
    main()
