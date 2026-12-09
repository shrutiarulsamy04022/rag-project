import os
import requests
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"
CHUNK_SIZE = 600
OVERLAP = 100
TOP_K = 4


def load_documents(folder):
    docs = []
    for fname in os.listdir(folder):
        if fname.lower().endswith(".txt"):
            with open(os.path.join(folder, fname), "r", encoding="utf-8", errors="ignore") as f:
                docs.append((fname, f.read()))
    return docs


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def build_index(docs, embedder):
    chunks, sources = [], []
    for fname, text in docs:
        for c in chunk_text(text):
            if c.strip():
                chunks.append(c)
                sources.append(fname)
    emb = embedder.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.array(emb, dtype="float32"))
    return index, chunks, sources


def retrieve(question, embedder, index, chunks, sources, k=TOP_K):
    q = embedder.encode([question], normalize_embeddings=True)
    scores, ids = index.search(np.array(q, dtype="float32"), k)
    return [(chunks[i], sources[i]) for i in ids[0] if i != -1]


def ask_llm(question, hits):
    context = "\n\n".join(text for text, _ in hits)
    prompt = (
        "Answer only using the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    r = requests.post(OLLAMA_URL, json={"model": MODEL_NAME, "prompt": prompt, "stream": False}, timeout=900)
    r.raise_for_status()
    return r.json()["response"].strip()


def main():
    print("Embedding model load aagudhu (first time konjam neram aagum)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    docs = load_documents(DATA_DIR)
    if not docs:
        print("data folder-la .txt files illa. Check pannunga.")
        return
    index, chunks, sources = build_index(docs, embedder)
    print(f"{len(chunks)} chunks ready. Question kelunga ('exit' nu type panni stop pannalam).")
    while True:
        q = input("\nQ: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        hits = retrieve(q, embedder, index, chunks, sources)
        print("\nA:", ask_llm(q, hits))
        print("Source:", ", ".join(sorted(set(s for _, s in hits))))


if __name__ == "__main__":
    main()







