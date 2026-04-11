import os
import json
import numpy as np
import faiss
import requests
import gradio as gr
import pickle

DB_DIR = "weld_tks_v1"
INDEX_PATH = os.path.join(DB_DIR, "index.faiss")
DOCS_PATH = os.path.join(DB_DIR, "index.pkl")

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
OLLAMA_MODEL = "qwen2.5:7b"
OLLAMA_EMBED_MODEL = "qwen3-embedding:4b"

TOP_K = 4
QUERY_PREFIX = "query: "

SYSTEM_STYLE = (
    "Ты технический эксперт в области СВЧ МЭМС. "
    "Отвечай строго на основе предоставленного контекста и на русском языке. "
    "Если ответа нет в контексте — прямо скажи, что информации недостаточно. "
    "Не придумывай факты."
)

index = faiss.read_index(INDEX_PATH)

with open(DOCS_PATH, "rb") as f:
    docstore, index_to_docstore_id = pickle.load(f)


def embed_query(text: str) -> np.ndarray:
    payload = {
        "model": OLLAMA_EMBED_MODEL,
        "input": QUERY_PREFIX + text,
    }

    r = requests.post(OLLAMA_EMBED_URL, json=payload)
    v = np.array(r.json()["embeddings"][0], dtype=np.float32)

    # нормализация
    v = v / np.linalg.norm(v)

    return np.array([v])


def retrieve(query: str, top_k: int = TOP_K):
    qv = embed_query(query)
    distances, ids = index.search(qv, top_k)

    hits = []
    for i, idx in enumerate(ids[0].tolist()):
        if idx == -1:
            continue

        doc_id = index_to_docstore_id[idx]
        doc = docstore.search(doc_id)
        if doc is None:
            continue

        hits.append(
            {
                "rank": i + 1,
                "score": float(distances[0][i]),
                "text": doc.page_content,
                "meta": doc.metadata if isinstance(doc.metadata, dict) else {},
            }
        )
    return hits


def build_prompt(question: str, hits):
    context = "\n\n".join([f"[{h['rank']}] {h['text']}" for h in hits]).strip()
    prompt = (
        f"{SYSTEM_STYLE}\n\n"
        f"КОНТЕКСТ:\n{context}\n\n"
        f"ВОПРОС:\n{question}\n\n"
        f"ОТВЕТ:"
    )
    return prompt


def ollama_generate(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3},
    }

    r = requests.post(OLLAMA_URL, json=payload)
    data = r.json()

    return data.get("response", "Не удалось получить ответ от модели").strip()


def answer(question: str):
    hits = retrieve(question, TOP_K)
    prompt = build_prompt(question, hits)
    resp = ollama_generate(prompt)

    sources = []
    for h in hits:
        src = h["meta"].get("source") if h["meta"] else None
        if src and src not in sources:
            sources.append(src)

    if sources:
        resp += "\n\nИсточники:\n" + "\n".join([f"- {s}" for s in sources])

    return resp


def chat_fn(message, history):
    resp = answer(message)
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": resp})
    return history


with gr.Blocks() as demo:
    gr.Markdown("## RAG чат")
    chatbot = gr.Chatbot(height=520)
    msg = gr.Textbox(label="Ваш вопрос")
    clear = gr.Button("Очистить")

    msg.submit(chat_fn, [msg, chatbot], chatbot)
    msg.submit(lambda: "", None, msg)
    clear.click(lambda: [], None, chatbot)

demo.launch(server_name="127.0.0.1", server_port=7860)