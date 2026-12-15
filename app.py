import os
import hashlib
from io import BytesIO

import streamlit as st
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-3.5-flash-lite"  
CHUNK_SIZE = 800      # characters
CHUNK_OVERLAP = 150   # characters
TOP_K = 8             

# GEMINI_API_KEY .env se uthata hai; timeout 60 second (slow network ke liye)
client = genai.Client(http_options=types.HttpOptions(timeout=60000))


# ---------- Day 1: PDF ----------
def read_pdf(file) -> list[dict]:
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


# ---------- Day 2: Chunking ----------
def chunk_pages(pages: list[dict]) -> list[dict]:
    chunks = []
    for p in pages:
        text = p["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE]
            chunks.append({"page": p["page"], "text": piece})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ---------- Day 2: Embeddings + ChromaDB ----------
@st.cache_resource
def get_chroma():
    return chromadb.EphemeralClient()  # in-memory


def build_index(chunks: list[dict], name: str):
    db = get_chroma()
    existing = [c.name for c in db.list_collections()]
    if name in existing:
        return db.get_collection(name)
    col = db.create_collection(name)
    col.add(
        ids=[f"c{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return col



def to_english_query(question: str) -> str:
    try:
        r = client.models.generate_content(
            model=MODEL,
            contents=(
                "Convert this question to a short English search query. "
                f"Output only the query:\n{question}"
            ),
        )
        return (r.text or question).strip()
    except Exception:
        return question


# ---------- Day 3 + 4: Q&A with citations ----------
def answer_question(col, question: str, history: list[dict]):
    search_q = to_english_query(question)
    broad = any(
        w in question.lower()
        for w in [
            "summary", "summarize", "brief", "overview",
            "explain this pdf", "about this pdf", "samjhao", "saar",
        ]
    )
    n = col.count() if broad else min(TOP_K, col.count())
    res = col.query(query_texts=[search_q], n_results=n)
    docs = res["documents"][0]
    metas = res["metadatas"][0]

    context = "\n\n".join(
        f"[Page {m['page']}]\n{d}" for d, m in zip(docs, metas)
    )

    system = (
        "You are a PDF assistant. Answer using the provided context. "
        "If the question is general (like a summary or 'explain this pdf'), give an overview based on the context. "
        "Only say the information is not in the PDF if the context truly does not contain the answer. "
        "LANGUAGE RULE (very important): look ONLY at the language of the user's latest question, "
        "not at the context or earlier replies. "
        "If the question is written in English, reply entirely in plain English. "
        "If the question is in Hindi or Hinglish (Hindi written in Roman script), reply in Hinglish "
        "(Hindi written in Roman/English letters, not Devanagari). "
        "At the end, mention the pages you used, like (Page 3)."
    )

    past = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = (
        f"Pichli baat-cheet:\n{past}\n\n"
        f"Context:\n{context}\n\nSawal: {question}"
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=2048,
        ),
    )
    pages = sorted({m["page"] for m in metas})
    return (response.text or "").strip(), pages


# ---------- Day 5: Streamlit UI ----------
st.set_page_config(page_title="Chat with PDF", page_icon="📄")
import base64
def set_bg(path):
    with open(path, "rb") as f:
        img = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
               linear-gradient(rgba(0,0,0,0.6),rgba(0,0,0,0.6)),
               url("data:image/png;base64,{img}");
            background-size: cover;
            background-attachment:fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
set_bg("bg.jpg")

st.title("📄 Chat with your PDF / Apni PDF se baat karein")

uploaded = st.file_uploader("PDF upload karo / Upload your PDF here", type="pdf")

if uploaded is None:
    st.info("Shuru karne ke liye ek PDF upload karo / Upload a PDF to get started.")
    st.stop()

file_bytes = uploaded.getvalue()
file_id = "pdf_" + hashlib.md5(file_bytes).hexdigest()

if st.session_state.get("file_id") != file_id:
    with st.spinner("PDF padh raha hoon..."):
        pages = read_pdf(BytesIO(file_bytes))
        chunks = chunk_pages(pages)
    if not chunks:
        st.error(
            "Is PDF se text nahi nikla (shayad scanned/image PDF hai). "
            "Text-based PDF try karo."
        )
        st.stop()
    st.session_state.file_id = file_id
    st.session_state.pages = pages
    st.session_state.col = build_index(chunks, file_id)
    st.session_state.num_chunks = len(chunks)
    st.session_state.messages = []

pages = st.session_state.pages
total_chars = sum(len(p["text"]) for p in pages)
st.caption(
    f"{len(pages)} pages, {st.session_state.num_chunks} chunks, "
    f"{total_chars} characters"
)

with st.expander("Debug: PDF se nikla hua text (pehle 3 pages)"):
    for p in pages[:3]:
        st.write(f"**Page {p['page']}**")
        st.text(p["text"][:500])

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("PDF ke baare mein kuch poochein / Ask something about your PDF...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Soch raha hoon..."):
            try:
                answer, src_pages = answer_question(
                    st.session_state.col,
                    question,
                    st.session_state.messages[:-1],
                )
                if not answer:
                    answer = "Jawab nahi mila, dobara try karo."
                full = answer + "\n\n*Sources: pages " + ", ".join(map(str, src_pages)) + "*"
            except Exception as e:
                full = f"Error: {e}"
        st.markdown(full)

    st.session_state.messages.append({"role": "assistant", "content": full})