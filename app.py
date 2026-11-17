from dotenv import load_dotenv

load_dotenv()

import hashlib
import json
import os
import shutil
from datetime import datetime
from time import sleep

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# Config & storage layout
#   data/index.json            -> list of all uploaded PDFs
#   data/<doc_id>/file.pdf     -> the PDF itself
#   data/<doc_id>/store.json   -> saved embeddings (no need to re-embed)
#   data/<doc_id>/chat.json    -> questions & answers for that PDF
# ---------------------------------------------------------------------------
DATA_DIR = "data"
INDEX_FILE = os.path.join(DATA_DIR, "index.json")
os.makedirs(DATA_DIR, exist_ok=True)

llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash")


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")


def doc_dir(doc_id):
    return os.path.join(DATA_DIR, doc_id)


def read_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return default
    return default


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_index():
    return read_json(INDEX_FILE, [])


def load_chat(doc_id):
    return read_json(os.path.join(doc_dir(doc_id), "chat.json"), [])


def save_chat(doc_id, messages):
    write_json(os.path.join(doc_dir(doc_id), "chat.json"), messages)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
st.session_state.setdefault("active_doc_id", None)
st.session_state.setdefault("vector_db", None)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)


def open_document(doc_id):
    """Load a saved PDF (embeddings + chat history) and make it active."""
    store_path = os.path.join(doc_dir(doc_id), "store.json")
    st.session_state.vector_db = InMemoryVectorStore.load(
        store_path, embedding=get_embeddings()
    )
    st.session_state.messages = load_chat(doc_id)
    st.session_state.active_doc_id = doc_id


def new_pdf_screen():
    st.session_state.active_doc_id = None
    st.session_state.vector_db = None
    st.session_state.messages = []
    st.session_state.uploader_key += 1


def delete_document(doc_id):
    shutil.rmtree(doc_dir(doc_id), ignore_errors=True)
    write_json(INDEX_FILE, [d for d in load_index() if d["id"] != doc_id])
    if st.session_state.active_doc_id == doc_id:
        new_pdf_screen()


def add_message(role, content):
    st.session_state.messages.append(
        {
            "role": role,
            "content": content,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    save_chat(st.session_state.active_doc_id, st.session_state.messages)


# ---------------------------------------------------------------------------
# PDF processing
# ---------------------------------------------------------------------------
def process_pdf(file_bytes, file_name):
    doc_id = hashlib.md5(file_bytes).hexdigest()[:12]

    # Same PDF uploaded before -> just open it, no embedding needed
    if any(d["id"] == doc_id for d in load_index()):
        open_document(doc_id)
        return

    os.makedirs(doc_dir(doc_id), exist_ok=True)
    pdf_path = os.path.join(doc_dir(doc_id), "file.pdf")
    with open(pdf_path, "wb") as f:
        f.write(file_bytes)

    docs = PyPDFLoader(pdf_path).load()
    pages = len(docs)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    docs = splitter.split_documents(docs)

    vector_db = InMemoryVectorStore(embedding=get_embeddings())

    BATCH_SIZE = 50
    WAIT_BETWEEN_BATCHES = 31  # free tier: 100 embedding requests / minute
    total = len(docs)
    progress = st.progress(0.0, text=f"Embedding 0/{total} chunks...")

    for i in range(0, total, BATCH_SIZE):
        batch = docs[i : i + BATCH_SIZE]
        for attempt in range(4):
            try:
                vector_db.add_documents(batch)
                break
            except Exception as e:
                if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    progress.progress(
                        min(i / total, 1.0),
                        text="Rate limit reached, waiting 60s then retrying...",
                    )
                    sleep(60)
                else:
                    shutil.rmtree(doc_dir(doc_id), ignore_errors=True)
                    raise
        else:
            shutil.rmtree(doc_dir(doc_id), ignore_errors=True)
            raise RuntimeError("Embedding failed repeatedly due to quota limits.")

        done = min(i + BATCH_SIZE, total)
        progress.progress(done / total, text=f"Embedded {done}/{total} chunks")
        if done < total:
            sleep(WAIT_BETWEEN_BATCHES)

    progress.empty()

    # Save embeddings + register in the PDF list
    vector_db.dump(os.path.join(doc_dir(doc_id), "store.json"))
    index = load_index()
    index.append(
        {
            "id": doc_id,
            "name": file_name,
            "pages": pages,
            "uploaded": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    )
    write_json(INDEX_FILE, index)

    st.session_state.vector_db = vector_db
    st.session_state.messages = []
    st.session_state.active_doc_id = doc_id


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_response_text(result):
    content = result.content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item["text"])
        return "\n".join(parts)
    return content


def build_history(messages, limit=6):
    history = ""
    for m in messages[-limit:]:
        who = "User" if m["role"] == "user" else "Assistant"
        history += f"{who}: {m['content']}\n"
    return history


# ---------------------------------------------------------------------------
# Sidebar: PDF history
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("My PDFs")

    if st.button("➕ New PDF", use_container_width=True):
        new_pdf_screen()
        st.rerun()

    index = load_index()
    if not index:
        st.caption("No PDFs yet. Upload one to get started.")

    for d in reversed(index):  # newest first
        is_active = d["id"] == st.session_state.active_doc_id
        n_questions = sum(1 for m in load_chat(d["id"]) if m["role"] == "user")
        label = ("▶ " if is_active else "📄 ") + d["name"]

        col1, col2 = st.columns([5, 1])
        if col1.button(label, key=f"open_{d['id']}", use_container_width=True):
            open_document(d["id"])
            st.rerun()
        if col2.button("🗑", key=f"del_{d['id']}", help="Delete this PDF and its chat"):
            delete_document(d["id"])
            st.rerun()
        st.caption(f"{d['uploaded']} · {d.get('pages', '?')} pages · {n_questions} questions")

    # Questions asked on the active PDF
    if st.session_state.active_doc_id:
        questions = [m for m in st.session_state.messages if m["role"] == "user"]
        st.divider()
        st.subheader("Questions on this PDF")
        if questions:
            for n, q in enumerate(questions, 1):
                st.markdown(f"**{n}.** {q['content']}")
        else:
            st.caption("No questions yet.")


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.subheader("Document Q&A ChatBot - Ask Anything")

# No PDF selected -> show uploader
if not st.session_state.active_doc_id:
    st.write("Upload a PDF, or pick a previous one from the sidebar.")
    file = st.file_uploader(
        label="Select your PDF File",
        type="pdf",
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if file:
        with st.spinner("Processing....."):
            process_pdf(file.getvalue(), file.name)
        st.session_state.uploader_key += 1
        st.rerun()

# PDF selected -> chat
if st.session_state.active_doc_id and st.session_state.vector_db:
    active = next(
        (d for d in load_index() if d["id"] == st.session_state.active_doc_id), None
    )
    if active:
        st.caption(f"Chatting with: **{active['name']}**")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask Anything...")
    if query:
        with st.chat_message("user"):
            st.markdown(query)

        history = build_history(st.session_state.messages)
        add_message("user", query)

        documents = st.session_state.vector_db.similarity_search(query, k=4)
        context = "\n\n".join(doc.page_content for doc in documents)

        prompt = f"""You are a helpful assistant. Answer only using the provided context.
If the answer is not in the context, say you don't know.

Chat history:
{history}

Context:
{context}

Question: {query}
"""

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = llm.invoke(prompt)
                answer = get_response_text(result)
            st.markdown(answer)

        add_message("assistant", answer)
        st.rerun()  # refresh sidebar question list / counts