"""
Streamlit Document Assistant — Full feature prototype

Features included in this single-file prototype:
1. Persistent multi-document knowledge base (FAISS + SQLite metadata). Falls back to numpy/sqlite if FAISS not available.
2. Chunk-level highlights and clickable sources in chat (st.expander shows chunk & open-in-doc behavior).
3. Role-based prompts/templates for Legal / Medical / Code Review / Default.
4. OCR pipeline for scanned PDFs (pdf2image + pytesseract) as fallback when PDF text extraction yields little.
5. Simple user authentication (username/password file) and encrypted local storage using Fernet (cryptography).

Notes & setup:
- This file tries to use optional libraries when available. It will still run with minimal deps for extractive search.
- Recommended installs for full features:
  pip install streamlit PyPDF2 python-docx sentence-transformers faiss-cpu pdf2image pytesseract pillow cryptography
- System dependencies for OCR: install `tesseract` and `poppler` (pdftoppm). On Ubuntu:
  sudo apt-get install tesseract-ocr poppler-utils

Security note:
- This is a prototype for local / small-team use. For production, use a proper auth provider, secure key management, and cloud storage with KMS.

Save this as streamlit_document_assistant_full.py and run:
  streamlit run streamlit_document_assistant_full.py

"""

import streamlit as st
import os
import io
import re
import json
import sqlite3
import base64
from datetime import datetime
from typing import List, Tuple

# Text extraction libs
import PyPDF2
import docx

# Optional heavy libs
try:
    from sentence_transformers import SentenceTransformer
    SENTS_AVAILABLE = True
except Exception:
    SENTS_AVAILABLE = False

try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# OCR optional
try:
    from pdf2image import convert_from_bytes
    import pytesseract
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# Encryption
try:
    from cryptography.fernet import Fernet
    CRYPTO_AVAILABLE = True
except Exception:
    CRYPTO_AVAILABLE = False

# numpy
try:
    import numpy as np
    NP_AVAILABLE = True
except Exception:
    NP_AVAILABLE = False

# --------------------
# Config / paths
# --------------------
KB_DIR = "kb"
DOCS_DIR = os.path.join(KB_DIR, "docs")
META_DB = os.path.join(KB_DIR, "metadata.sqlite")
FAISS_INDEX_PATH = os.path.join(KB_DIR, "faiss.index")
EMBEDDINGS_BACKUP = os.path.join(KB_DIR, "embeddings.npy")
USERS_FILE = os.path.join(KB_DIR, "users.json")
ENCRYPTION_KEY_FILE = os.path.join(KB_DIR, "encryption.key")

os.makedirs(KB_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

# Embedding model name
EMB_MODEL_NAME = "all-MiniLM-L6-v2"
EMB_DIMS = 384  # dims for that model

# --------------------
# Helper: simple user auth (prototype)
# --------------------

def init_users():
    if not os.path.exists(USERS_FILE):
        # create default admin user: admin / password
        users = {"admin": {"password": "admin", "role": "admin"}}
        with open(USERS_FILE, "w") as f:
            json.dump(users, f)
    else:
        with open(USERS_FILE, "r") as f:
            users = json.load(f)
    return users

USERS = init_users()

def check_credentials(username, password):
    u = USERS.get(username)
    if not u: return False
    return u.get("password") == password

# Session auth
if 'user' not in st.session_state:
    st.session_state.user = None

# --------------------
# Encryption key management (Fernet) - local key file
# --------------------

def get_or_create_key():
    if not CRYPTO_AVAILABLE:
        return None
    if os.path.exists(ENCRYPTION_KEY_FILE):
        with open(ENCRYPTION_KEY_FILE, 'rb') as f:
            return f.read()
    else:
        key = Fernet.generate_key()
        with open(ENCRYPTION_KEY_FILE, 'wb') as f:
            f.write(key)
        return key

FERNET_KEY = get_or_create_key() if CRYPTO_AVAILABLE else None
FERNET = Fernet(FERNET_KEY) if CRYPTO_AVAILABLE and FERNET_KEY else None

# --------------------
# Database (metadata) init
# --------------------

def init_meta_db():
    conn = sqlite3.connect(META_DB, check_same_thread=False)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            idx INTEGER PRIMARY KEY,
            doc_id TEXT,
            doc_name TEXT,
            chunk_id INTEGER,
            start_char INTEGER,
            end_char INTEGER,
            snippet TEXT
        )
    """)
    conn.commit()
    return conn

meta_conn = init_meta_db()
meta_cur = meta_conn.cursor()

# --------------------
# Embeddings & FAISS persistence
# --------------------

# Lazy loaded embedding model
@st.cache_resource
def load_embedding_model():
    if not SENTS_AVAILABLE:
        return None
    try:
        model = SentenceTransformer(EMB_MODEL_NAME)
        return model
    except Exception as e:
        print("Failed to load embedding model:", e)
        return None

EMB_MODEL = load_embedding_model() if SENTS_AVAILABLE else None

# Load or create faiss index
def load_faiss_index(dim=EMB_DIMS):
    if FAISS_AVAILABLE and NP_AVAILABLE:
        if os.path.exists(FAISS_INDEX_PATH):
            try:
                index = faiss.read_index(FAISS_INDEX_PATH)
                return index
            except Exception as e:
                print("Failed to read faiss index, creating new:", e)
        # create new index
        index = faiss.IndexFlatIP(dim)
        return index
    else:
        return None

faiss_index = load_faiss_index()

# Utility: normalize vectors (for cosine sim with inner product)
def normalize_np(X):
    if not NP_AVAILABLE:
        return X
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X / norms

# Add embeddings to faiss and metadata
def add_document_to_kb(doc_id: str, title: str, chunks: List[str]):
    # compute embeddings if model present
    if SENTS_AVAILABLE and EMB_MODEL is not None and NP_AVAILABLE:
        embs = EMB_MODEL.encode(chunks, convert_to_numpy=True)
        embs = embs.astype('float32')
        embs = normalize_np(embs)
        # append to faiss index
        if faiss_index is not None:
            faiss_index.add(embs)
            if FAISS_AVAILABLE:
                faiss.write_index(faiss_index, FAISS_INDEX_PATH)
        # backup embeddings (append)
        try:
            if os.path.exists(EMBEDDINGS_BACKUP):
                existing = np.load(EMBEDDINGS_BACKUP)
                combined = np.vstack([existing, embs])
            else:
                combined = embs
            np.save(EMBEDDINGS_BACKUP, combined)
        except Exception as e:
            print("Failed to save embeddings backup:", e)

    # persist metadata rows
    meta_cur.execute("SELECT MAX(idx) FROM chunks")
    row = meta_cur.fetchone()
    start_idx = (row[0] + 1) if row and row[0] is not None else 0
    for i, chunk in enumerate(chunks):
        idx = start_idx + i
        snippet = (chunk[:500].replace('\n',' '))
        meta_cur.execute(
            "INSERT INTO chunks (idx, doc_id, doc_name, chunk_id, start_char, end_char, snippet) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (idx, doc_id, title, i, 0, 0, snippet)
        )
    meta_conn.commit()

# Query KB: returns list of (idx, score)
def query_kb_semantic(q: str, k: int = 5):
    if not (SENTS_AVAILABLE and EMB_MODEL and NP_AVAILABLE):
        return []
    # load embeddings if faiss not present
    if faiss_index is not None and FAISS_AVAILABLE:
        q_emb = EMB_MODEL.encode([q], convert_to_numpy=True).astype('float32')
        q_emb = normalize_np(q_emb)
        D, I = faiss_index.search(q_emb, k)
        return list(zip(I[0].tolist(), D[0].tolist()))
    else:
        # fallback to numpy dot against saved embeddings
        if os.path.exists(EMBEDDINGS_BACKUP):
            embs = np.load(EMBEDDINGS_BACKUP)
            q_emb = EMB_MODEL.encode([q], convert_to_numpy=True)
            q_emb = q_emb.reshape(-1)
            q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)
            sims = embs.dot(q_emb)
            idxs = np.argsort(-sims)[:k]
            return [(int(i), float(sims[i])) for i in idxs]
        else:
            return []

# Fallback token-overlap search
def query_kb_overlap(q: str, k: int = 5):
    # simple overlap across snippets table
    q_words = set(re.findall(r'\w+', q.lower()))
    meta_cur.execute("SELECT idx, snippet FROM chunks")
    rows = meta_cur.fetchall()
    scored = []
    for idx, snippet in rows:
        sw = set(re.findall(r'\w+', snippet.lower()))
        score = len(q_words & sw)
        if score > 0:
            scored.append((idx, float(score)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]

# Fetch chunk text by idx
def fetch_chunk_by_idx(idx: int) -> dict:
    meta_cur.execute("SELECT doc_id, doc_name, chunk_id, snippet FROM chunks WHERE idx=?", (idx,))
    row = meta_cur.fetchone()
    if not row:
        return None
    doc_id, doc_name, chunk_id, snippet = row
    # Try to load full chunk from stored doc file (we store docs in DOCS_DIR with doc_id as filename)
    doc_path = os.path.join(DOCS_DIR, doc_id)
    full_text = None
    if os.path.exists(doc_path):
        try:
            with open(doc_path, 'r', encoding='utf-8') as f:
                text = f.read()
                # reconstruct chunk boundaries by splitting same as chunk_text
                # simple approach: re-chunk and grab chunk_id
                chunks = chunk_text(text)
                if chunk_id < len(chunks):
                    full_text = chunks[chunk_id]
        except Exception:
            full_text = None
    return {
        'idx': idx,
        'doc_id': doc_id,
        'doc_name': doc_name,
        'chunk_id': chunk_id,
        'snippet': snippet,
        'full_text': full_text
    }

# --------------------
# Extraction, chunking, OCR
# --------------------

def safe_text(b: bytes) -> str:
    try:
        return b.decode('utf-8')
    except:
        try:
            return b.decode('latin-1')
        except:
            return b.decode('utf-8', errors='ignore')

def extract_text_from_file(file) -> Tuple[str, bool]:
    name = file.name.lower()
    raw = file.read()
    # ensure we keep raw bytes for saving / OCR
    file_bytes = raw
    if name.endswith('.txt'):
        return safe_text(raw).strip(), True
    if name.endswith('.pdf'):
        try:
            pdf = PyPDF2.PdfReader(io.BytesIO(raw))
            pages_text = []
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    pages_text.append(t)
            text = "\n".join(pages_text).strip()
            # if extracted text is tiny, try OCR fallback
            if len(text.split()) < 50 and OCR_AVAILABLE:
                try:
                    ocr_text = ocr_pdf_bytes(raw)
                    if len(ocr_text.split()) > len(text.split()):
                        text = ocr_text
                except Exception as e:
                    print("OCR failed:", e)
            return text, True
        except Exception as e:
            # fallback to OCR if available
            if OCR_AVAILABLE:
                try:
                    ocr_text = ocr_pdf_bytes(raw)
                    return ocr_text, True
                except:
                    return safe_text(raw).strip(), False
            return safe_text(raw).strip(), False
    if name.endswith('.docx'):
        try:
            doc = docx.Document(io.BytesIO(raw))
            text = '\n'.join([p.text for p in doc.paragraphs])
            return text.strip(), True
        except:
            return safe_text(raw).strip(), False
    if name.endswith(('.py', '.js', '.html', '.css', '.java', '.cpp', '.c')):
        return safe_text(raw).strip(), True
    return "", False

# OCR function
def ocr_pdf_bytes(pdf_bytes: bytes, dpi: int = 250, lang: str = 'eng') -> str:
    if not OCR_AVAILABLE:
        return ""
    images = convert_from_bytes(pdf_bytes, dpi=dpi)
    texts = []
    for img in images:
        text = pytesseract.image_to_string(img, lang=lang)
        texts.append(text)
    return '\n'.join(texts)

# Chunk text using sliding window
def chunk_text(text: str, size: int = 1200, overlap: int = 300) -> List[str]:
    if not text:
        return []
    text = text.strip()
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks

# --------------------
# Role-based templates
# --------------------
ROLE_TEMPLATES = {
    'default': "You are a helpful assistant. Answer concisely using only the provided context.",
    'legal': "You are a legal assistant. Provide precise answers, cite exact snippets, and include 'Not legal advice' disclaimer.",
    'medical': "You are a medical assistant. Provide evidence-based answers, express uncertainty when necessary, and recommend consulting a clinician.",
    'code_review': "You are a code reviewer. Focus on security, performance, readability; reference line-level snippets if possible."
}

# --------------------
# Answer generation (extractive + optional RAG with local model placeholder)
# --------------------

def generate_extractive_answer(question: str, chunks: List[str]) -> Tuple[str, List[dict]]:
    """Return answer and list of source dicts (idx, snippet, full_text)"""
    if not chunks:
        return "I couldn't find relevant information in the documents.", []
    # score sentences across chunks
    q_words = set(re.findall(r'\w+', question.lower()))
    scored = []  # (score, idx, sentence, full_text)
    for c_idx, c in enumerate(chunks):
        sentences = re.split(r'(?<=[.!?])\s+', c)
        for s in sentences:
            if len(s) < 20: continue
            sw = set(re.findall(r'\w+', s.lower()))
            overlap = len(q_words & sw)
            if overlap > 0:
                scored.append((overlap, c_idx, s, c))
    if not scored:
        # fallback: return short summary of first chunks
        ans = '. '.join([c.strip() for c in chunks[:2]])
        sources = [{'idx': None, 'snippet': chunks[i][:400], 'full_text': chunks[i]} for i in range(min(2, len(chunks)))]
        return ans, sources
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:3]
    # preserve original chunk order for sources
    sources_map = {}
    for _score, c_idx, s, full in top:
        sources_map[c_idx] = full
    answer = ' '.join([t[2].strip() for t in top])
    sources = []
    # map to global idx: we don't have global idx inside this helper; caller should attach global idxs
    for c_idx, full in sources_map.items():
        sources.append({'local_chunk_id': c_idx, 'snippet': full[:500], 'full_text': full})
    return answer, sources

# --------------------
# UI & main flow
# --------------------

st.set_page_config(page_title="Document Assistant — KB + OCR + Auth", layout='wide')

st.markdown("""
<style>
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
    .chat {max-width:900px; margin:auto}
</style>
""", unsafe_allow_html=True)

# Simple login UI
if st.session_state.user is None:
    st.title("Document Assistant — Login")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type='password')
        submitted = st.form_submit_button("Login")
    if submitted:
        if check_credentials(username, password):
            st.session_state.user = username
            st.success(f"Logged in as {username}")
            st.rerun()
        else:
            st.error("Invalid credentials")
    st.stop()

# Main app for authenticated users
user = st.session_state.user
st.sidebar.write(f"Signed in as: **{user}**")

# Actions: Upload, Ingest, Query
st.title("📚 Document Assistant — Knowledge Base")

col1, col2 = st.columns([2,1])
with col1:
    st.header("Upload / Ingest Document")
    uploaded = st.file_uploader("Upload PDF/DOCX/TXT/Code", type=['pdf','docx','txt','py','js','html','css','java','cpp','c'])
    encrypt_before_store = st.checkbox("Encrypt document on disk (Fernet)", value=(CRYPTO_AVAILABLE))
    role_default = st.selectbox("Default role template for RAG answers", options=list(ROLE_TEMPLATES.keys()), index=0)
    if uploaded:
        with st.spinner("Extracting and chunking..."):
            text, ok = extract_text_from_file(uploaded)
            if not ok and not text:
                st.error("Could not extract text from file")
            else:
                chunks = chunk_text(text)
                # save original doc bytes (optionally encrypted)
                doc_id = f"{uploaded.name.replace(' ','_')}_{int(datetime.utcnow().timestamp())}"
                save_path = os.path.join(DOCS_DIR, doc_id)
                try:
                    # store textual version (not original binary) for easier chunk retrieval in prototype
                    # if encryption selected, encrypt bytes
                    if encrypt_before_store and CRYPTO_AVAILABLE and FERNET:
                        enc = FERNET.encrypt(text.encode('utf-8'))
                        with open(save_path, 'wb') as f:
                            f.write(enc)
                    else:
                        with open(save_path, 'w', encoding='utf-8') as f:
                            f.write(text)
                    st.success(f"Saved doc to KB as {doc_id} ({len(chunks)} chunks)")
                except Exception as e:
                    st.error(f"Failed to save doc: {e}")
                # add to kb
                add_document_to_kb(doc_id, uploaded.name, chunks)
                st.info("Document indexed. You can now query the KB in the Query section.")

with col2:
    st.header("KB Management")
    if st.button("Show KB stats"):
        # count docs and chunks
        meta_cur.execute("SELECT COUNT(DISTINCT doc_id), COUNT(*) FROM chunks")
        docs_cnt, chunks_cnt = meta_cur.fetchone()
        st.write(f"Documents indexed: {docs_cnt or 0}")
        st.write(f"Chunks indexed: {chunks_cnt or 0}")
    if st.button("List recent docs"):
        meta_cur.execute("SELECT DISTINCT doc_id, doc_name FROM chunks ORDER BY idx DESC LIMIT 20")
        rows = meta_cur.fetchall()
        for doc_id, doc_name in rows:
            st.write(f"{doc_id} — {doc_name}")

st.markdown("---")

# Query area
st.header("Query the Knowledge Base")
query = st.text_input("Enter question or search query")
selected_role = st.sidebar.selectbox("Role for answers (affects RAG prompts)", options=list(ROLE_TEMPLATES.keys()), index=list(ROLE_TEMPLATES.keys()).index(role_default))
use_semantic = st.sidebar.checkbox("Use semantic embeddings search (if available)", value=(SENTS_AVAILABLE and NP_AVAILABLE))

if st.button("Search") and query.strip():
    with st.spinner("Retrieving relevant chunks..."):
        hits = []
        if use_semantic and SENTS_AVAILABLE and NP_AVAILABLE:
            hits = query_kb_semantic(query, k=6)
        if not hits:
            hits = query_kb_overlap(query, k=6)
        # assemble retrieved chunks and attach global idx
        retrieved = []
        sources = []
        for idx, score in hits:
            meta_cur.execute("SELECT doc_id, doc_name, chunk_id, snippet FROM chunks WHERE idx=?", (idx,))
            row = meta_cur.fetchone()
            if not row: continue
            doc_id, doc_name, chunk_id, snippet = row
            # try fetch full chunk
            chunk_info = fetch_chunk_by_idx(idx)
            chunk_text_val = chunk_info['full_text'] if chunk_info and chunk_info.get('full_text') else snippet
            retrieved.append(chunk_text_val)
            sources.append({'idx': idx, 'doc_id': doc_id, 'doc_name': doc_name, 'snippet': snippet, 'score': score, 'full_text': chunk_text_val})

    # generate answer (extractive) and show sources
    answer, local_sources = generate_extractive_answer(query, retrieved)

    # map local_sources to global sources by snippet match
    mapped_sources = []
    for ls in local_sources:
        # find matching global source index by snippet
        match = next((s for s in sources if ls['snippet'][:80] in s['snippet'][:80] or ls['full_text'][:80] in s['full_text'][:80]), None)
        if match:
            mapped_sources.append(match)
        else:
            # fallback: attach as anonymous
            mapped_sources.append({'idx': None, 'doc_id': None, 'doc_name': None, 'snippet': ls['snippet'], 'full_text': ls['full_text'], 'score': 0.0})

    # if role-based RAG generation desired and a generator model is present, you could call it here. This prototype uses extractive output.

    # Append assistant message with sources
    assistant_msg = {
        'role': 'assistant',
        'content': answer,
        'time': datetime.utcnow().strftime('%H:%M'),
        'sources': mapped_sources,
        'role_template': selected_role
    }
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    st.session_state.messages.append({'role':'user','content':query,'time':datetime.utcnow().strftime('%H:%M')})
    st.session_state.messages.append(assistant_msg)

# Display chat/messages and make sources clickable
if 'messages' in st.session_state:
    st.markdown("---")
    st.subheader("Conversation")
    for i, msg in enumerate(st.session_state.messages[-20:]):
        if msg['role'] == 'user':
            st.markdown(f"**You** <span style='color:gray'>{msg['time']}</span>\n\n{msg['content']}", unsafe_allow_html=True)
        else:
            st.markdown(f"**Assistant** <span style='color:gray'>{msg['time']}</span>\n\n{msg['content']}", unsafe_allow_html=True)
            # show sources if any
            if 'sources' in msg and msg['sources']:
                for j, s in enumerate(msg['sources']):
                    label = f"{s.get('doc_name') or 'Unknown'} — idx {s.get('idx')} (score {s.get('score',0):.2f})"
                    with st.expander(label):
                        st.write(s.get('snippet'))
                        if s.get('full_text'):
                            if st.button(f"Show full chunk {s.get('idx')}", key=f"show_{i}_{j}_{s.get('idx')}"):
                                st.code(s.get('full_text')[:10000])
                        # Provide download of the original doc if available
                        if s.get('doc_id'):
                            doc_path = os.path.join(DOCS_DIR, s['doc_id'])
                            if os.path.exists(doc_path):
                                try:
                                    # If encrypted, decrypt for download
                                    with open(doc_path, 'rb') as f:
                                        data = f.read()
                                    if encrypt_before_store and CRYPTO_AVAILABLE and FERNET:
                                        try:
                                            data = FERNET.decrypt(data)
                                        except Exception:
                                            pass
                                    b64 = base64.b64encode(data).decode('utf-8')
                                    href = f"data:application/octet-stream;base64,{b64}"
                                    st.markdown(f"[Download original document]({href})")
                                except Exception as e:
                                    st.write("Could not load original document")

# Sidebar: tools
with st.sidebar:
    st.header("Tools & Settings")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.success("Conversation cleared")
    if st.button("Export metadata (CSV)"):
        try:
            meta_cur.execute("SELECT * FROM chunks")
            rows = meta_cur.fetchall()
            csv = "idx,doc_id,doc_name,chunk_id,start_char,end_char,snippet\n"
            for r in rows:
                csv += ",".join([str(x).replace(',',' ') if x is not None else '' for x in r]) + "\n"
            st.download_button("Download CSV", csv, file_name="kb_metadata.csv")
        except Exception as e:
            st.error("Failed to export metadata")
    st.markdown("---")
    st.write("Advanced libs available:")
    st.write(f"sentence-transformers: {SENTS_AVAILABLE}")
    st.write(f"faiss: {FAISS_AVAILABLE}")
    st.write(f"OCR: {OCR_AVAILABLE}")
    st.write(f"Encryption(Fernet): {CRYPTO_AVAILABLE}")

# Footer
st.markdown("---")
st.caption("Prototype — For production use, harden authentication, key management, and storage.")
