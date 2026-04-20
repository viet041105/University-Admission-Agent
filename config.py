# config.py
# Cau hinh chung cho toan bo he thong RAG Tuyen Sinh
# Moi tham so quan trong deu dat o day de de thay doi ma khong can sua code logic

import os
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Duong dan
# ---------------------------------------------------------------------------

# Thu muc goc cua du an
BASE_DIR = Path(__file__).parent

# Thu muc chua cac file PDF/TXT tuyen sinh
DATA_DIR = BASE_DIR / "data"

# Thu muc luu FAISS index va BM25 index
INDEX_DIR = BASE_DIR / "index"

# Thu muc luu cac file memory (profile, episodic)
MEMORY_DIR = BASE_DIR / "memory"

# Tao cac thu muc neu chua ton tai
for _dir in [DATA_DIR, INDEX_DIR, MEMORY_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# OpenRouter / LLM
# ---------------------------------------------------------------------------

OPENROUTER_API_KEY = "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"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Model NVIDIA Nemotron Super qua OpenRouter
LLM_MODEL = "nvidia/llama-3.1-nemotron-70b-instruct"

# Tham so sinh van ban
LLM_TEMPERATURE = 0.1       # Thap de tra loi chinh xac, it sang tao
LLM_MAX_TOKENS = 1024       # Do dai toi da cua phan tra loi

# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

# Model embedding ho tro tieng Viet, chay local hoan toan
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Kich thuoc vector embedding (phu thuoc model, khong sua tay)
EMBEDDING_DIM = 768

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

# Child chunk: nho, dung de retrieval chinh xac
CHILD_CHUNK_SIZE = 300       # don vi: token/ky tu
CHILD_CHUNK_OVERLAP = 50

# Parent chunk: lon, cung cap ngu canh day du cho LLM
PARENT_CHUNK_SIZE = 1200
PARENT_CHUNK_OVERLAP = 100

# So cau trong sentence-window (cho policy question)
SENTENCE_WINDOW_SIZE = 3

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

# So luong ket qua lay ra truoc khi rerank
DENSE_TOP_K = 15             # FAISS dense retrieval (tang len de co nhieu candidate)
SPARSE_TOP_K = 15            # BM25 sparse retrieval (tang len de co nhieu candidate)

# So luong giu lai sau khi rerank
RERANK_TOP_K = 5

# Trong so trong hybrid fusion (0=chi BM25, 1=chi dense)
HYBRID_ALPHA = 0.5           # Can bang dense va sparse (sparse da duoc cai thien voi bigram)

# Nguong confidence de canh bao nguoi dung can xac minh
CONFIDENCE_THRESHOLD = 0.35

# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------

RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # Multilingual, ho tro tieng Viet

# ---------------------------------------------------------------------------
# FAISS Index
# ---------------------------------------------------------------------------

FAISS_INDEX_PATH = INDEX_DIR / "faiss_child.index"
FAISS_DOCSTORE_PATH = INDEX_DIR / "faiss_docstore.pkl"
BM25_INDEX_PATH = INDEX_DIR / "bm25_index.pkl"
PARENT_STORE_PATH = INDEX_DIR / "parent_store.pkl"

# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

# File luu profile nguoi dung (persistent giua cac session)
PROFILE_MEMORY_PATH = MEMORY_DIR / "user_profile.json"

# File luu episodic memory (cac cuoc hoi thoai da qua)
EPISODIC_MEMORY_PATH = MEMORY_DIR / "episodic_memory.json"

# SQLite database cho memory (thay the JSON files)
MEMORY_DB_PATH = MEMORY_DIR / "memory.db"

# So luong turns giu lai trong short-term memory (trong 1 session)
SHORT_TERM_MAX_TURNS = 50

# So luong episodic entries toi da giu lai
EPISODIC_MAX_ENTRIES = 100

# ---------------------------------------------------------------------------
# Metadata fields
# ---------------------------------------------------------------------------

# Cac truong metadata cho moi chunk tai lieu
# Dung de filter va hien thi trong citation
METADATA_FIELDS = [
    "year",             # Nam tai lieu (vd: 2024)
    "admission_cycle",  # Ky tuyen sinh (vd: "2024-2025")
    "campus",           # Co so (vd: "Ha Noi", "TP.HCM", "Da Nang")
    "faculty",          # Khoa / Vien (vd: "Cong nghe thong tin")
    "program",          # Chuong trinh (vd: "Ky su", "Cu nhan", "Lien ket quoc te")
    "document_type",    # Loai tai lieu (vd: "De an tuyen sinh", "Thong bao", "FAQ")
    "effective_date",   # Ngay hieu luc
    "source_url",       # URL nguon goc (neu co)
    "confidence",       # Do tin cay cua chunk (float 0-1)
    "source_file",      # Ten file goc
    "chunk_id",         # ID dinh danh chunk
    "parent_chunk_id",  # ID cua parent chunk tuong ung
]

# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

APP_TITLE = "Tu Van Tuyen Sinh AI"
APP_ICON = "🎓"
APP_DESCRIPTION = "Chatbot tu van tuyen sinh dai hoc, tra loi chinh xac tu tai lieu chinh thuc."

# ---------------------------------------------------------------------------
# FastAPI Backend
# ---------------------------------------------------------------------------

API_HOST = "0.0.0.0"
API_PORT = 8000
API_CORS_ORIGINS = ["*"]   # Cho phep moi origin (dev). Production nen gioi han.

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

