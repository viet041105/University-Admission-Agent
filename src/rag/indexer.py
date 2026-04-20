# src/rag/indexer.py
# Embed child chunks va luu vao FAISS index + BM25 index

import logging
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.rag.chunker import Chunk
from config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    FAISS_DOCSTORE_PATH,
    BM25_INDEX_PATH,
    PARENT_STORE_PATH,
    LOG_FORMAT,
    LOG_LEVEL,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

_embedding_model = None


def get_embedding_model():
    """Tra ve embedding model da khoi tao (singleton)."""
    global _embedding_model
    if _embedding_model is None:
        print(
            f"[indexer] Dang load embedding model: {EMBEDDING_MODEL}\n"
            f"[indexer] Lan dau chay se download ~420MB, vui long cho...",
            flush=True,
        )
        logger.info(f"Dang load embedding model: {EMBEDDING_MODEL}")
        try:
            from sentence_transformers import SentenceTransformer
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
            print("[indexer] Embedding model da san sang!", flush=True)
            logger.info("Embedding model da san sang")
        except ImportError:
            raise ImportError(
                "Thieu thu vien sentence-transformers. "
                "Cai bang: pip install sentence-transformers"
            )
    return _embedding_model


def embed_texts(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Chuyen doi danh sach text thanh ma tran embedding."""
    model = get_embedding_model()
    logger.info(f"Dang embed {len(texts)} texts, batch_size={batch_size}")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(embeddings: np.ndarray):
    """Tao FAISS index tu ma tran embedding."""
    try:
        import faiss
    except ImportError:
        raise ImportError("Thieu faiss: pip install faiss-cpu")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.info(f"FAISS index da tao: {index.ntotal} vectors, dim={dim}")
    return index


def save_faiss_index(index, index_path: Path = FAISS_INDEX_PATH) -> None:
    try:
        import faiss
    except ImportError:
        raise ImportError("Thieu faiss: pip install faiss-cpu")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    logger.info(f"FAISS index da luu: {index_path}")


def load_faiss_index(index_path: Path = FAISS_INDEX_PATH):
    try:
        import faiss
    except ImportError:
        raise ImportError("Thieu faiss: pip install faiss-cpu")
    if not index_path.exists():
        logger.warning(f"FAISS index chua ton tai: {index_path}")
        return None
    index = faiss.read_index(str(index_path))
    logger.info(f"FAISS index da load: {index.ntotal} vectors tu {index_path}")
    return index


# ---------------------------------------------------------------------------
# Docstore
# ---------------------------------------------------------------------------

def save_docstore(chunks: List[Chunk], docstore_path: Path = FAISS_DOCSTORE_PATH) -> None:
    docstore_path.parent.mkdir(parents=True, exist_ok=True)
    with open(docstore_path, "wb") as f:
        pickle.dump(chunks, f)
    logger.info(f"Docstore da luu: {len(chunks)} chunks -> {docstore_path}")


def load_docstore(docstore_path: Path = FAISS_DOCSTORE_PATH) -> Optional[List[Chunk]]:
    if not docstore_path.exists():
        logger.warning(f"Docstore chua ton tai: {docstore_path}")
        return None
    with open(docstore_path, "rb") as f:
        chunks = pickle.load(f)
    logger.info(f"Docstore da load: {len(chunks)} chunks")
    return chunks


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------

_VI_STOPWORDS = {
    "là", "và", "của", "có", "được", "cho", "các", "một", "những",
    "này", "đã", "với", "trong", "để", "theo", "từ", "đến", "khi",
    "thì", "còn", "về", "hay", "hoặc", "nhưng", "mà", "nếu",
    "bao", "nhiêu", "gì", "nào", "sao", "bao nhiêu",
    "rất", "cũng", "đều", "vẫn", "sẽ", "đang",
    "tôi", "tui", "mình", "em", "bạn", "anh", "chị",
    "ơi", "ạ", "nhé", "nha", "vậy", "thế",
}


def _tokenize_vi(text: str) -> List[str]:
    """Tokenize tieng Viet voi bigram."""
    text = text.lower()
    raw_tokens = re.findall(r"[a-z0-9\u00c0-\u024f\u1ea0-\u1ef9]+", text)
    tokens = [t for t in raw_tokens if t not in _VI_STOPWORDS]
    bigrams = [
        f"{tokens[i]}_{tokens[i+1]}"
        for i in range(len(tokens) - 1)
    ]
    return tokens + bigrams


def build_bm25_index(chunks: List[Chunk]):
    """Tao BM25 index tu danh sach chunk."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        raise ImportError("Thieu rank_bm25: pip install rank-bm25")

    tokenized_corpus = [_tokenize_vi(chunk.text) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    logger.info(f"BM25 index da tao: {len(chunks)} documents")
    return bm25


def save_bm25_index(bm25, bm25_path: Path = BM25_INDEX_PATH) -> None:
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    logger.info(f"BM25 index da luu: {bm25_path}")


def load_bm25_index(bm25_path: Path = BM25_INDEX_PATH):
    if not bm25_path.exists():
        logger.warning(f"BM25 index chua ton tai: {bm25_path}")
        return None
    with open(bm25_path, "rb") as f:
        bm25 = pickle.load(f)
    logger.info(f"BM25 index da load tu {bm25_path}")
    return bm25


# ---------------------------------------------------------------------------
# Parent store
# ---------------------------------------------------------------------------

def save_parent_store(parent_chunks: List[Chunk], parent_store_path: Path = PARENT_STORE_PATH) -> None:
    parent_dict: Dict[str, Chunk] = {c.chunk_id: c for c in parent_chunks}
    parent_store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(parent_store_path, "wb") as f:
        pickle.dump(parent_dict, f)
    logger.info(f"Parent store da luu: {len(parent_dict)} parents -> {parent_store_path}")


def load_parent_store(parent_store_path: Path = PARENT_STORE_PATH) -> Optional[Dict[str, Chunk]]:
    if not parent_store_path.exists():
        logger.warning(f"Parent store chua ton tai: {parent_store_path}")
        return None
    with open(parent_store_path, "rb") as f:
        parent_dict = pickle.load(f)
    logger.info(f"Parent store da load: {len(parent_dict)} parents")
    return parent_dict


# ---------------------------------------------------------------------------
# Ham chinh
# ---------------------------------------------------------------------------

def build_and_save_all_indexes(child_chunks: List[Chunk], parent_chunks: List[Chunk]) -> None:
    """Pipeline day du: embed → FAISS → BM25 → save."""
    if not child_chunks:
        logger.error("Khong co child chunk de index.")
        return

    texts = [chunk.text for chunk in child_chunks]
    embeddings = embed_texts(texts)

    faiss_index = build_faiss_index(embeddings)
    save_faiss_index(faiss_index)
    save_docstore(child_chunks)

    bm25_index = build_bm25_index(child_chunks)
    save_bm25_index(bm25_index)
    save_parent_store(parent_chunks)

    logger.info(
        f"Build index hoan tat: "
        f"{len(child_chunks)} child chunks, "
        f"{len(parent_chunks)} parent chunks"
    )


def load_all_indexes():
    """Load tat ca cac index da luu."""
    faiss_index = load_faiss_index()
    docstore = load_docstore()
    bm25_index = load_bm25_index()
    parent_store = load_parent_store()
    return faiss_index, docstore, bm25_index, parent_store
