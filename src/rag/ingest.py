# src/rag/ingest.py
# Ingest module — contains get_ingest_status for use by app.py
# and run_ingest for the CLI entry point

import argparse
import gc
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from config import (
    DATA_DIR,
    INDEX_DIR,
    EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    FAISS_DOCSTORE_PATH,
    BM25_INDEX_PATH,
    PARENT_STORE_PATH,
    LOG_FORMAT,
    LOG_LEVEL,
)

_log_handler = logging.StreamHandler(sys.stdout)
_log_handler.setLevel(logging.DEBUG)
_log_handler.setFormatter(logging.Formatter(LOG_FORMAT))

logging.root.handlers.clear()
logging.root.addHandler(_log_handler)
logging.root.setLevel(LOG_LEVEL)

logger = logging.getLogger(__name__)


def _step(msg: str) -> None:
    line = f"\n{'='*60}\n{msg}\n{'='*60}"
    print(line, flush=True)
    logger.info(msg)


PROCESSED_REGISTRY_PATH = INDEX_DIR / "processed_files.json"

_FAISS_TMP = INDEX_DIR / "faiss_child.index.tmp"
_DOCSTORE_TMP = INDEX_DIR / "faiss_docstore.pkl.tmp"
_PARENT_TMP = INDEX_DIR / "parent_store.pkl.tmp"
_BM25_TMP = INDEX_DIR / "bm25_index.pkl.tmp"


def _file_hash(file_path: Path) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _load_registry() -> Dict[str, str]:
    if not PROCESSED_REGISTRY_PATH.exists():
        return {}
    try:
        with open(PROCESSED_REGISTRY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(registry: Dict[str, str]) -> None:
    PROCESSED_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


def _find_files_to_process(all_files, registry, force):
    if force:
        return list(all_files)
    to_process = []
    for fp in all_files:
        key = str(fp)
        current_hash = _file_hash(fp)
        if registry.get(key) != current_hash:
            to_process.append(fp)
    return to_process


def _atomic_replace(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))


def _cleanup_tmp_files() -> None:
    for tmp in [_FAISS_TMP, _DOCSTORE_TMP, _PARENT_TMP, _BM25_TMP]:
        if tmp.exists():
            tmp.unlink()


def _load_existing_state():
    import pickle
    import faiss

    faiss_index = None
    child_chunks = []
    parent_store = {}

    if FAISS_INDEX_PATH.exists():
        faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
        logger.info(f"Load FAISS hien tai: {faiss_index.ntotal} vectors")

    if FAISS_DOCSTORE_PATH.exists():
        with open(FAISS_DOCSTORE_PATH, "rb") as f:
            child_chunks = pickle.load(f)
        logger.info(f"Load docstore hien tai: {len(child_chunks)} chunks")

    if PARENT_STORE_PATH.exists():
        with open(PARENT_STORE_PATH, "rb") as f:
            parent_store = pickle.load(f)
        logger.info(f"Load parent store hien tai: {len(parent_store)} parents")

    return faiss_index, child_chunks, parent_store


def _embed_and_add_to_faiss(faiss_index, new_child_chunks, embed_batch_size=32):
    from src.rag.indexer import get_embedding_model

    model = get_embedding_model()
    total = len(new_child_chunks)

    for batch_start in range(0, total, embed_batch_size):
        batch_end = min(batch_start + embed_batch_size, total)
        batch_chunks = new_child_chunks[batch_start:batch_end]
        batch_texts = [c.text for c in batch_chunks]

        print(f"  [embed] batch {batch_start + 1}-{batch_end} / {total}", flush=True)

        embeddings = model.encode(
            batch_texts, batch_size=embed_batch_size,
            show_progress_bar=False, normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        faiss_index.add(embeddings)
        del embeddings, batch_texts
        gc.collect()

    logger.info(f"  Embed + add FAISS xong: {total} chunks moi, tong {faiss_index.ntotal} vectors")


def _atomic_save_all(faiss_index, all_child_chunks, all_parent_store):
    import pickle
    import faiss

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    try:
        faiss.write_index(faiss_index, str(_FAISS_TMP))
        with open(_DOCSTORE_TMP, "wb") as f:
            pickle.dump(all_child_chunks, f)
        with open(_PARENT_TMP, "wb") as f:
            pickle.dump(all_parent_store, f)
        _atomic_replace(_FAISS_TMP, FAISS_INDEX_PATH)
        _atomic_replace(_DOCSTORE_TMP, FAISS_DOCSTORE_PATH)
        _atomic_replace(_PARENT_TMP, PARENT_STORE_PATH)
        logger.info(f"  Atomic save thanh cong: {faiss_index.ntotal} vectors")
    except Exception as e:
        logger.error(f"  Atomic save that bai: {e}")
        _cleanup_tmp_files()
        raise


def _rebuild_bm25(all_child_chunks):
    from src.rag.indexer import build_bm25_index
    import pickle

    logger.info(f"Rebuilding BM25 tu {len(all_child_chunks)} chunks...")
    bm25 = build_bm25_index(all_child_chunks)
    with open(_BM25_TMP, "wb") as f:
        pickle.dump(bm25, f)
    _atomic_replace(_BM25_TMP, BM25_INDEX_PATH)
    del bm25
    gc.collect()
    logger.info("BM25 rebuild xong.")


def _process_single_file(file_path, faiss_index, existing_child_ids):
    from src.rag.doc_loader import RawDocument, _extract_metadata_from_filename, _load_txt_file, _load_pdf_bytes
    from src.rag.doc_parser import parse_all_documents
    from src.rag.chunker import chunk_all_documents

    ext = file_path.suffix.lower()
    file_name = file_path.name
    size_bytes = file_path.stat().st_size
    metadata = _extract_metadata_from_filename(file_name, file_path=file_path)

    if ext == ".pdf":
        raw_bytes = _load_pdf_bytes(file_path)
        if raw_bytes is None:
            return [], []
        doc = RawDocument(
            file_path=str(file_path), file_name=file_name, file_type="pdf",
            raw_bytes=raw_bytes, raw_text=None, size_bytes=size_bytes, metadata=metadata,
        )
    elif ext == ".txt":
        raw_text = _load_txt_file(file_path)
        if raw_text is None:
            return [], []
        doc = RawDocument(
            file_path=str(file_path), file_name=file_name, file_type="txt",
            raw_bytes=None, raw_text=raw_text, size_bytes=size_bytes, metadata=metadata,
        )
    else:
        return [], []

    raw_docs = [doc]
    parsed_docs = parse_all_documents(raw_docs)
    if not parsed_docs:
        return [], []

    parent_chunks, child_chunks = chunk_all_documents(parsed_docs)
    new_children = [c for c in child_chunks if c.chunk_id not in existing_child_ids]
    new_parents = [c for c in parent_chunks if c.chunk_id not in existing_child_ids]

    logger.info(
        f"  Chunk: {len(new_children)} child moi, "
        f"{len(new_parents)} parent moi"
    )

    del parsed_docs, raw_docs
    gc.collect()
    return new_children, new_parents


def run_ingest(force_rebuild=False, embed_batch_size=16):
    import faiss

    _cleanup_tmp_files()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    supported = {".pdf", ".txt"}
    all_files = sorted([
        p for p in DATA_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in supported
    ])

    if not all_files:
        logger.error(f"Khong tim thay file PDF/TXT trong: {DATA_DIR}")
        return False

    print(f"[ingest] Tim thay {len(all_files)} file trong {DATA_DIR}", flush=True)

    registry = _load_registry()
    files_to_process = _find_files_to_process(all_files, registry, force=force_rebuild)

    if not files_to_process:
        logger.info("Tat ca file da duoc index.")
        return True

    print(f"[ingest] Can xu ly: {len(files_to_process)} / {len(all_files)} file", flush=True)

    if force_rebuild:
        for p in [FAISS_INDEX_PATH, FAISS_DOCSTORE_PATH, PARENT_STORE_PATH, BM25_INDEX_PATH]:
            if p.exists():
                p.unlink()
        faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        all_child_chunks = []
        all_parent_store = {}
    else:
        faiss_index, all_child_chunks, all_parent_store = _load_existing_state()
        if faiss_index is None:
            faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)

    existing_child_ids: Set[str] = {c.chunk_id for c in all_child_chunks}
    successfully_processed: List[Path] = []

    for i, file_path in enumerate(files_to_process, 1):
        print(f"[ingest] [{i}/{len(files_to_process)}] {file_path.name}", flush=True)

        try:
            new_children, new_parents = _process_single_file(
                file_path, faiss_index, existing_child_ids
            )

            if not new_children:
                successfully_processed.append(file_path)
                continue

            _embed_and_add_to_faiss(faiss_index, new_children, embed_batch_size=embed_batch_size)

            all_child_chunks.extend(new_children)
            for p in new_parents:
                all_parent_store[p.chunk_id] = p

            existing_child_ids.update(c.chunk_id for c in new_children)
            del new_children, new_parents
            gc.collect()

            successfully_processed.append(file_path)

        except Exception as e:
            logger.error(f"  Loi khi xu ly {file_path.name}: {e}")
            gc.collect()
            continue

    if not successfully_processed:
        logger.error("Khong xu ly duoc bat ky file nao.")
        return False

    print("[ingest] Dang luu index xuong disk...", flush=True)
    try:
        _atomic_save_all(faiss_index, all_child_chunks, all_parent_store)
    except Exception as e:
        logger.error(f"Luu index that bai: {e}")
        return False

    del faiss_index
    gc.collect()

    print("[ingest] Dang rebuild BM25...", flush=True)
    try:
        _rebuild_bm25(all_child_chunks)
    except Exception as e:
        logger.error(f"Rebuild BM25 that bai: {e}")
        return False

    del all_child_chunks, all_parent_store
    gc.collect()

    for fp in successfully_processed:
        registry[str(fp)] = _file_hash(fp)
    _save_registry(registry)

    logger.info(
        f"\nIngest hoan tat!"
        f"\n  File xu ly: {len(successfully_processed)}"
        f"\n  Index tai: {INDEX_DIR}"
    )
    return True


def get_ingest_status() -> dict:
    """Tra ve trang thai index hien tai."""
    registry = _load_registry()
    supported = {".pdf", ".txt"}
    all_files = [
        p for p in DATA_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in supported
    ] if DATA_DIR.exists() else []

    unindexed = [fp for fp in all_files if registry.get(str(fp)) != _file_hash(fp)]
    index_ready = all(p.exists() for p in [
        FAISS_INDEX_PATH, FAISS_DOCSTORE_PATH, BM25_INDEX_PATH, PARENT_STORE_PATH
    ])

    return {
        "index_ready": index_ready,
        "total_files_in_data": len(all_files),
        "total_indexed_files": len(registry),
        "unindexed_files": [fp.name for fp in unindexed],
        "has_unindexed": len(unindexed) > 0,
    }
