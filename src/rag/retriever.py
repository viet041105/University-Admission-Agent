# src/rag/retriever.py
# Hybrid retrieval (FAISS dense + BM25 sparse) + Reranker + Parent fetch

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

_DOMAIN_SYNONYMS = {
    "học phí": ["chi phí", "học phí", "hoc phi", "phí"],
    "hoc phi": ["chi phí", "học phí", "hoc phi", "phí"],
    "điểm chuẩn": ["điểm trúng tuyển", "diem chuan", "điểm chuẩn"],
    "diem chuan": ["điểm trúng tuyển", "diem chuan", "điểm chuẩn"],
    "tuyển sinh": ["xét tuyển", "tuyen sinh", "tuyển sinh"],
    "tuyen sinh": ["xét tuyển", "tuyen sinh", "tuyển sinh"],
    "phương thức": ["hình thức", "cách thức", "phuong thuc"],
    "phuong thuc": ["hình thức", "cách thức", "phương thức"],
    "ngành": ["chuyên ngành", "ngành học", "nganh"],
    "nganh": ["chuyên ngành", "ngành học", "ngành"],
    "học bổng": ["hoc bong", "scholarship", "học bổng"],
    "hoc bong": ["học bổng", "scholarship"],
    "chính sách": ["quy định", "chinh sach"],
    "chinh sach": ["quy định", "chính sách"],
}

from src.rag.chunker import Chunk
from config import (
    DENSE_TOP_K,
    SPARSE_TOP_K,
    RERANK_TOP_K,
    HYBRID_ALPHA,
    CONFIDENCE_THRESHOLD,
    RERANKER_MODEL,
    LOG_FORMAT,
    LOG_LEVEL,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Mot chunk da duoc retrieve voi diem so va ngu canh mo rong."""
    chunk: Chunk
    parent_chunk: Optional[Chunk]
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    confidence: float = 1.0
    context_text: str = ""


# Reranker (singleton)
_reranker_model = None


def get_reranker():
    global _reranker_model
    if _reranker_model is None:
        logger.info(f"Dang load reranker: {RERANKER_MODEL}")
        try:
            from sentence_transformers import CrossEncoder
            _reranker_model = CrossEncoder(RERANKER_MODEL)
            logger.info("Reranker da san sang")
        except ImportError:
            raise ImportError("Thieu sentence-transformers: pip install sentence-transformers")
    return _reranker_model


def _dense_search(query, faiss_index, docstore, top_k=DENSE_TOP_K):
    from src.rag.indexer import embed_texts
    query_embedding = embed_texts([query])
    scores, indices = faiss_index.search(query_embedding, top_k)
    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        results.append((int(idx), float(score)))
    return results


from src.rag.indexer import _tokenize_vi


def _expand_query(query: str) -> str:
    query_lower = query.lower()
    expanded_parts = [query]
    for keyword, synonyms in _DOMAIN_SYNONYMS.items():
        if keyword in query_lower:
            expanded_parts.extend(synonyms)
    return " ".join(expanded_parts)


def _extract_year_from_query(query: str) -> Optional[int]:
    match = re.search(r"\b(20\d{2})\b", query)
    return int(match.group(1)) if match else None


def _sparse_search(query, bm25_index, top_k=SPARSE_TOP_K):
    expanded = _expand_query(query)
    tokens = _tokenize_vi(expanded)
    scores = bm25_index.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]
    return results


def _reciprocal_rank_fusion(dense_results, sparse_results, alpha=HYBRID_ALPHA, k=60):
    rrf_scores: Dict[int, float] = {}
    for rank, (idx, _) in enumerate(dense_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + alpha * (1.0 / (k + rank + 1))
    for rank, (idx, _) in enumerate(sparse_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1 - alpha) * (1.0 / (k + rank + 1))
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def _rerank(query, candidates, top_k=RERANK_TOP_K):
    if not candidates:
        return []
    reranker = get_reranker()
    pairs = [(query, chunk.text) for chunk, _ in candidates]
    scores = reranker.predict(pairs)
    reranked = [(chunk, float(score)) for (chunk, _), score in zip(candidates, scores)]
    reranked.sort(key=lambda x: x[1], reverse=True)
    return reranked[:top_k]


def _fetch_parent_context(chunk, parent_store):
    parent_id = chunk.parent_chunk_id
    if parent_id is None:
        return None
    return parent_store.get(parent_id)


def _is_table_query(query: str) -> bool:
    """Kiem tra xem query co lien quan den du lieu bang khong."""
    table_keywords = [
        "điểm chuẩn", "diem chuan", "điểm trúng tuyển", "diem trung tuyen",
        "học phí", "hoc phi", "chỉ tiêu", "chi tieu",
        "mã ngành", "ma nganh", "tổ hợp", "to hop",
        "bảng", "bang", "danh sách", "danh sach",
    ]
    q_lower = query.lower()
    return any(kw in q_lower for kw in table_keywords)


def _is_chunk_table_like(chunk) -> bool:
    """Kiem tra xem chunk co chua du lieu dang bang (pipe-separated) khong."""
    if chunk.metadata.get("is_table"):
        return True
    # Kiem tra co dong pipe-separated khong
    pipe_lines = [l for l in chunk.text.split('\n') if l.count('|') >= 2]
    return len(pipe_lines) >= 2


def _enrich_with_table_chunks(
    retrieved: List[RetrievedChunk],
    docstore,
    parent_store,
    query: str,
) -> List[RetrievedChunk]:
    """
    ✅ FIX CHINH: Sau khi retrieve, quet docstore de tim cac table chunks
    tu cung source file va inject vao ket qua.
    
    Van de: BM25/Dense khong rank table chunks cao vi chung chua so lieu
    thay vi van ban mo ta. Nhung khi query hoi ve diem chuan/hoc phi,
    nguoi dung can CHINH XAC du lieu trong bang.
    
    Giai phap: Tim tat ca chunks tu cung source file co chua pipe-separated
    data (dang bang) va them vao ket qua.
    """
    if not _is_table_query(query):
        return retrieved

    # Thu thap cac source file tu ket qua da retrieve
    retrieved_sources = set()
    retrieved_chunk_ids = set()
    for rc in retrieved:
        src = rc.chunk.metadata.get("source_file", "")
        if src:
            retrieved_sources.add(src)
        retrieved_chunk_ids.add(rc.chunk.chunk_id)

    if not retrieved_sources:
        return retrieved

    # Quet docstore tim table chunks tu cung source files
    table_chunks_to_add = []
    for idx, chunk in enumerate(docstore):
        if chunk.chunk_id in retrieved_chunk_ids:
            continue
        src = chunk.metadata.get("source_file", "")
        if src not in retrieved_sources:
            continue
        if _is_chunk_table_like(chunk):
            table_chunks_to_add.append(chunk)

    if not table_chunks_to_add:
        return retrieved

    logger.info(
        f"Table enrichment: them {len(table_chunks_to_add)} table chunks "
        f"tu {retrieved_sources}"
    )

    # Tao RetrievedChunk cho cac table chunks
    for chunk in table_chunks_to_add:
        parent = _fetch_parent_context(chunk, parent_store)
        # ✅ FIX QUAN TRONG: Dung chunk.text truc tiep cho table chunks
        # Vi parent.text thuong la doan gioi thieu (intro), KHONG phai du lieu bang
        # Table chunk text = "STT | Nganh | Ma nganh | Diem chuan" => day moi la du lieu can
        context_text = chunk.text
        rc = RetrievedChunk(
            chunk=chunk,
            parent_chunk=parent,
            dense_score=0.0,
            sparse_score=0.0,
            rerank_score=0.5,
            final_score=0.5,
            confidence=0.85,
            context_text=context_text,
        )
        retrieved.append(rc)

    return retrieved


def hybrid_retrieve(query, faiss_index, docstore, bm25_index, parent_store) -> List[RetrievedChunk]:
    """Pipeline retrieval day du voi table-aware enrichment."""
    logger.info(f"Bat dau hybrid retrieve cho query: {query[:80]}...")

    dense_results = _dense_search(query, faiss_index, docstore, top_k=DENSE_TOP_K)
    sparse_results = _sparse_search(query, bm25_index, top_k=SPARSE_TOP_K)
    fused = _reciprocal_rank_fusion(dense_results, sparse_results)

    dense_score_map = {idx: score for idx, score in dense_results}
    sparse_score_map = {idx: score for idx, score in sparse_results}
    chunk_id_to_idx: Dict[str, int] = {chunk.chunk_id: i for i, chunk in enumerate(docstore)}

    query_year = _extract_year_from_query(query)

    candidates: List[Tuple[Chunk, float]] = []
    for idx, rrf_score in fused:
        if idx < len(docstore):
            chunk = docstore[idx]
            score = rrf_score
            if query_year is not None:
                chunk_year = chunk.metadata.get("year")
                if chunk_year == query_year:
                    score *= 1.5
            candidates.append((chunk, score))

    reranked = _rerank(query, candidates, top_k=RERANK_TOP_K)

    max_bm25 = max((s for _, s in sparse_results), default=1.0)

    retrieved: List[RetrievedChunk] = []
    for chunk, rerank_score in reranked:
        parent = _fetch_parent_context(chunk, parent_store)
        doc_idx = chunk_id_to_idx.get(chunk.chunk_id, -1)
        d_score = dense_score_map.get(doc_idx, 0.0)
        s_score = sparse_score_map.get(doc_idx, 0.0) / max(max_bm25, 1.0)
        confidence = 1.0 / (1.0 + math.exp(-rerank_score))
        context_text = parent.text if parent else chunk.text

        rc = RetrievedChunk(
            chunk=chunk, parent_chunk=parent,
            dense_score=d_score, sparse_score=s_score,
            rerank_score=rerank_score, final_score=rerank_score,
            confidence=confidence, context_text=context_text,
        )
        retrieved.append(rc)

    # ✅ FIX: Enrich voi table chunks tu cung source file
    retrieved = _enrich_with_table_chunks(retrieved, docstore, parent_store, query)

    low_conf = [r for r in retrieved if r.confidence < CONFIDENCE_THRESHOLD]
    if low_conf:
        logger.info(f"{len(low_conf)} ket qua co confidence thap (<{CONFIDENCE_THRESHOLD}).")

    logger.info(f"Retrieval hoan tat: tra ve {len(retrieved)} chunks")
    return retrieved
