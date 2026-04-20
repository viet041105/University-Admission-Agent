# src/llm/response_builder.py
# Xu ly va dinh dang phan tra loi cuoi cung

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from src.rag.retriever import RetrievedChunk
from config import CONFIDENCE_THRESHOLD, LOG_FORMAT, LOG_LEVEL

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


@dataclass
class Citation:
    index: int
    source_file: str
    page_number: Optional[int]
    admission_cycle: Optional[str]
    faculty: Optional[str]
    program: Optional[str]
    document_type: Optional[str]
    confidence: float = 1.0


@dataclass
class FinalResponse:
    answer_text: str
    citations: List[Citation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    has_low_confidence: bool = False
    has_year_sensitive_info: bool = False
    metadata: dict = field(default_factory=dict)


def _extract_citations(retrieved_chunks: List[RetrievedChunk]) -> List[Citation]:
    citations = []
    seen_sources = set()
    for i, rc in enumerate(retrieved_chunks, start=1):
        meta = rc.chunk.metadata
        source_file = meta.get("source_file") or "Khong xac dinh"
        page_number = meta.get("page_number")
        unique_key = f"{source_file}_{page_number}"
        if unique_key in seen_sources:
            continue
        seen_sources.add(unique_key)
        citations.append(Citation(
            index=i, source_file=source_file, page_number=page_number,
            admission_cycle=meta.get("admission_cycle"),
            faculty=meta.get("faculty"), program=meta.get("program"),
            document_type=meta.get("document_type"), confidence=rc.confidence,
        ))
    return citations


def _build_citation_text(citations: List[Citation]) -> str:
    if not citations:
        return ""
    lines = ["\n---\n📎 **Nguon tham khao:**"]
    for c in citations:
        parts = [f"**[{c.index}]**", f"`{c.source_file}`"]
        if c.page_number:
            parts.append(f"trang {c.page_number}")
        if c.admission_cycle:
            parts.append(f"kỳ {c.admission_cycle}")
        if c.document_type:
            parts.append(f"({c.document_type})")
        lines.append(" — ".join(parts))
    return "\n\n".join(lines)


def _detect_year_sensitive(retrieved_chunks: List[RetrievedChunk]) -> bool:
    cycles = set()
    for rc in retrieved_chunks:
        cycle = rc.chunk.metadata.get("admission_cycle")
        if cycle:
            cycles.add(cycle)
    return len(cycles) > 1


def _build_warnings(retrieved_chunks: List[RetrievedChunk], has_year_sensitive: bool) -> List[str]:
    warnings = []
    if not retrieved_chunks:
        warnings.append(
            "Khong tim thay tai lieu phu hop trong co so du lieu. "
            "Cau tra loi co the khong day du - vui long kiem tra website chinh thuc."
        )
    return warnings


def build_final_response(
    llm_answer: str,
    retrieved_chunks: List[RetrievedChunk],
    question: str = "",
) -> FinalResponse:
    """Tong hop phan tra loi cuoi cung tu LLM + retrieved context."""
    citations = _extract_citations(retrieved_chunks)
    has_year_sensitive = _detect_year_sensitive(retrieved_chunks)
    has_low_confidence = any(rc.confidence < CONFIDENCE_THRESHOLD for rc in retrieved_chunks)

    warnings = _build_warnings(retrieved_chunks, has_year_sensitive)

    answer_parts = [llm_answer]
    citation_block = _build_citation_text(citations)
    if citation_block:
        answer_parts.append(citation_block)

    full_answer = "\n".join(answer_parts)

    logger.info(
        f"Response built: {len(full_answer)} ky tu, "
        f"{len(citations)} citations, {len(warnings)} warnings"
    )

    return FinalResponse(
        answer_text=full_answer, citations=citations, warnings=warnings,
        has_low_confidence=has_low_confidence,
        has_year_sensitive_info=has_year_sensitive,
        metadata={"question": question, "num_sources": len(citations),
                   "num_chunks_retrieved": len(retrieved_chunks)},
    )


def format_for_display(response: FinalResponse) -> str:
    return response.answer_text
