# src/rag/chunker.py
# Chia tai lieu thanh child chunk nho + parent chunk lon
# ✅ FIX: Table-aware chunking — KHONG BAO GIO cat ngang bang

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.rag.doc_parser import ParsedDocument, ParsedPage
from config import (
    CHILD_CHUNK_SIZE,
    CHILD_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
    PARENT_CHUNK_OVERLAP,
    SENTENCE_WINDOW_SIZE,
    LOG_FORMAT,
    LOG_LEVEL,
    METADATA_FIELDS,
)

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Mot doan van ban da duoc chia va gan metadata."""
    chunk_id: str
    text: str
    chunk_type: str             # "child" hoac "parent"
    parent_chunk_id: Optional[str]
    metadata: dict = field(default_factory=dict)


def _generate_chunk_id(text: str, prefix: str = "") -> str:
    content = prefix + text
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def _split_text_by_size(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """Chia text thanh cac doan theo kich thuoc ky tu voi overlap."""
    if not text or not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text]

    sentence_endings = re.compile(r"(?<=[.!?।\n])\s+")
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            search_region = text[start:end]
            best_split = end
            matches = list(sentence_endings.finditer(search_region))
            if matches:
                best_split = start + matches[-1].start() + 1
            end = best_split

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)

        new_start = end - chunk_overlap
        if new_start <= start:
            new_start = end
        start = new_start

    return chunks


def _split_into_sentences(text: str) -> List[str]:
    """Tach text thanh danh sach cau."""
    sentence_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z\u00C0-\u024F\u1EA0-\u1EF9])")
    sentences = sentence_pattern.split(text)
    if len(sentences) <= 1:
        sentences = [s.strip() for s in text.split("\n") if s.strip()]
    return [s.strip() for s in sentences if s.strip()]


def _build_metadata(
    base_metadata: dict,
    chunk_id: str,
    parent_chunk_id: Optional[str],
    page_number: Optional[int] = None,
    chunk_type: str = "child",
    is_table: bool = False,
) -> dict:
    """Tao metadata day du cho mot chunk."""
    meta = {k: None for k in METADATA_FIELDS}
    for key in METADATA_FIELDS:
        if key in base_metadata:
            meta[key] = base_metadata[key]
    meta["chunk_id"] = chunk_id
    meta["parent_chunk_id"] = parent_chunk_id
    meta["confidence"] = base_metadata.get("confidence", 1.0)
    meta["is_table"] = is_table  # ✅ MỚI: Đánh dấu chunk chứa bảng
    if page_number is not None:
        meta["page_number"] = page_number
    return meta


# ---------------------------------------------------------------------------
# ✅ MỚI: Tach text thanh segments (text thuong vs bang)
# ---------------------------------------------------------------------------

# Pattern 1: Markdown table voi caption [BẢNG:...] tu pdfplumber extract_tables()
_MD_TABLE_PATTERN = re.compile(
    r'(\[BẢNG[^\]]*\]\n\|.+?\|(?:\n\|.+?\|)*)',
    re.DOTALL
)


def _is_pipe_table_line(line: str) -> bool:
    """Kiem tra xem dong nay co phai hang bang pipe-separated khong.
    
    Mot dong duoc coi la hang bang neu:
    - Co it nhat 2 dau "|" (tuc co it nhat 2 cot)
    - Khong phai dong rong
    
    Vi du: "1 | Công Nghệ Thông Tin | 7480201 | A00, A01 | 23"
    """
    stripped = line.strip()
    if not stripped:
        return False
    return stripped.count('|') >= 2


def _split_into_text_and_tables(text: str) -> List[dict]:
    """
    Tach text thanh cac segment: text thuong va bang.
    
    Phat hien bang theo 2 cach:
    1. Markdown table voi caption [BẢNG:...] (tu pdfplumber extract_tables)
    2. Cac dong lien tiep chua "|" (tu pymupdf blocks extraction)
    
    Returns:
        List[{"type": "text"|"table", "content": str}]
    """
    segments = []
    
    # Buoc 1: Tim tat ca Markdown tables co caption [BẢNG:]
    md_matches = list(_MD_TABLE_PATTERN.finditer(text))
    
    if md_matches:
        last_end = 0
        for match in md_matches:
            before = text[last_end:match.start()].strip()
            if before:
                segments.append({"type": "text", "content": before})
            segments.append({"type": "table", "content": match.group(0).strip()})
            last_end = match.end()
        after = text[last_end:].strip()
        if after:
            segments.append({"type": "text", "content": after})
        return segments
    
    # Buoc 2: Khong co [BẢNG:] → quet cac dong pipe-separated lien tiep
    lines = text.split('\n')
    current_text_lines = []
    current_table_lines = []
    
    for line in lines:
        if _is_pipe_table_line(line):
            current_table_lines.append(line)
        else:
            # Neu dang co cac dong bang tich luy
            if len(current_table_lines) >= 2:
                # Luu text truoc do
                if current_text_lines:
                    segments.append({"type": "text", "content": "\n".join(current_text_lines)})
                    current_text_lines = []
                # Luu nhom dong bang
                segments.append({"type": "table", "content": "\n".join(current_table_lines)})
                current_table_lines = []
            elif current_table_lines:
                # Chi co 1 dong pipe-separated => coi la text thuong
                current_text_lines.extend(current_table_lines)
                current_table_lines = []
            
            current_text_lines.append(line)
    
    # Xu ly phan con lai
    if len(current_table_lines) >= 2:
        if current_text_lines:
            segments.append({"type": "text", "content": "\n".join(current_text_lines)})
        segments.append({"type": "table", "content": "\n".join(current_table_lines)})
    else:
        if current_table_lines:
            current_text_lines.extend(current_table_lines)
        if current_text_lines:
            segments.append({"type": "text", "content": "\n".join(current_text_lines)})
    
    # Neu khong co segment nao, tra ve nguyen text
    if not segments:
        segments.append({"type": "text", "content": text})
    
    return segments


# ---------------------------------------------------------------------------
# Ham tao parent chunk
# ---------------------------------------------------------------------------

def _create_parent_chunks(
    pages: List[ParsedPage],
    base_metadata: dict,
) -> List[Chunk]:
    """
    Tao cac parent chunk lon tu danh sach trang.
    ✅ FIX: Su dung table-aware splitting de khong cat ngang bang.
    """
    full_text = "\n\n".join(
        f"[Trang {p.page_number}]\n{p.text}"
        for p in pages
        if p.text
    )

    # Tach thanh segments
    segments = _split_into_text_and_tables(full_text)

    parent_chunks = []
    current_text = ""

    for seg in segments:
        if seg["type"] == "table":
            # Neu dang co text tich luy, chia no truoc
            if current_text.strip():
                for piece in _split_text_by_size(current_text, PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP):
                    chunk_id = _generate_chunk_id(piece, prefix="parent:")
                    meta = _build_metadata(base_metadata, chunk_id, None, chunk_type="parent")
                    parent_chunks.append(Chunk(
                        chunk_id=chunk_id, text=piece,
                        chunk_type="parent", parent_chunk_id=None, metadata=meta,
                    ))
                current_text = ""

            # Bang: giu nguyen lam 1 parent chunk rieng
            table_text = seg["content"]
            chunk_id = _generate_chunk_id(table_text, prefix="parent:")
            meta = _build_metadata(base_metadata, chunk_id, None, chunk_type="parent", is_table=True)
            parent_chunks.append(Chunk(
                chunk_id=chunk_id, text=table_text,
                chunk_type="parent", parent_chunk_id=None, metadata=meta,
            ))
        else:
            current_text += "\n\n" + seg["content"]

    # Text con lai cuoi cung
    if current_text.strip():
        for piece in _split_text_by_size(current_text, PARENT_CHUNK_SIZE, PARENT_CHUNK_OVERLAP):
            chunk_id = _generate_chunk_id(piece, prefix="parent:")
            meta = _build_metadata(base_metadata, chunk_id, None, chunk_type="parent")
            parent_chunks.append(Chunk(
                chunk_id=chunk_id, text=piece,
                chunk_type="parent", parent_chunk_id=None, metadata=meta,
            ))

    return parent_chunks


# ---------------------------------------------------------------------------
# Ham tao child chunk
# ---------------------------------------------------------------------------

def _create_child_chunks(
    page: ParsedPage,
    parent_chunk_id: str,
    base_metadata: dict,
) -> List[Chunk]:
    """
    Tao cac child chunk nho tu mot trang.
    ✅ FIX: Table-aware — giu nguyen bang lam 1 chunk, khong cat ngang.
    """
    text = page.text
    if not text:
        return []

    # Tach thanh segments: text thuong vs bang
    segments = _split_into_text_and_tables(text)

    child_texts_with_meta = []  # List[(text, is_table)]
    for seg in segments:
        content = seg["content"].strip()
        if not content:
            continue

        if seg["type"] == "table":
            # ✅ Bang: LUON giu nguyen, khong cat
            child_texts_with_meta.append((content, True))
        else:
            # Text thuong: chunk binh thuong
            if len(content) <= CHILD_CHUNK_SIZE:
                child_texts_with_meta.append((content, False))
            else:
                for piece in _split_text_by_size(content, CHILD_CHUNK_SIZE, CHILD_CHUNK_OVERLAP):
                    child_texts_with_meta.append((piece, False))

    child_chunks = []
    for child_text, is_table in child_texts_with_meta:
        chunk_id = _generate_chunk_id(child_text, prefix="child:")
        meta = _build_metadata(
            base_metadata=base_metadata,
            chunk_id=chunk_id,
            parent_chunk_id=parent_chunk_id,
            page_number=page.page_number,
            chunk_type="child",
            is_table=is_table,
        )
        child_chunks.append(Chunk(
            chunk_id=chunk_id,
            text=child_text,
            chunk_type="child",
            parent_chunk_id=parent_chunk_id,
            metadata=meta,
        ))

    return child_chunks


# ---------------------------------------------------------------------------
# Sentence-window chunks (cho policy/chinh sach)
# ---------------------------------------------------------------------------

def _create_sentence_window_chunks(
    page: ParsedPage,
    parent_chunk_id: str,
    base_metadata: dict,
    window_size: int = SENTENCE_WINDOW_SIZE,
) -> List[Chunk]:
    """Tao cac chunk kieu 'sentence window'."""
    sentences = _split_into_sentences(page.text)
    if not sentences:
        return []

    chunks = []
    for i, sentence in enumerate(sentences):
        if not sentence.strip():
            continue
        start = max(0, i - window_size)
        end = min(len(sentences), i + window_size + 1)
        context_window = " ".join(sentences[start:end])

        chunk_id = _generate_chunk_id(sentence, prefix="window:")
        meta = _build_metadata(
            base_metadata=base_metadata,
            chunk_id=chunk_id,
            parent_chunk_id=parent_chunk_id,
            page_number=page.page_number,
            chunk_type="child",
        )
        meta["sentence_window_context"] = context_window
        meta["sentence_index"] = i

        chunks.append(Chunk(
            chunk_id=chunk_id,
            text=sentence,
            chunk_type="child",
            parent_chunk_id=parent_chunk_id,
            metadata=meta,
        ))

    return chunks


# ---------------------------------------------------------------------------
# Ham chinh
# ---------------------------------------------------------------------------

def chunk_document(
    parsed_doc: ParsedDocument,
    use_sentence_window: bool = False,
) -> Tuple[List[Chunk], List[Chunk]]:
    """Chia mot ParsedDocument thanh cap (parent_chunks, child_chunks)."""
    base_metadata = parsed_doc.metadata.copy()
    pages = parsed_doc.pages

    if not pages:
        logger.warning(f"Tai lieu khong co trang: {parsed_doc.source_doc.file_name}")
        return [], []

    parent_chunks = _create_parent_chunks(pages, base_metadata)
    logger.debug(f"Da tao {len(parent_chunks)} parent chunks")

    parent_chunk_id_for_pages = []
    if parent_chunks:
        pages_per_parent = max(1, len(pages) // len(parent_chunks))
        for i, _ in enumerate(pages):
            parent_idx = min(i // pages_per_parent, len(parent_chunks) - 1)
            parent_chunk_id_for_pages.append(parent_chunks[parent_idx].chunk_id)
    else:
        parent_chunk_id_for_pages = ["no_parent"] * len(pages)

    child_chunks: List[Chunk] = []
    for i, page in enumerate(pages):
        parent_id = parent_chunk_id_for_pages[i]
        if use_sentence_window:
            page_chunks = _create_sentence_window_chunks(page, parent_id, base_metadata)
        else:
            page_chunks = _create_child_chunks(page, parent_id, base_metadata)
        child_chunks.extend(page_chunks)

    # Log thong ke bang
    table_chunks = [c for c in child_chunks if c.metadata.get("is_table")]
    logger.info(
        f"Chunk xong [{parsed_doc.source_doc.file_name}]: "
        f"{len(parent_chunks)} parent, {len(child_chunks)} child "
        f"(trong do {len(table_chunks)} table chunks)"
    )

    return parent_chunks, child_chunks


def chunk_all_documents(
    parsed_docs: List[ParsedDocument],
    use_sentence_window: bool = False,
) -> Tuple[List[Chunk], List[Chunk]]:
    """Chunk toan bo danh sach ParsedDocument."""
    all_parents: List[Chunk] = []
    all_children: List[Chunk] = []

    for doc in parsed_docs:
        parents, children = chunk_document(doc, use_sentence_window)
        all_parents.extend(parents)
        all_children.extend(children)

    logger.info(
        f"Tong chunk: {len(all_parents)} parent, {len(all_children)} child "
        f"tu {len(parsed_docs)} tai lieu"
    )
    return all_parents, all_children
