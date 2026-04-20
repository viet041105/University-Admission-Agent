# src/rag/doc_parser.py
# Parse noi dung tu RawDocument thanh ParsedDocument (text sach)
# Su dung pdfplumber lam primary parser, pymupdf lam fallback
# ✅ FIX: Convert bang sang Markdown table format de RAG retrieve tot hon

import io
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.rag.doc_loader import RawDocument
from config import LOG_FORMAT, LOG_LEVEL

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


@dataclass
class ParsedPage:
    """Noi dung da parse cua mot trang trong tai lieu."""
    page_number: int
    text: str
    has_table: bool = False


@dataclass
class ParsedDocument:
    """Tai lieu da duoc parse hoan toan."""
    source_doc: RawDocument
    pages: List[ParsedPage]
    full_text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Cac ham lam sach text
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Lam sach text raw sau khi trich xuat."""
    if not text:
        return ""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return text.strip()


# ---------------------------------------------------------------------------
# ✅ MỚI: Format bang thanh Markdown table
# ---------------------------------------------------------------------------

def _format_table_as_markdown(table_data: list) -> str:
    """
    Convert bang tu pdfplumber (list of lists) thanh Markdown table.
    
    Truoc: " | ".join(row) → text thuan, mat cau truc
    Sau: Markdown table voi header, separator, va data rows
    
    Dieu nay giup:
    1. Giu nguyen cau truc hang/cot khi chunking
    2. LLM hieu duoc day la bang, khong phai text thuong
    3. BM25/FAISS retrieve chinh xac hon vi cau truc ro rang
    """
    if not table_data:
        return ""

    # Loc bo cac row hoan toan rong
    cleaned_rows = []
    for row in table_data:
        # Thay the \n, \r trong text cua cac cell de Markdown khong bi vo table 
        cells = [re.sub(r'\s+', ' ', str(cell)).strip() if cell else "" for cell in row]
        if any(c for c in cells):  # Chi giu row co it nhat 1 cell khac rong
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 1:
        return ""

    # Xac dinh so cot toi da
    max_cols = max(len(row) for row in cleaned_rows)

    # Pad cac row thieu cot
    for i in range(len(cleaned_rows)):
        while len(cleaned_rows[i]) < max_cols:
            cleaned_rows[i].append("")

    # Row dau tien lam header
    header = cleaned_rows[0]
    md_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]

    # Cac row con lai la data
    for row in cleaned_rows[1:]:
        md_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(md_lines)


def _generate_table_caption(table_data: list, page_number: int, file_name: str = "") -> str:
    """
    Tao caption mo ta ngan gon cho bang.
    Caption giup BM25 match duoc query lien quan den noi dung bang.
    
    Vi du: [BẢNG: Trang 5 - 12 hàng x 4 cột - Ngành, Mã ngành, Điểm chuẩn, Chỉ tiêu]
    """
    if not table_data or len(table_data) < 1:
        return f"[BẢNG (Tài liệu {file_name}): Trang {page_number}]"

    num_rows = len(table_data)
    num_cols = max(len(row) for row in table_data) if table_data else 0

    # Lay ten cac cot tu header (row dau tien)
    header_cells = [re.sub(r'\s+', ' ', str(cell)).strip() for cell in table_data[0] if cell and str(cell).strip()]
    header_preview = ", ".join(header_cells[:5])  # Toi da 5 cot
    if len(header_cells) > 5:
        header_preview += "..."

    if header_preview:
        return f"[BẢNG (Tài liệu: {file_name}): Trang {page_number} - {num_rows} hàng x {num_cols} cột - {header_preview}]"
    else:
        return f"[BẢNG (Tài liệu: {file_name}): Trang {page_number} - {num_rows} hàng x {num_cols} cột]"


# ---------------------------------------------------------------------------
# Parser cho PDF
# ---------------------------------------------------------------------------

def _extract_text_from_blocks(raw_bytes: bytes, page_index: int) -> str:
    """
    Dung pymupdf blocks de extract TOAN BO text ke ca text trong bang.
    
    Phuong phap nay doc theo vi tri x,y nen khong bo sot text o bat ky vi tri nao.
    Blocks trong cung 1 hang (y tuong tu) duoc gom lai va sort theo x de tao dung thu tu doc.
    """
    try:
        import fitz
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        page = doc[page_index]
        blocks = page.get_text("blocks")
        doc.close()

        if not blocks:
            return ""

        # Chi lay text blocks (btype=0)
        text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]
        if not text_blocks:
            return ""

        # Gom blocks co cung y-level vao cung hang (tolerance 10px)
        Y_TOLERANCE = 10
        rows_map: dict = {}
        for b in sorted(text_blocks, key=lambda x: x[1]):
            x0, y0, x1, y1, text, bno, btype = b
            # Xoa newline noi bo block de khong bi vo hang
            text = re.sub(r'\s+', ' ', text).strip()
            if not text:
                continue
            # Tim hang phu hop
            found_row = None
            for row_y in rows_map:
                if abs(y0 - row_y) <= Y_TOLERANCE:
                    found_row = row_y
                    break
            if found_row is None:
                rows_map[y0] = []
                found_row = y0
            rows_map[found_row].append((x0, text))

        if not rows_map:
            return ""

        # Sort moi hang theo x, noi cac cell bang dau phan cach ro rang
        lines = []
        for row_y in sorted(rows_map.keys()):
            cells = sorted(rows_map[row_y], key=lambda c: c[0])
            # Neu co nhieu cells (>1) => co the la hang bang => dung " | " de phan cach
            if len(cells) > 1:
                line = " | ".join(c[1] for c in cells)
            else:
                line = cells[0][1]
            lines.append(line)

        return "\n".join(lines)

    except Exception as e:
        logger.debug(f"pymupdf blocks extraction that bai: {e}")
        return ""


def _parse_pdf_with_pdfplumber(raw_bytes: bytes, file_name: str) -> Optional[List[ParsedPage]]:
    """
    Parse PDF dung chien luoc ket hop:
    - Text extraction: pymupdf blocks (nhanh, lay duoc ca text trong bang)
    - Table detection: pdfplumber extract_tables() (phat hien bang co border)
    
    Ket qua: text day du + bang Markdown chinh xac.
    """
    try:
        import pdfplumber
    except ImportError:
        logger.warning("pdfplumber chua duoc cai. Cai bang: pip install pdfplumber")
        return None

    pages: List[ParsedPage] = []
    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                # ✅ CHINH SACH MOI: Dung pymupdf blocks cho text extraction
                # Vi extract_text() thong thuong bo sot text bang co x,y phan tan
                text = _extract_text_from_blocks(raw_bytes, i - 1)

                # Fallback sang pdfplumber extract_text neu pymupdf tra ve rong
                if not text.strip():
                    text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""

                text = _clean_text(text)

                # Phat hien bang vector (co duong ke border) bang pdfplumber
                # Timeout-safe: chi goi extract_tables cho trang co the co bang
                tables = []
                try:
                    tables = page.extract_tables() or []
                except Exception as te:
                    logger.debug(f"extract_tables loi trang {i}: {te}")

                has_table = len(tables) > 0

                if has_table:
                    # Format bang vector sang Markdown
                    table_blocks = []
                    for table in tables:
                        caption = _generate_table_caption(table, i, file_name)
                        md_table = _format_table_as_markdown(table)
                        if md_table:
                            table_blocks.append(f"\n\n{caption}\n{md_table}")
                    if table_blocks:
                        text = text + "\n".join(table_blocks)
                else:
                    # Khong co bang vector: kiem tra xem text co chua cau truc bang khong
                    # (dua tren so cot "|" trong dong)
                    pipe_lines = [l for l in text.split('\n') if l.count('|') >= 2]
                    if pipe_lines:
                        has_table = True
                        logger.info(f"  Trang {i}: Phat hien {len(pipe_lines)} dong co cau truc bang tu blocks")

                pages.append(ParsedPage(
                    page_number=i,
                    text=text,
                    has_table=has_table,
                ))

        logger.debug(f"pdfplumber: parse xong {len(pages)} trang")
        return pages

    except Exception as e:
        logger.warning(f"pdfplumber that bai: {e}")
        return None


def _parse_pdf_with_pymupdf(raw_bytes: bytes) -> Optional[List[ParsedPage]]:
    """Parse PDF dung pymupdf (fallback)."""
    try:
        import fitz
    except ImportError:
        logger.warning("pymupdf chua duoc cai. Cai bang: pip install pymupdf")
        return None

    pages: List[ParsedPage] = []
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        for i in range(len(doc)):
            page = doc[i]
            text = page.get_text("text") or ""
            text = _clean_text(text)
            pages.append(ParsedPage(
                page_number=i + 1,
                text=text,
                has_table=False,
            ))
        doc.close()
        logger.debug(f"pymupdf fallback: parse xong {len(pages)} trang")
        return pages

    except Exception as e:
        logger.warning(f"pymupdf fallback that bai: {e}")
        return None


def _parse_pdf(raw_bytes: bytes, file_name: str) -> List[ParsedPage]:
    """Parse PDF voi chien luoc: thu pdfplumber truoc, fallback sang pymupdf."""
    pages = _parse_pdf_with_pdfplumber(raw_bytes, file_name)
    if pages is not None:
        return pages

    logger.info(f"Chay fallback pymupdf cho: {file_name}")
    pages = _parse_pdf_with_pymupdf(raw_bytes)
    if pages is not None:
        return pages

    logger.error(f"Khong the parse PDF: {file_name}")
    return []


# ---------------------------------------------------------------------------
# Parser cho TXT
# ---------------------------------------------------------------------------

def _parse_txt(raw_text: str) -> List[ParsedPage]:
    """Chia text TXT thanh cac 'trang' ao."""
    raw_pages = raw_text.split("\f")
    if len(raw_pages) == 1:
        lines = raw_text.split("\n")
        chunk_size = 80
        raw_pages = [
            "\n".join(lines[i:i + chunk_size])
            for i in range(0, len(lines), chunk_size)
        ]

    pages: List[ParsedPage] = []
    for i, page_text in enumerate(raw_pages, start=1):
        cleaned = _clean_text(page_text)
        if cleaned:
            pages.append(ParsedPage(
                page_number=i,
                text=cleaned,
                has_table=False,
            ))

    logger.debug(f"TXT: chia thanh {len(pages)} trang ao")
    return pages


# ---------------------------------------------------------------------------
# Ham chinh
# ---------------------------------------------------------------------------

def parse_document(raw_doc: RawDocument) -> Optional[ParsedDocument]:
    """Parse mot RawDocument thanh ParsedDocument."""
    logger.info(f"Dang parse: {raw_doc.file_name}")

    if raw_doc.file_type == "pdf":
        if raw_doc.raw_bytes is None:
            logger.error(f"PDF khong co raw_bytes: {raw_doc.file_name}")
            return None
        pages = _parse_pdf(raw_doc.raw_bytes, raw_doc.file_name)
    elif raw_doc.file_type == "txt":
        if raw_doc.raw_text is None:
            logger.error(f"TXT khong co raw_text: {raw_doc.file_name}")
            return None
        pages = _parse_txt(raw_doc.raw_text)
    else:
        logger.error(f"Loai file khong ho tro: {raw_doc.file_type}")
        return None

    if not pages:
        logger.warning(f"Parse xong nhung khong co noi dung: {raw_doc.file_name}")
        return None

    full_text = "\n\n".join(
        f"[Trang {p.page_number}]\n{p.text}"
        for p in pages
        if p.text
    )

    logger.info(
        f"Parse thanh cong: {raw_doc.file_name} | "
        f"{len(pages)} trang | {len(full_text)} ky tu"
    )

    return ParsedDocument(
        source_doc=raw_doc,
        pages=pages,
        full_text=full_text,
        metadata=raw_doc.metadata.copy(),
    )


def parse_all_documents(raw_docs: List[RawDocument]) -> List[ParsedDocument]:
    """Parse toan bo danh sach RawDocument."""
    parsed_docs = []
    for raw_doc in raw_docs:
        parsed = parse_document(raw_doc)
        if parsed is not None:
            parsed_docs.append(parsed)
    logger.info(f"Parse tong cong: {len(parsed_docs)}/{len(raw_docs)} tai lieu thanh cong")
    return parsed_docs
