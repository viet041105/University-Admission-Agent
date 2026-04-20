# src/rag/doc_loader.py
# Load file PDF va TXT tu thu muc data/
# Nhiem vu: quet thu muc, doc noi dung raw, tra ve danh sach RawDocument

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from config import DATA_DIR, LOG_FORMAT, LOG_LEVEL

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


@dataclass
class RawDocument:
    """Dai dien mot file tai lieu chua qua xu ly."""
    file_path: str
    file_name: str
    file_type: str              # "pdf" hoac "txt"
    raw_bytes: Optional[bytes]
    raw_text: Optional[str]
    size_bytes: int
    metadata: dict = field(default_factory=dict)


def _extract_metadata_from_filename(file_name: str, file_path: Path = None) -> dict:
    """
    Quet ten file VA cac thu muc cha de suy ra metadata ban dau.
    """
    metadata = {
        "year": None,
        "admission_cycle": None,
        "campus": None,
        "document_type": None,
        "source_file": file_name,
    }

    search_parts = [file_name]
    if file_path is not None:
        search_parts.extend(p.name for p in file_path.parents)

    combined = " ".join(search_parts)
    combined_lower = combined.lower()

    year_match = re.search(r"\b(20\d{2})\b", combined)
    if year_match:
        yr = int(year_match.group(1))
        metadata["year"] = yr
        metadata["admission_cycle"] = f"{yr}-{yr + 1}"

    if any(k in combined_lower for k in ["ha noi", "ha_noi", "hanoi", "hà nội"]):
        metadata["campus"] = "Ha Noi"
    elif any(k in combined_lower for k in ["hcm", "tphcm", "sai gon", "ho chi minh", "hồ chí minh"]):
        metadata["campus"] = "TP.HCM"
    elif any(k in combined_lower for k in ["da nang", "da_nang", "đà nẵng"]):
        metadata["campus"] = "Da Nang"

    name_lower = file_name.lower()
    if any(k in name_lower for k in ["de an", "đề án", "de_an"]):
        metadata["document_type"] = "De an tuyen sinh"
    elif any(k in name_lower for k in ["diem chuan", "điểm chuẩn", "diem-chuan"]):
        metadata["document_type"] = "Diem chuan"
    elif any(k in name_lower for k in ["hoc phi", "học phí", "hoc-phi"]):
        metadata["document_type"] = "Hoc phi"
    elif any(k in name_lower for k in ["phuong thuc", "phương thức", "phuong-thuc"]):
        metadata["document_type"] = "Phuong thuc tuyen sinh"
    elif any(k in name_lower for k in ["chinh sach", "chính sách", "chinh-sach"]):
        metadata["document_type"] = "Chinh sach"
    elif any(k in name_lower for k in ["nganh", "ngành"]):
        metadata["document_type"] = "Thong tin nganh"
    elif any(k in name_lower for k in ["thong bao", "thông báo", "thong-bao"]):
        metadata["document_type"] = "Thong bao"
    elif "faq" in name_lower:
        metadata["document_type"] = "FAQ"
    elif "hieu truong" in name_lower or "hieu-truong" in name_lower:
        metadata["document_type"] = "Thong tin truong"
    elif "lien he" in name_lower or "lien-he" in name_lower:
        metadata["document_type"] = "Lien he"
    else:
        if file_path is not None and file_path.parent != file_path.parent.parent:
            metadata["document_type"] = file_path.parent.name.replace("-", " ").replace("_", " ").title()
        else:
            metadata["document_type"] = "Tai lieu tuyen sinh"

    return metadata


def _load_txt_file(file_path: Path) -> Optional[str]:
    """Doc noi dung mot file TXT."""
    encodings = ["utf-8", "utf-8-sig", "cp1258", "latin-1"]
    for enc in encodings:
        try:
            text = file_path.read_text(encoding=enc)
            logger.debug(f"Doc TXT thanh cong [{enc}]: {file_path.name}")
            return text
        except (UnicodeDecodeError, ValueError):
            continue
    logger.warning(f"Khong the doc file TXT (thu het encoding): {file_path.name}")
    return None


def _load_pdf_bytes(file_path: Path) -> Optional[bytes]:
    """Doc noi dung binary cua file PDF."""
    try:
        return file_path.read_bytes()
    except OSError as e:
        logger.warning(f"Khong the doc file PDF: {file_path.name} | Loi: {e}")
        return None


def load_documents(data_dir: Path = DATA_DIR) -> List[RawDocument]:
    """Quet toan bo thu muc data_dir, load tat ca file PDF va TXT."""
    if not data_dir.exists():
        logger.error(f"Thu muc khong ton tai: {data_dir}")
        return []

    supported_extensions = {".pdf", ".txt"}
    all_files = [
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in supported_extensions
    ]

    if not all_files:
        logger.warning(f"Khong tim thay file PDF/TXT trong: {data_dir}")
        return []

    logger.info(f"Tim thay {len(all_files)} file trong {data_dir}")

    documents: List[RawDocument] = []
    for file_path in sorted(all_files):
        ext = file_path.suffix.lower()
        file_name = file_path.name
        size_bytes = file_path.stat().st_size
        metadata = _extract_metadata_from_filename(file_name, file_path=file_path)

        if ext == ".txt":
            raw_text = _load_txt_file(file_path)
            if raw_text is None:
                continue
            doc = RawDocument(
                file_path=str(file_path), file_name=file_name, file_type="txt",
                raw_bytes=None, raw_text=raw_text, size_bytes=size_bytes, metadata=metadata,
            )
        elif ext == ".pdf":
            raw_bytes = _load_pdf_bytes(file_path)
            if raw_bytes is None:
                continue
            doc = RawDocument(
                file_path=str(file_path), file_name=file_name, file_type="pdf",
                raw_bytes=raw_bytes, raw_text=None, size_bytes=size_bytes, metadata=metadata,
            )
        else:
            continue

        documents.append(doc)
        logger.info(f"Loaded: {file_name} ({size_bytes / 1024:.1f} KB, type={ext})")

    logger.info(f"Tong so tai lieu da load: {len(documents)}")
    return documents
