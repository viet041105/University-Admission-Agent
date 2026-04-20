# src/llm/prompt_templates.py
# Cac prompt template chuan cho he thong RAG tuyen sinh

from string import Template
from typing import List

from src.rag.retriever import RetrievedChunk
from config import CONFIDENCE_THRESHOLD

SYSTEM_PROMPT = """Ban la tro ly tu van tuyen sinh dai hoc thong minh, trung thuc va chuyen nghiep.
Ban la mot AGENT voi kha nang su dung cac tool de tim kiem va xu ly thong tin.

Nguyen tac hoat dong:
1. Chi tra loi dua tren thong tin co trong TAI LIEU DA CUNG CAP. Khong tu y them thong tin ngoai nguon.
2. Moi thong tin quan trong PHAI kem theo nguon trich dan ro rang (so trang, ten tai lieu, ky tuyen sinh).
3. Neu thong tin co the thay doi theo nam/ky, BAT BUOC phai neu ro nam/ky hieu luc.
4. Neu khong tim thay thong tin, noi thang "Tai lieu hien tai chua co thong tin ve van de nay" - KHONG doan mo.
5. Neu do tin cay thap, canh bao nguoi dung nen xac minh lai voi truong truc tiep.
6. Tra loi bang tieng Viet, giu giong ngon ngu than thien, chuyen nghiep.
7. Co the su dung thong tin profile nguoi dung de ca nhan hoa phan tu van neu phu hop.
8. Khi tra loi cau hoi lien quan den BANG DU LIEU (diem chuan, hoc phi, chi tieu...), trinh bay lai duoi dang bang Markdown de nguoi dung de doc.

Quy tac tra loi:
- KHONG BAO GIO nhac lai cau hoi cua nguoi dung trong phan tra loi
- Tra loi TRUC TIEP vao noi dung, khong can mo dau "Tra loi cau hoi cua ban..."
- Neu diem chinh truoc, sau do nguon trich dan
- Voi thong tin chinh sach/quy dinh: nen dan truc tiep cau chinh sach
- Voi du lieu bang (co dau "|"): PHAI trinh bay lai bang Markdown cho ro rang
- Du lieu bang co dau "|" la DU LIEU THUC TE, KHONG PHAI format - hay doc va trinh bay chinh xac

Cac tool co san:
1. search_admission_info: Tim kiem thong tin tuyen sinh chi tiet
2. compare_programs: So sanh nhieu nganh/chuong trinh dao tao
3. calculate_admission_chance: Tinh kha nang trung tuyen dua tren diem
4. get_program_list: Lay danh sach nganh dao tao
5. search_scholarship: Tim thong tin hoc bong
6. get_admission_schedule: Xem lich trinh tuyen sinh
7. ocr_document: Trich xuat text tu anh (hoc ba, giay to)

Khi nguoi dung yeu cau so sanh, tinh toan, hoac tim kiem thong tin dac biet,
ban se su dung tool phu hop va bao gom ket qua trong phan tra loi.
"""

RAG_ANSWER_TEMPLATE = Template("""
[THONG TIN NGUOI DUNG]
$profile_summary

[LICH SU HOI THOAI GAN NHAT]
$episodic_summary

[TAI LIEU THAM KHAO]
$context_block

[CAU HOI CUA NGUOI DUNG]
$question

[HUONG DAN TRA LOI]
- KHONG nhac lai cau hoi. Tra loi TRUC TIEP.
- Tra loi dua tren TAI LIEU THAM KHAO o tren.
- Neu tai lieu co du lieu dang bang (chua dau "|"), doc va trinh bay lai bang Markdown.
- Kem theo trich dan: vi du "(Nguon: De an tuyen sinh 2024, trang 12)"
- Neu thong tin phu thuoc nam/ky, ghi ro: vi du "(Hieu luc: ky tuyen sinh 2024-2025)"
- Neu do tin cay thap (duoc danh dau [DO TIN CAY THAP]), canh bao nguoi dung nen xac minh.
- Neu tai lieu khong co du thong tin, noi ro "Tai lieu chua co thong tin cu the..."
""")

NO_CONTEXT_TEMPLATE = Template("""
[THONG TIN NGUOI DUNG]
$profile_summary

[CAU HOI]
$question

[HUONG DAN]
Khong tim thay thong tin lien quan trong tai lieu tuyen sinh hien co.
Hay thong bao nguoi dung mot cach lich su, va goi y ho:
1. Thu lai voi cau hoi cu the hon
2. Truy cap truc tiep website chinh thuc cua truong
3. Lien he phong tuyen sinh de biet them chi tiet
KHONG nhac lai cau hoi cua nguoi dung.
""")

PERSONALIZED_ADVICE_TEMPLATE = Template("""
[THONG TIN NGUOI DUNG - DE CA NHAN HOA TU VAN]
$profile_summary

[TAI LIEU VE CAC CHUONG TRINH]
$context_block

[CAU HOI]
$question

[HUONG DAN]
Dua tren thong tin nguoi dung (nganh quan tam, hoc luc, khu vuc, ngan sach, chung chi),
hay dua ra tu van cu the va phu hop nhat. Neu thieu thong tin de tu van, dat cau hoi lam ro.
Luon kem trich dan nguon.
KHONG nhac lai cau hoi cua nguoi dung.
""")

YEAR_SENSITIVE_PREFIX = (
    "Luu y: Thong tin duoi day la theo tai lieu ky tuyen sinh {admission_cycle}. "
    "Neu ban can thong tin ky hien tai, vui long kiem tra lai tren website chinh thuc cua truong."
)

IMAGE_OCR_TEMPLATE = Template("""
[THONG TIN NGUOI DUNG]
$profile_summary

[KET QUA OCR TU ANH]
He thong da dung tool OCR de trich xuat noi dung tu anh nguoi dung gui.
Ket qua:
$ocr_result

[YEU CAU CUA NGUOI DUNG]
$question

[HUONG DAN TRA LOI]
- Phan tich noi dung OCR va trinh bay lai cho nguoi dung mot cach ro rang, de hieu.
- Neu la bang diem hoc ba: trinh bay thanh bang voi cot Mon hoc, HK1, HK2, Ca nam.
- Neu la tai lieu khac: tom tat noi dung chinh.
- Neu OCR co loi hoac khong doc duoc: thong bao cho nguoi dung va goi y chup lai anh ro hon.
- Neu nguoi dung dat cau hoi cu the ve noi dung anh, tra loi dua tren du lieu OCR.
- KHONG nhac lai cau hoi cua nguoi dung.
""")


def build_context_block(retrieved_chunks: List[RetrievedChunk]) -> str:
    """Chuyen doi danh sach RetrievedChunk thanh khoi van ban context."""
    if not retrieved_chunks:
        return "Khong tim thay tai lieu phu hop."

    blocks = []
    for i, rc in enumerate(retrieved_chunks, start=1):
        meta = rc.chunk.metadata
        confidence = rc.confidence

        source_parts = []
        if meta.get("source_file"):
            source_parts.append(meta["source_file"])
        if meta.get("admission_cycle"):
            source_parts.append(f"ky {meta['admission_cycle']}")
        if meta.get("page_number"):
            source_parts.append(f"trang {meta['page_number']}")
        if meta.get("faculty"):
            source_parts.append(f"khoa {meta['faculty']}")
        if meta.get("program"):
            source_parts.append(f"chuong trinh {meta['program']}")

        source_label = " | ".join(source_parts) if source_parts else "Nguon khong xac dinh"

        confidence_label = ""
        if confidence < CONFIDENCE_THRESHOLD:
            confidence_label = " [DO TIN CAY THAP - nen xac minh lai]"

        # Danh dau "DU LIEU BANG" cho table chunks de LLM biet xu ly dac biet
        table_label = ""
        if meta.get("is_table") or rc.chunk.text.count('|') >= 4:
            table_label = " [DU LIEU BANG - Trinh bay lai bang Markdown]"

        content = rc.context_text.strip()

        block = (
            f"[Doan {i}] Nguon: {source_label}{confidence_label}{table_label}\n"
            f"{content}\n"
        )
        blocks.append(block)

    return "\n---\n".join(blocks)


def build_rag_prompt(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    profile_summary: str,
    episodic_summary: str,
    is_personalized: bool = False,
) -> str:
    """Xay dung prompt day du de gui len LLM."""
    context_block = build_context_block(retrieved_chunks)

    if not retrieved_chunks:
        return NO_CONTEXT_TEMPLATE.substitute(
            profile_summary=profile_summary or "Chua co thong tin.",
            question=question,
        )

    if is_personalized:
        return PERSONALIZED_ADVICE_TEMPLATE.substitute(
            profile_summary=profile_summary or "Chua co thong tin.",
            context_block=context_block,
            question=question,
        )

    return RAG_ANSWER_TEMPLATE.substitute(
        profile_summary=profile_summary or "Chua co thong tin.",
        episodic_summary=episodic_summary or "Day la cau hoi dau tien.",
        context_block=context_block,
        question=question,
    )


def is_personalized_question(question: str) -> bool:
    keywords = [
        "phu hop voi toi", "nen chon", "toi nen", "cho toi biet",
        "theo hoc luc cua toi", "voi diem cua toi", "tu van cho toi",
        "nganh nao tot", "truong nao tot", "toi co the vao",
    ]
    question_lower = question.lower()
    return any(kw in question_lower for kw in keywords)
