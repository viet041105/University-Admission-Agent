# src/engine/chatbot.py
# Orchestrator chinh - ket noi toan bo pipeline RAG + Agent tools

import json
import logging
import re
from typing import Generator, List, Optional, Tuple

from config import LOG_FORMAT, LOG_LEVEL
from src.rag.indexer import load_all_indexes
from src.rag.retriever import hybrid_retrieve, RetrievedChunk
from src.memory.memory import MemoryManager
from src.llm.prompt_templates import build_rag_prompt, is_personalized_question, IMAGE_OCR_TEMPLATE
from src.llm.llm_chain import call_llm, call_llm_streaming
from src.llm.response_builder import build_final_response, format_for_display, FinalResponse
from src.mcp.mcp_client import call_ocr_mcp

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Agent Tool Detection — phat hien intent de goi tool phu hop
# ---------------------------------------------------------------------------

_TOOL_PATTERNS = [
    {
        "name": "compare_programs",
        "patterns": [
            r"so sánh.*(ngành|chương trình|chuyên ngành)",
            r"(ngành|chương trình).*(khác nhau|giống nhau|so với)",
            r"compare.*program",
        ],
        "extract": lambda q: _extract_program_names(q),
    },
    {
        "name": "calculate_admission",
        "patterns": [
            r"(điểm|diem).*(tôi|mình|em|của tôi).*(đỗ|đậu|trúng tuyển|vào được)",
            r"(tôi|mình|em).*(được|đỗ|đậu|trúng tuyển).*không",
            r"khả năng.*(trúng tuyển|đỗ|đậu)",
            r"(\d+[\.,]?\d*)\s*điểm.*(vào|đỗ|đậu)",
        ],
        "extract": lambda q: _extract_admission_params(q),
    },
    {
        "name": "get_program_list",
        "patterns": [
            r"(danh sách|liệt kê|có những|các).*ngành",
            r"(ngành|chuyên ngành).*nào",
            r"trường.*đào tạo.*(gì|nào)",
        ],
        "extract": lambda q: {"faculty": _extract_faculty(q)},
    },
    {
        "name": "search_scholarship",
        "patterns": [
            r"học bổng",
            r"hoc bong",
            r"giảm.*học phí",
            r"hỗ trợ.*tài chính",
            r"scholarship",
            r"miễn.*học phí",
        ],
        "extract": lambda q: {"criteria": q},
    },
    {
        "name": "get_schedule",
        "patterns": [
            r"(lịch|thời gian|khi nào|deadline|hạn).*tuyển sinh",
            r"(nộp hồ sơ|đăng ký|ghi danh).*khi nào",
            r"tuyển sinh.*khi nào",
        ],
        "extract": lambda q: {"year": _extract_year(q)},
    },
]


def _extract_program_names(query: str) -> dict:
    """Trich xuat ten chuong trinh tu cau hoi so sanh."""
    # Tim tat ca ten nganh sau "so sanh", "nganh", "va", "voi"
    programs = re.findall(
        r'(?:ngành|chuyên ngành|chương trình)\s+([^,\.\?!]+)',
        query, re.IGNORECASE
    )
    if not programs:
        # Fallback: lay toan bo cau hoi
        return {"program_names": query}
    return {"program_names": ", ".join(p.strip() for p in programs)}


def _extract_admission_params(query: str) -> dict:
    """Trich xuat diem so va nganh tu cau hoi tinh kha nang trung tuyen."""
    score_match = re.search(r'(\d+[\.,]?\d*)\s*(?:điểm|diem)', query)
    score = score_match.group(1).replace(',', '.') if score_match else "0"

    program_match = re.search(
        r'(?:ngành|nganh|vào|vao)\s+(.+?)(?:\s+(?:được|duoc|không|khong|với|voi)|\?|$)',
        query, re.IGNORECASE
    )
    program = program_match.group(1).strip() if program_match else query

    method = "thpt"
    if any(kw in query.lower() for kw in ["học bạ", "hoc ba"]):
        method = "hoc_ba"
    elif any(kw in query.lower() for kw in ["đánh giá năng lực", "dgnl"]):
        method = "dgnl"

    return {"program": program, "score": score, "method": method, "year": _extract_year(query)}


def _extract_faculty(query: str) -> str:
    """Trich xuat ten khoa."""
    match = re.search(r'(?:khoa|faculty)\s+(.+?)(?:\s+|$|\?)', query, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _extract_year(query: str) -> str:
    """Trich xuat nam tu cau hoi."""
    match = re.search(r'\b(20\d{2})\b', query)
    return match.group(1) if match else "2025"


def _detect_tool_intent(question: str) -> Optional[Tuple[str, dict]]:
    """
    Phat hien intent cua cau hoi de quyet dinh goi tool nao.
    Returns: (tool_name, arguments) hoac None neu khong match.
    """
    q_lower = question.lower()
    for tool_def in _TOOL_PATTERNS:
        for pattern in tool_def["patterns"]:
            if re.search(pattern, q_lower, re.IGNORECASE):
                args = tool_def["extract"](question)
                logger.info(f"Tool intent detected: {tool_def['name']} -> {args}")
                return (tool_def["name"], args)
    return None


def _call_agent_tool(tool_name: str, arguments: dict) -> str:
    """Goi tool va tra ve ket qua dang text."""
    from src.mcp.mcp_client import (
        call_compare_programs, call_calculate_admission,
        call_get_programs, call_search_scholarship, call_get_schedule,
    )

    try:
        if tool_name == "compare_programs":
            result = call_compare_programs(arguments.get("program_names", ""))
        elif tool_name == "calculate_admission":
            result = call_calculate_admission(
                program=arguments.get("program", ""),
                score=arguments.get("score", "0"),
                method=arguments.get("method", "thpt"),
                year=arguments.get("year", "2024"),
            )
        elif tool_name == "get_program_list":
            result = call_get_programs(arguments.get("faculty", ""))
        elif tool_name == "search_scholarship":
            result = call_search_scholarship(arguments.get("criteria", ""))
        elif tool_name == "get_schedule":
            result = call_get_schedule(arguments.get("year", "2025"))
        else:
            return ""

        return json.dumps(result, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"Tool {tool_name} that bai: {e}")
        return ""


# ---------------------------------------------------------------------------
# ChatbotEngine — Core orchestrator
# ---------------------------------------------------------------------------

class ChatbotEngine:
    """Engine trung tam cua chatbot tuyen sinh.
    
    Ho tro 2 che do:
    1. RAG thuong: retrieve -> LLM generate
    2. Agent mode: detect intent -> call tool -> enrich context -> LLM generate
    """

    def __init__(self):
        self.memory = MemoryManager()
        self.faiss_index = None
        self.docstore = None
        self.bm25_index = None
        self.parent_store = None
        self._is_ready = False
        logger.info("ChatbotEngine da khoi tao (chua load index)")

    def initialize(self) -> bool:
        """Load index tu disk vao RAM."""
        fi, ds, bm25, ps = load_all_indexes()

        if not all([fi, ds, bm25, ps]):
            logger.warning("Index chua co san. Hay chay: python ingest.py")
            self._is_ready = False
            return False

        self.faiss_index = fi
        self.docstore = ds
        self.bm25_index = bm25
        self.parent_store = ps
        self._is_ready = True

        logger.info(
            "Index da load thanh cong: %d vectors | %d chunks | %d parents",
            fi.ntotal, len(ds), len(ps),
        )

        # Pre-load ML models
        logger.info("Dang pre-load Embedding & Reranker models...")
        try:
            from src.rag.indexer import get_embedding_model
            from src.rag.retriever import get_reranker
            get_embedding_model()
            get_reranker()
            logger.info("Hoan tat nap Models vao bo nho!")
        except Exception as e:
            logger.warning("Khong the pre-load models: %s", e)

        return True

    def reload_index(self) -> bool:
        logger.info("Dang reload index tu disk...")
        self._is_ready = False
        self.faiss_index = None
        self.docstore = None
        self.bm25_index = None
        self.parent_store = None
        return self.initialize()

    def is_ready(self) -> bool:
        return self._is_ready

    def _get_tool_context(self, question: str) -> str:
        """Phat hien intent va goi tool neu can, tra ve context bo sung."""
        intent = _detect_tool_intent(question)
        if intent is None:
            return ""
        
        tool_name, args = intent
        logger.info(f"Agent mode: calling tool '{tool_name}'")
        tool_result = _call_agent_tool(tool_name, args)
        
        if tool_result:
            return (
                f"\n\n[KET QUA TU AGENT TOOL: {tool_name}]\n"
                f"{tool_result}\n"
                f"[HET KET QUA TOOL]\n"
            )
        return ""

    def chat(self, question: str) -> FinalResponse:
        if not self._is_ready:
            raise RuntimeError("Engine chua san sang. Chay `python ingest.py` truoc.")

        logger.info("Xu ly cau hoi: %s", question[:80])
        self.memory.add_user_message(question)
        memory_context = self.memory.get_full_context()

        retrieved: List[RetrievedChunk] = hybrid_retrieve(
            query=question,
            faiss_index=self.faiss_index,
            docstore=self.docstore,
            bm25_index=self.bm25_index,
            parent_store=self.parent_store,
        )

        personalized = is_personalized_question(question)
        prompt = build_rag_prompt(
            question=question,
            retrieved_chunks=retrieved,
            profile_summary=memory_context["profile_summary"],
            episodic_summary=memory_context["episodic_summary"],
            is_personalized=personalized,
        )

        # Agent tool enrichment
        tool_context = self._get_tool_context(question)
        if tool_context:
            prompt = prompt + tool_context

        llm_answer = call_llm(user_prompt=prompt, chat_history=memory_context["chat_history"])
        response = build_final_response(llm_answer=llm_answer, retrieved_chunks=retrieved, question=question)
        self.memory.add_assistant_message(message=response.answer_text, question=question)

        logger.info("Da tra loi xong: %d ky tu", len(response.answer_text))
        return response

    def chat_streaming(self, question: str) -> Tuple[Generator[str, None, None], List[RetrievedChunk]]:
        if not self._is_ready:
            raise RuntimeError("Engine chua san sang. Chay `python ingest.py` truoc.")

        self.memory.add_user_message(question)
        memory_context = self.memory.get_full_context()

        retrieved: List[RetrievedChunk] = hybrid_retrieve(
            query=question,
            faiss_index=self.faiss_index,
            docstore=self.docstore,
            bm25_index=self.bm25_index,
            parent_store=self.parent_store,
        )

        personalized = is_personalized_question(question)
        prompt = build_rag_prompt(
            question=question,
            retrieved_chunks=retrieved,
            profile_summary=memory_context["profile_summary"],
            episodic_summary=memory_context["episodic_summary"],
            is_personalized=personalized,
        )

        # Agent tool enrichment
        tool_context = self._get_tool_context(question)
        if tool_context:
            prompt = prompt + tool_context

        stream_gen = call_llm_streaming(user_prompt=prompt, chat_history=memory_context["chat_history"])
        return stream_gen, retrieved

    def finalize_streaming_response(self, full_text: str, retrieved_chunks: List[RetrievedChunk], question: str) -> FinalResponse:
        response = build_final_response(llm_answer=full_text, retrieved_chunks=retrieved_chunks, question=question)
        self.memory.add_assistant_message(message=full_text, question=question)
        return response

    def chat_with_image(self, image_path: str, question: str = "") -> FinalResponse:
        logger.info("Goi OCR tool cho anh: %s", image_path)
        ocr_result = call_ocr_mcp(image_path)
        ocr_text = json.dumps(ocr_result, ensure_ascii=False, indent=2)

        if not question:
            question = "Hãy phân tích và trình bày nội dung đã trích xuất từ ảnh."

        memory_context = self.memory.get_full_context()
        prompt = IMAGE_OCR_TEMPLATE.substitute(
            profile_summary=memory_context["profile_summary"] or "Chua co thong tin.",
            ocr_result=ocr_text,
            question=question,
        )

        self.memory.add_user_message(question)
        llm_answer = call_llm(user_prompt=prompt, chat_history=memory_context["chat_history"])

        response = FinalResponse(
            answer_text=llm_answer, citations=[], warnings=[],
            metadata={"question": question, "ocr_result": ocr_result},
        )
        self.memory.add_assistant_message(message=llm_answer, question=question)
        return response

    def chat_with_image_streaming(self, image_path: str, question: str = "") -> tuple:
        logger.info("Goi OCR tool (streaming) cho anh: %s", image_path)
        ocr_result = call_ocr_mcp(image_path)
        ocr_text = json.dumps(ocr_result, ensure_ascii=False, indent=2)

        if not question:
            question = "Hãy phân tích và trình bày nội dung đã trích xuất từ ảnh."

        memory_context = self.memory.get_full_context()
        prompt = IMAGE_OCR_TEMPLATE.substitute(
            profile_summary=memory_context["profile_summary"] or "Chua co thong tin.",
            ocr_result=ocr_text,
            question=question,
        )

        self.memory.add_user_message(question)
        stream_gen = call_llm_streaming(user_prompt=prompt, chat_history=memory_context["chat_history"])
        return ocr_result, stream_gen

    def clear_session(self) -> None:
        self.memory.clear_session()

    def reset_profile(self) -> None:
        self.memory.profile.reset()

    def get_profile_summary(self) -> str:
        return self.memory.profile.get_profile_summary()

    def get_index_stats(self) -> dict:
        if not self._is_ready:
            return {"status": "Chua khoi tao"}
        return {
            "status": "San sang",
            "total_vectors": self.faiss_index.ntotal if self.faiss_index else 0,
            "total_chunks": len(self.docstore) if self.docstore else 0,
            "total_parents": len(self.parent_store) if self.parent_store else 0,
        }

    def get_available_tools(self) -> list:
        """Tra ve danh sach tools ma agent ho tro."""
        return [
            {"name": "ocr_document", "description": "Trich xuat text tu anh (hoc ba, giay to)"},
            {"name": "search_admission_info", "description": "Tim kiem thong tin tuyen sinh trong DB"},
            {"name": "compare_programs", "description": "So sanh cac chuong trinh dao tao"},
            {"name": "calculate_admission_chance", "description": "Tinh kha nang trung tuyen dua tren diem"},
            {"name": "get_program_list", "description": "Lay danh sach nganh dao tao"},
            {"name": "search_scholarship", "description": "Tim kiem thong tin hoc bong"},
            {"name": "get_admission_schedule", "description": "Xem lich trinh tuyen sinh"},
        ]
