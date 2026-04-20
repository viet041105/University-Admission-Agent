# src/mcp/mcp_tools.py
# MCP Tool definitions — Agent tools cho he thong tuyen sinh
# Bao gom: OCR, search, compare, calculate, list programs, search scholarship

import json
import subprocess
import sys
import logging
from pathlib import Path

logger = logging.getLogger("src.mcp.mcp_tools")

_WORKER_SCRIPT = Path(__file__).parents[1].parent / "workers" / "ocr_worker.py"


def run_ocr_subprocess(image_path: str) -> dict:
    """Chay OCR trong subprocess rieng biet."""
    try:
        result = subprocess.run(
            [sys.executable, str(_WORKER_SCRIPT), image_path],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
        if result.returncode == 0 and result.stdout.strip():
            return json.loads(result.stdout.strip())
        else:
            error_msg = result.stderr.strip() if result.stderr else "OCR worker failed"
            return {"success": False, "error": error_msg}
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "OCR timeout (>120s)"}
    except json.JSONDecodeError as e:
        return {"success": False, "error": f"Invalid JSON from worker: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Helper: load index once for tool usage
# ---------------------------------------------------------------------------

_cached_engine = None


def _get_engine():
    """Lazy-load chatbot engine for tool usage."""
    global _cached_engine
    if _cached_engine is None:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).parents[2]))
        from src.engine.chatbot import ChatbotEngine
        _cached_engine = ChatbotEngine()
        _cached_engine.initialize()
    return _cached_engine


def _search_kb(query: str, top_k: int = 5) -> list:
    """Tim kiem trong knowledge base va tra ve danh sach ket qua."""
    engine = _get_engine()
    if not engine.is_ready():
        return []
    from src.rag.retriever import hybrid_retrieve
    results = hybrid_retrieve(
        query=query,
        faiss_index=engine.faiss_index,
        docstore=engine.docstore,
        bm25_index=engine.bm25_index,
        parent_store=engine.parent_store,
    )
    output = []
    for rc in results[:top_k]:
        meta = rc.chunk.metadata
        output.append({
            "text": rc.context_text[:800],
            "source": meta.get("source_file", "Unknown"),
            "page": meta.get("page_number"),
            "cycle": meta.get("admission_cycle"),
            "is_table": meta.get("is_table", False),
            "confidence": round(rc.confidence, 3),
            "score": round(rc.final_score, 3),
        })
    return output


# ---------------------------------------------------------------------------
# MCP Tools Registration
# ---------------------------------------------------------------------------

try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("admission_agent")

    # ===== TOOL 1: OCR Document =====
    @mcp.tool()
    def ocr_document(image: str) -> str:
        """Extract text and data from a document image using PaddleOCR.
        
        Use this tool when the user uploads an image (transcript, certificate, etc.)
        and needs text extraction or analysis.
        
        Args:
            image: Path to the image file on disk.
        
        Returns:
            JSON string with extracted text and structured data.
        """
        logger.info("ocr_document tool called")
        from src.ocr.ocr_tool import run_ocr_direct
        result = run_ocr_direct(image)
        return json.dumps(result, ensure_ascii=False, indent=2)

    # ===== TOOL 2: Search Admission Info =====
    @mcp.tool()
    def search_admission_info(query: str) -> str:
        """Search the admission knowledge base for specific information.
        
        Use this tool to find detailed admission information like:
        - Admission scores (diem chuan) for specific years/programs
        - Tuition fees (hoc phi)
        - Admission methods (phuong thuc tuyen sinh)
        - Program details
        - Scholarship policies
        
        Args:
            query: The search query in Vietnamese, e.g. "diem chuan 2023 nganh CNTT"
        
        Returns:
            JSON array of matching documents with source citations.
        """
        logger.info(f"search_admission_info called: {query[:80]}")
        results = _search_kb(query, top_k=5)
        return json.dumps(results, ensure_ascii=False, indent=2)

    # ===== TOOL 3: Compare Programs =====
    @mcp.tool()
    def compare_programs(program_names: str) -> str:
        """Compare multiple academic programs/majors side by side.
        
        Use this tool when users want to compare 2 or more programs
        on criteria like admission scores, tuition, curriculum, career prospects.
        
        Args:
            program_names: Comma-separated program names, e.g. "Cong nghe thong tin, Khoa hoc may tinh"
        
        Returns:
            JSON with comparison data for each program gathered from the knowledge base.
        """
        logger.info(f"compare_programs called: {program_names}")
        programs = [p.strip() for p in program_names.split(",") if p.strip()]
        
        comparison = {}
        for prog in programs:
            # Tim thong tin tung chuong trinh
            results_score = _search_kb(f"diem chuan {prog}", top_k=2)
            results_fee = _search_kb(f"hoc phi {prog}", top_k=2)
            results_info = _search_kb(f"nganh {prog} thong tin dao tao", top_k=2)
            
            comparison[prog] = {
                "admission_score_info": results_score,
                "tuition_info": results_fee,
                "program_info": results_info,
            }
        
        return json.dumps(comparison, ensure_ascii=False, indent=2)

    # ===== TOOL 4: Calculate Admission Chance =====
    @mcp.tool()
    def calculate_admission_chance(
        program: str,
        score: str,
        method: str = "thpt",
        year: str = "2024"
    ) -> str:
        """Estimate admission probability for a specific program based on user's score.
        
        Use this tool when users provide their exam scores and want to know
        if they can be admitted to a specific program.
        
        Args:
            program: Program name, e.g. "Cong nghe thong tin"
            score: User's total score as a string, e.g. "25.5"
            method: Admission method - "thpt" (exam), "hoc_ba" (transcript), "dgnl" (aptitude test)
            year: Reference year for comparison, e.g. "2024"
        
        Returns:
            JSON with admission analysis including benchmark scores and probability estimate.
        """
        logger.info(f"calculate_admission_chance: {program}, score={score}, method={method}")
        
        try:
            user_score = float(score)
        except ValueError:
            return json.dumps({"error": f"Invalid score: {score}"}, ensure_ascii=False)
        
        # Tim diem chuan cua chuong trinh
        query = f"diem chuan {program} nam {year}"
        if method == "hoc_ba":
            query = f"diem chuan hoc ba {program} nam {year}"
        elif method == "dgnl":
            query = f"diem chuan danh gia nang luc {program} nam {year}"
        
        results = _search_kb(query, top_k=3)
        
        analysis = {
            "program": program,
            "user_score": user_score,
            "method": method,
            "reference_year": year,
            "benchmark_data": results,
            "note": (
                "Day la du lieu tham khao tu tai lieu tuyen sinh. "
                "Diem chuan co the thay doi theo tung nam va tung dot xet tuyen. "
                "Vui long tham khao website chinh thuc de co thong tin cap nhat nhat."
            ),
        }
        
        return json.dumps(analysis, ensure_ascii=False, indent=2)

    # ===== TOOL 5: Get Program List =====
    @mcp.tool()
    def get_program_list(faculty: str = "") -> str:
        """Get the list of available academic programs/majors.
        
        Use this tool when users ask about available programs,
        what majors the university offers, or want to browse options.
        
        Args:
            faculty: Optional faculty name to filter, e.g. "CNTT", "Kinh te"
                     Leave empty to get all programs.
        
        Returns:
            JSON with list of programs found in the knowledge base.
        """
        logger.info(f"get_program_list called: faculty={faculty}")
        
        if faculty:
            query = f"danh sach nganh khoa {faculty}"
        else:
            query = "danh sach nganh dao tao chuong trinh dai hoc"
        
        results = _search_kb(query, top_k=5)
        return json.dumps({
            "query": query,
            "programs_found": results,
        }, ensure_ascii=False, indent=2)

    # ===== TOOL 6: Search Scholarship =====
    @mcp.tool()
    def search_scholarship(criteria: str = "") -> str:
        """Search for scholarship opportunities and financial aid policies.
        
        Use this tool when users ask about scholarships, tuition reduction,
        financial support, or merit-based awards.
        
        Args:
            criteria: Optional search criteria, e.g. "hoc bong toan phan",
                      "giam hoc phi", "ho tro tai chinh". Leave empty for general info.
        
        Returns:
            JSON with scholarship information from the knowledge base.
        """
        logger.info(f"search_scholarship called: {criteria}")
        
        if criteria:
            query = f"hoc bong {criteria}"
        else:
            query = "chinh sach hoc bong ho tro tai chinh"
        
        results = _search_kb(query, top_k=5)
        return json.dumps({
            "query": query,
            "scholarships": results,
        }, ensure_ascii=False, indent=2)

    # ===== TOOL 7: Get Admission Schedule =====
    @mcp.tool()
    def get_admission_schedule(year: str = "2025") -> str:
        """Get the admission timeline and important dates.
        
        Use this tool when users ask about application deadlines,
        exam dates, registration periods, or result announcement dates.
        
        Args:
            year: The admission year to look up, e.g. "2025"
        
        Returns:
            JSON with timeline information from the knowledge base.
        """
        logger.info(f"get_admission_schedule called: year={year}")
        
        query = f"lich tuyen sinh nam {year} thoi gian nop ho so xet tuyen"
        results = _search_kb(query, top_k=5)
        return json.dumps({
            "year": year,
            "schedule_info": results,
        }, ensure_ascii=False, indent=2)

except ImportError:
    mcp = None
    logger.info("MCP SDK not installed — subprocess OCR still available")
