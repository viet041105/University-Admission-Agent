# src/mcp/mcp_client.py
# MCP client — STDIO only, ho tro nhieu tool (khong chi OCR)

import asyncio
import json
import logging
import sys
from pathlib import Path

from mcp import ClientSession

logger = logging.getLogger("src.mcp.mcp_client")


async def _call_tool_async(tool_name: str, arguments: dict) -> dict:
    """Connect to local MCP server via STDIO and call a specific tool."""
    server_script = Path(__file__).parent / "server.py"

    from mcp.client.stdio import stdio_client, StdioServerParameters
    server_params = StdioServerParameters(
        command=sys.executable, args=[str(server_script)]
    )

    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                if not result.content:
                    return {"success": False, "error": "No content"}
                try:
                    return json.loads(result.content[0].text)
                except json.JSONDecodeError:
                    return {"success": True, "raw_text": result.content[0].text}
    except Exception as e:
        logger.exception(f"STDIO MCP tool '{tool_name}' that bai")
        return {"success": False, "error": str(e)}


def call_mcp_tool(tool_name: str, arguments: dict) -> dict:
    """Goi bat ky MCP tool nao qua STDIO."""
    return asyncio.run(_call_tool_async(tool_name, arguments))


# Backward-compatible wrapper cho OCR
def call_ocr_mcp(image_path: str) -> dict:
    """Goi OCR tool (backward compatible)."""
    return call_mcp_tool("ocr_document", {"image": image_path})


# Wrapper functions cho cac tool moi
def call_search_admission(query: str) -> dict:
    """Tim kiem thong tin tuyen sinh."""
    return call_mcp_tool("search_admission_info", {"query": query})


def call_compare_programs(program_names: str) -> dict:
    """So sanh cac chuong trinh dao tao."""
    return call_mcp_tool("compare_programs", {"program_names": program_names})


def call_calculate_admission(program: str, score: str, method: str = "thpt", year: str = "2024") -> dict:
    """Tinh toan kha nang trung tuyen."""
    return call_mcp_tool("calculate_admission_chance", {
        "program": program, "score": score, "method": method, "year": year
    })


def call_get_programs(faculty: str = "") -> dict:
    """Lay danh sach nganh dao tao."""
    return call_mcp_tool("get_program_list", {"faculty": faculty})


def call_search_scholarship(criteria: str = "") -> dict:
    """Tim kiem thong tin hoc bong."""
    return call_mcp_tool("search_scholarship", {"criteria": criteria})


def call_get_schedule(year: str = "2025") -> dict:
    """Lay lich trinh tuyen sinh."""
    return call_mcp_tool("get_admission_schedule", {"year": year})
