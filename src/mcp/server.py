# src/mcp/server.py
# MCP Server entrypoint — STDIO only
# Ho tro 7 tools: OCR, search, compare, calculate, list, scholarship, schedule

import os
import logging

from src.mcp.mcp_tools import mcp

DEBUG = os.environ.get("DEBUG", "0") == "1"

if __name__ == "__main__":
    if mcp is None:
        print("ERROR: MCP SDK not installed. Install with: pip install mcp")
        exit(1)

    logging.basicConfig(
        level=logging.DEBUG if DEBUG else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("server")
    logger.info("Starting Admission Agent MCP server (STDIO)...")

    try:
        from src.ocr.table import get_table_engine
        get_table_engine()
    except Exception as e:
        logger.warning("PPStructure pre-warm failed: %s", e)

    try:
        from src.ocr.ocr import get_ocr_engine
        get_ocr_engine()
    except Exception as e:
        logger.warning("PaddleOCR pre-warm failed: %s", e)

    logger.info("Singletons initialized. Server ready with 7 tools.")
    mcp.run()
