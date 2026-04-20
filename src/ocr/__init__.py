# src/ocr/__init__.py
# OCR pipeline package

from src.ocr.ocr_tool import run_ocr_direct, warmup

def run_pipeline(image_path: str) -> dict:
    """Entry point for OCR worker subprocess."""
    return run_ocr_direct(image_path)
