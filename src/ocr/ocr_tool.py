# src/ocr/ocr_tool.py
# OCR tool — direct Python call

import logging

logger = logging.getLogger("src.ocr.ocr_tool")


def run_ocr_direct(image_path: str) -> dict:
    """Chay full OCR pipeline tren anh hoc ba."""
    from src.ocr.preprocess import preprocess_image
    from src.ocr.table import detect_table
    from src.ocr.ocr import run_ocr
    from src.ocr.postprocess import parse_scores

    try:
        logger.info("Bat dau OCR: %s", image_path)
        img = preprocess_image(image_path)
        table_img, fallback_used = detect_table(img)
        raw_result = run_ocr(table_img)
        subjects = parse_scores(raw_result, table_img.shape)

        avg_conf = (
            sum(s["confidence"] for s in subjects) / len(subjects)
            if subjects else 0.0
        )

        logger.info("OCR xong: %d mon hoc, avg_conf=%.3f", len(subjects), avg_conf)
        return {
            "success": True,
            "subjects": subjects,
            "total_subjects": len(subjects),
            "avg_confidence": round(avg_conf, 3),
            "fallback_used": fallback_used,
        }

    except Exception as e:
        logger.error("OCR that bai: %s", e, exc_info=True)
        return {
            "success": False, "subjects": [], "total_subjects": 0,
            "avg_confidence": 0.0, "fallback_used": False, "error": str(e),
        }


def warmup() -> None:
    """Khoi tao Paddle models ngay luc app start."""
    from src.ocr.ocr import get_ocr_engine
    from src.ocr.table import get_table_engine
    get_ocr_engine()
    get_table_engine()
    logger.info("OCR models warmed up")
