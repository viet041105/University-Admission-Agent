"""
OCR tool — direct Python call, không subprocess, không MCP.

Đây là entry point duy nhất mà chatbot.py cần import.
Paddle được init 1 lần trong get_ocr_engine() / get_table_engine(),
không bao giờ bị gọi lại lần 2.
"""

import logging

logger = logging.getLogger("ocr_pipeline.ocr_tool")


def run_ocr_direct(image_path: str) -> dict:
    """
    Chạy full OCR pipeline trên ảnh học bạ.

    Thay thế run_ocr_subprocess() — gọi thẳng Python function,
    không spawn subprocess, không bị lỗi 'PDX already initialized'.

    Args:
        image_path: Đường dẫn tuyệt đối đến file ảnh hoặc base64 string.

    Returns:
        {
            "success": bool,
            "subjects": [ {"mon", "hk1", "hk2", "cn", "confidence"} ],
            "total_subjects": int,
            "avg_confidence": float,
            "fallback_used": bool,
            "error": str  # chỉ có khi success=False
        }
    """
    from ocr_pipeline.preprocess import preprocess_image
    from ocr_pipeline.table import detect_table
    from ocr_pipeline.ocr import run_ocr
    from ocr_pipeline.postprocess import parse_scores

    try:
        logger.info("Bắt đầu OCR: %s", image_path)

        img = preprocess_image(image_path)
        table_img, fallback_used = detect_table(img)
        raw_result = run_ocr(table_img)
        subjects = parse_scores(raw_result, table_img.shape)

        avg_conf = (
            sum(s["confidence"] for s in subjects) / len(subjects)
            if subjects else 0.0
        )

        logger.info("OCR xong: %d môn học, avg_conf=%.3f", len(subjects), avg_conf)

        return {
            "success": True,
            "subjects": subjects,
            "total_subjects": len(subjects),
            "avg_confidence": round(avg_conf, 3),
            "fallback_used": fallback_used,
        }

    except Exception as e:
        logger.error("OCR thất bại: %s", e, exc_info=True)
        return {
            "success": False,
            "subjects": [],
            "total_subjects": 0,
            "avg_confidence": 0.0,
            "fallback_used": False,
            "error": str(e),
        }


def warmup() -> None:
    """
    Khởi tạo Paddle models ngay lúc app start.
    Gọi 1 lần trong ChatbotEngine.initialize() để tránh cold start.
    """
    from ocr_pipeline.ocr import get_ocr_engine
    from ocr_pipeline.table import get_table_engine
    get_ocr_engine()
    get_table_engine()
    logger.info("OCR models warmed up")

