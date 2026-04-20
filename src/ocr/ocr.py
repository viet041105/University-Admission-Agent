"""
Step 3 — PaddleOCR wrapper (singleton pattern).

Khởi tạo PaddleOCR đúng 1 lần duy nhất per process.
Không hỗ trợ reinit — quyết định GPU/CPU được thực hiện 1 lần lúc startup.
"""

import logging
import os

import numpy as np

logger = logging.getLogger("ocr_pipeline.ocr")

_ocr_engine = None
_ocr_use_gpu: bool = True


def _detect_use_gpu() -> bool:
    """Kiểm tra CUDA có khả dụng không."""
    try:
        import paddle
        available = paddle.is_compiled_with_cuda()
        logger.info("CUDA available: %s", available)
        return available
    except Exception as e:
        logger.warning("Không kiểm tra được CUDA: %s", e)
        return False


def _init_ocr(use_gpu: bool = True) -> None:
    """
    Khởi tạo PaddleOCR engine.
    Chỉ được gọi 1 lần — guard bằng _ocr_engine is not None check.
    """
    global _ocr_engine, _ocr_use_gpu

    # Guard: không init lại nếu đã có
    if _ocr_engine is not None:
        logger.warning("PaddleOCR đã được init, bỏ qua reinit")
        return

    logger.info("Initializing PaddleOCR (use_gpu=%s)...", use_gpu)
    from paddleocr import PaddleOCR

    _ocr_engine = PaddleOCR(
        use_angle_cls=False,   # tắt — ảnh học bạ không bị xoay 180°
        lang="en",             # tốt hơn cho digit recognition
        use_gpu=use_gpu,
        gpu_mem=400,           # giới hạn 400MB — an toàn cho 3050Ti 4GB
        show_log=False,
    )
    _ocr_use_gpu = use_gpu
    os.environ["_PADDLE_OCR_INITIALIZED"] = "1"
    logger.info("PaddleOCR sẵn sàng (gpu=%s)", use_gpu)


def get_ocr_engine():
    """
    Lấy OCR engine singleton.
    Tự động detect GPU/CPU lần đầu tiên được gọi.
    """
    global _ocr_engine
    if _ocr_engine is None:
        use_gpu = _detect_use_gpu()
        try:
            _init_ocr(use_gpu=use_gpu)
        except Exception as e:
            if use_gpu:
                logger.warning("GPU init thất bại (%s) — fallback CPU", e)
                _init_ocr(use_gpu=False)
            else:
                raise
    return _ocr_engine


def run_ocr(img: np.ndarray) -> list:
    """
    Chạy OCR trên ảnh đã crop.

    Args:
        img: BGR numpy array của vùng bảng điểm.

    Returns:
        List các kết quả: [ [bbox, (text, confidence)], ... ]
    """
    global _ocr_engine
    engine = get_ocr_engine()
    
    try:
        results = engine.ocr(img, cls=False)
    except RuntimeError as e:
        if "PreconditionNotMet" in str(e) or "cublas" in str(e) or "cudnn" in str(e):
            logger.error("CUDA/cuDNN DLLs bị thiếu trên Windows! Fallback sang CPU...")
            # Re-init bằng CPU
            _ocr_engine = None  # Force re-init
            from paddleocr import PaddleOCR
            _ocr_engine = PaddleOCR(
                use_angle_cls=False,
                lang="en",
                use_gpu=False,
                show_log=False,
            )
            # Thử chạy lại trên bản CPU
            results = _ocr_engine.ocr(img, cls=False)
        else:
            raise

    # PaddleOCR trả về [ [page_results] ]
    # page_results có thể là None nếu không detect được gì
    if not results or results[0] is None:
        logger.debug("OCR không phát hiện text nào")
        return []

    if isinstance(results[0], list):
        return results[0]

    return results

