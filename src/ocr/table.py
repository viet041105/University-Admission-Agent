"""
Step 2 — Table detection via PPStructure.

Tìm vùng bảng điểm tự động, không hardcode tọa độ.
Fallback: crop 65% bên trái nếu không detect được bảng.
"""

import logging

import numpy as np

logger = logging.getLogger("ocr_pipeline.table")

_table_engine = None


def get_table_engine():
    """Singleton PPStructure — init 1 lần duy nhất."""
    global _table_engine
    if _table_engine is None:
        logger.info("Initializing PPStructure...")
        from paddleocr import PPStructure
        _table_engine = PPStructure(
            table=True,
            ocr=False,       # chỉ detect layout, không OCR ở bước này
            use_gpu=False,   # PPStructure nhẹ, CPU đủ nhanh
            show_log=False,
        )
        logger.info("PPStructure sẵn sàng")
    return _table_engine


def detect_table(img: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Detect và crop vùng bảng điểm từ ảnh học bạ.

    Args:
        img: Ảnh BGR đã preprocess.

    Returns:
        (cropped_img, fallback_used)
        - cropped_img: vùng bảng điểm đã crop
        - fallback_used: True nếu PPStructure thất bại, dùng 65% bên trái
    """
    engine = get_table_engine()
    h, w = img.shape[:2]

    try:
        result = engine(img)

        # Tìm region type='table' có diện tích lớn nhất
        best_region = None
        best_area = 0

        for region in result:
            if region.get("type", "").lower() != "table":
                continue
            bbox = region.get("bbox", [])
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1)
            if area > best_area:
                best_area = area
                best_region = bbox

        if best_region is not None:
            x1, y1, x2, y2 = best_region
            # Thêm padding 10px, clamp trong giới hạn ảnh
            x1 = max(0, x1 - 10)
            y1 = max(0, y1 - 10)
            x2 = min(w, x2 + 10)
            y2 = min(h, y2 + 10)
            logger.debug("Table detected: bbox=[%d,%d,%d,%d] area=%d", x1, y1, x2, y2, best_area)
            return img[y1:y2, x1:x2], False

    except Exception as e:
        logger.warning("PPStructure lỗi: %s — dùng fallback", e)

    # Fallback: lấy 65% bên trái (vùng bảng điểm thường nằm ở đây)
    logger.info("Fallback: crop 65%% bên trái")
    crop_w = int(w * 0.65)
    return img[:, :crop_w], True

