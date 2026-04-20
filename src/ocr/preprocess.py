"""
Step 1 — Image preprocessing.

Handles: decode, deskew, red stamp suppression, CLAHE sharpening.
"""

import base64
import logging
import os

import cv2
import numpy as np

logger = logging.getLogger("ocr_pipeline.preprocess")


def _decode_image(source: str) -> np.ndarray:
    """Decode từ file path hoặc base64 string."""
    if os.path.isfile(source):
        img = cv2.imread(source)
        if img is None:
            raise ValueError(f"Không đọc được file ảnh: {source}")
        return img

    # Thử decode base64
    try:
        if "," in source:
            source = source.split(",", 1)[1]
        data = base64.b64decode(source)
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("base64 decode thành công nhưng không parse được ảnh")
        return img
    except Exception as e:
        raise ValueError(f"Không nhận dạng được source ảnh: {e}")


def _deskew(img: np.ndarray) -> np.ndarray:
    """Chỉnh nghiêng nếu góc lệch > 0.5 độ."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 100:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) <= 0.5:
        return img
    logger.debug("Deskew angle: %.2f°", angle)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _remove_red_stamp(img: np.ndarray) -> np.ndarray:
    """Xoá con dấu đỏ bằng cách replace pixel đỏ thành trắng."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 50, 50]),   np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)
    # Dilate nhẹ để xoá hết viền đỏ
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.dilate(mask, kernel, iterations=1)
    img[mask > 0] = [255, 255, 255]
    return img


def _sharpen_clahe(img: np.ndarray) -> np.ndarray:
    """Tăng độ tương phản bằng CLAHE trên kênh L (LAB)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    merged = cv2.merge([l, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_image(source: str) -> np.ndarray:
    """
    Pipeline preprocessing đầy đủ.

    Args:
        source: Đường dẫn file hoặc base64 string.

    Returns:
        Ảnh BGR đã xử lý dưới dạng numpy array.
    """
    img = _decode_image(source)
    img = _deskew(img)
    img = _remove_red_stamp(img)
    img = _sharpen_clahe(img)
    logger.debug("Preprocess xong: shape=%s", img.shape)
    return img

