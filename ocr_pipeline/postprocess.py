"""
Step 4 — Post-processing: validate, filter, map scores to subjects.

Raw OCR output rất noisy (chữ ký, dấu đỏ, nhận xét lọt vào).
Module này lọc chỉ giữ lại điểm số hợp lệ và map vào môn học.
"""

import logging
import re
from typing import Optional

import numpy as np

logger = logging.getLogger("ocr_pipeline.postprocess")

# Regex điểm hợp lệ: 0–10, có thể có .0 hoặc .5
SCORE_PATTERN = re.compile(r"^(10|[0-9](\.[05])?)$")

# Confidence threshold tối thiểu
MIN_CONFIDENCE = 0.75

# Y-tolerance để gom các token cùng hàng (pixel)
ROW_Y_TOLERANCE = 15


def _bbox_center(bbox) -> tuple[float, float]:
    """Tính tâm của bbox từ 4 điểm góc."""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return float(np.mean(xs)), float(np.mean(ys))


def _normalize_text(text: str) -> str:
    """Chuẩn hoá text OCR: trim, thay dấu phẩy thành chấm."""
    return text.strip().replace(",", ".").replace(" ", "")


def _is_valid_score(text: str) -> bool:
    return bool(SCORE_PATTERN.match(text))


def _group_into_rows(tokens: list, y_tolerance: int = ROW_Y_TOLERANCE) -> list[list]:
    """
    Gom tokens có Y tương đương vào cùng 1 hàng.
    Tokens đã được sort theo Y trước khi gọi hàm này.
    """
    if not tokens:
        return []

    rows = []
    current_row = [tokens[0]]
    current_y = tokens[0]["cy"]

    for token in tokens[1:]:
        if abs(token["cy"] - current_y) <= y_tolerance:
            current_row.append(token)
        else:
            rows.append(current_row)
            current_row = [token]
            current_y = token["cy"]

    rows.append(current_row)
    return rows


def _map_columns(score_tokens: list, img_width: int) -> dict:
    """
    Phân loại score tokens vào cột hk1/hk2/cn dựa trên vị trí X tương đối.

    Strategy: chia đều vùng X của các score tokens thành 3 phần.
    """
    if not score_tokens:
        return {}

    all_cx = sorted(set(t["cx"] for t in score_tokens))

    if len(all_cx) <= 1:
        return {t["cx"]: "hk1" for t in score_tokens}

    x_min, x_max = all_cx[0], all_cx[-1]
    x_range = x_max - x_min if x_max > x_min else 1

    col_map = {}
    for cx in all_cx:
        ratio = (cx - x_min) / x_range
        if ratio < 0.33:
            col_map[cx] = "hk1"
        elif ratio < 0.67:
            col_map[cx] = "hk2"
        else:
            col_map[cx] = "cn"

    return col_map


def parse_scores(ocr_result: list, img_shape: tuple) -> list[dict]:
    """
    Parse raw OCR result thành list điểm theo môn học.

    Args:
        ocr_result: Output của run_ocr() — list of [bbox, (text, conf)]
        img_shape: Shape của ảnh crop (h, w, c)

    Returns:
        List dict: [{ "mon", "hk1", "hk2", "cn", "confidence" }, ...]
    """
    if not ocr_result:
        return []

    img_h, img_w = img_shape[:2]

    score_tokens = []
    subject_tokens = []

    for item in ocr_result:
        if not item or len(item) < 2:
            continue

        bbox, (text, conf) = item[0], item[1]
        normalized = _normalize_text(text)

        if not normalized or conf < MIN_CONFIDENCE:
            continue

        cx, cy = _bbox_center(bbox)

        if _is_valid_score(normalized):
            score_tokens.append({
                "text": normalized,
                "conf": conf,
                "cx": cx,
                "cy": cy,
                "bbox": bbox,
            })
        else:
            subject_tokens.append({
                "text": normalized,
                "conf": conf,
                "cx": cx,
                "cy": cy,
            })

    if not score_tokens:
        logger.warning("Không tìm thấy điểm số hợp lệ nào")
        return []

    # Sort theo Y rồi X
    score_tokens.sort(key=lambda t: (t["cy"], t["cx"]))
    subject_tokens.sort(key=lambda t: t["cy"])

    # Map X position → cột
    col_map = _map_columns(score_tokens, img_w)

    # Gom score tokens vào hàng
    score_rows = _group_into_rows(score_tokens)

    results = []
    for row in score_rows:
        row_y = np.mean([t["cy"] for t in row])

        # Tìm subject token gần nhất theo Y
        subject_name = ""
        min_dy = float("inf")
        for st in subject_tokens:
            dy = abs(st["cy"] - row_y)
            if dy < min_dy and dy <= ROW_Y_TOLERANCE * 3:
                min_dy = dy
                subject_name = st["text"]

        # Map scores vào cột
        hk1 = hk2 = cn = None
        confs = []

        for token in row:
            col = col_map.get(token["cx"], "hk1")
            val = float(token["text"])
            confs.append(token["conf"])
            if col == "hk1":
                hk1 = val
            elif col == "hk2":
                hk2 = val
            else:
                cn = val

        avg_conf = float(np.mean(confs)) if confs else 0.0

        results.append({
            "mon": subject_name,
            "hk1": hk1,
            "hk2": hk2,
            "cn": cn,
            "confidence": round(avg_conf, 3),
        })

    logger.info("Parse xong: %d hàng điểm", len(results))
    return results

