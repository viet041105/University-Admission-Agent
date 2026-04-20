#!/usr/bin/env python
# workers/ocr_worker.py
# Subprocess OCR worker — chay OCR trong process rieng biet
# de tranh Paddle initialization conflicts

import json
import sys

# Add project root to path
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "Missing image_path argument"}))
        sys.exit(1)

    image_path = sys.argv[1]

    from src.ocr.ocr_tool import run_ocr_direct
    result = run_ocr_direct(image_path)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
