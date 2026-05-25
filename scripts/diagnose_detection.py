"""Diagnose why board detection fails on a given screenshot.

Usage: python -m scripts.diagnose_detection debug/20260523_223539_orig.png
"""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import settings
from app.board_detect import (
    _find_board_contour, _find_board_from_cells, _find_board_hough,
    detect_board_and_warp, infer_grid_size,
)


def visualize(image, corners, label, out_path):
    """Save image with corner box drawn."""
    vis = image.copy()
    if corners is not None:
        pts = corners.astype(int).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 4)
        for pt in corners.astype(int):
            cv2.circle(vis, tuple(pt), 8, (0, 0, 255), -1)
    cv2.putText(vis, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.imwrite(out_path, vis)


def main():
    img_path = sys.argv[1]
    image = cv2.imread(img_path)
    if image is None:
        print(f"Failed to read {img_path}")
        return 1
    h, w = image.shape[:2]
    print(f"Image: {w}x{h}, area={w*h:,}")

    out_dir = PROJECT_ROOT / "debug_audit" / "detection"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try each method independently and report what they find
    methods = [
        ("contour", _find_board_contour),
        ("cell_grouping", _find_board_from_cells),
        ("hough", _find_board_hough),
    ]
    for name, fn in methods:
        corners = fn(image)
        if corners is None:
            print(f"  {name:>14}: returned None")
            continue
        # Compute box dimensions
        x_min, y_min = corners.min(axis=0)
        x_max, y_max = corners.max(axis=0)
        box_w = x_max - x_min
        box_h = y_max - y_min
        box_area = box_w * box_h
        img_area = w * h
        coverage = box_area / img_area * 100
        print(f"  {name:>14}: box={int(x_min)},{int(y_min)} to {int(x_max)},{int(y_max)}  "
              f"({int(box_w)}x{int(box_h)}, {coverage:.1f}% of image)")
        out = out_dir / f"{Path(img_path).stem}_{name}.png"
        visualize(image, corners, name, str(out))

    # Now run the full pipeline
    print()
    warped, info = detect_board_and_warp(image, settings.WARP_SIZE)
    grid_size = infer_grid_size(warped)
    print(f"Final: method={info['method']}, grid_size={grid_size}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
