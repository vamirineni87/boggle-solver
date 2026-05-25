"""Check G-spur ratio across known G/O/C cells from debug data."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import settings
from app.cell_extract import split_cells, preprocess_cell


def spur_ratio(cell_processed):
    h, w = cell_processed.shape
    region = cell_processed[int(h * 0.40):int(h * 0.65), int(w * 0.50):int(w * 0.80)]
    return float(np.mean(region < 128))


def main():
    debug_dir = PROJECT_ROOT / "debug"
    by_letter = defaultdict(list)  # letter -> list of (ts, r, c, ratio, prod_conf)

    for fname in sorted(os.listdir(debug_dir)):
        if not fname.endswith("_result.json"):
            continue
        ts = fname.replace("_result.json", "")
        try:
            with open(debug_dir / fname) as f:
                result = json.load(f)
        except Exception:
            continue
        board = result.get("board")
        grid_size = result.get("grid_size")
        confs = result.get("confidences")
        if not (board and grid_size and confs and grid_size == 6):
            continue
        warped = cv2.imread(str(debug_dir / f"{ts}_warp.png"), cv2.IMREAD_GRAYSCALE)
        if warped is None:
            continue
        cells = split_cells(warped, grid_size, settings.CELL_INSET)
        for r in range(grid_size):
            for c in range(grid_size):
                letter = board[r][c]
                conf = confs[r][c] or 0
                if conf < 0.85:
                    continue
                if letter not in ("G", "O", "C", "D"):
                    continue
                proc = preprocess_cell(cells[r * grid_size + c])
                ratio = spur_ratio(proc)
                by_letter[letter].append((ts, r, c, ratio, conf))

    for letter in ("G", "O", "C", "D"):
        items = sorted(by_letter[letter], key=lambda x: x[3])
        if not items:
            continue
        ratios = [x[3] for x in items]
        ratios_sorted = sorted(ratios)
        n = len(ratios_sorted)
        print(f"\n{letter}: n={n}")
        print(f"  min={ratios_sorted[0]:.3f}  p10={ratios_sorted[n//10]:.3f}  "
              f"p25={ratios_sorted[n//4]:.3f}  p50={ratios_sorted[n//2]:.3f}  "
              f"p75={ratios_sorted[3*n//4]:.3f}  p90={ratios_sorted[9*n//10]:.3f}  "
              f"max={ratios_sorted[-1]:.3f}")
        print("  lowest 5:")
        for ts, r, c, ratio, conf in items[:5]:
            print(f"    {ts} ({r},{c}) ratio={ratio:.3f}")
        print("  highest 5:")
        for ts, r, c, ratio, conf in items[-5:]:
            print(f"    {ts} ({r},{c}) ratio={ratio:.3f}")


if __name__ == "__main__":
    main()
