"""Replay the latest N debug captures through the NEW pipeline and compare to
the saved (old-pipeline) result.

Usage: python -m scripts.replay_last 10
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import settings
from app.board_detect import detect_board_and_warp, infer_grid_size
from app.cell_extract import split_cells
from app.recognition import load_templates, init_easyocr, recognize_cells


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10

    templates = load_templates(str(settings.TEMPLATES_DIR))
    reader = init_easyocr()

    debug_dir = PROJECT_ROOT / "debug"
    timestamps = sorted(
        f.replace("_orig.png", "")
        for f in os.listdir(debug_dir)
        if f.endswith("_orig.png")
    )[-n:]

    print(f"Replaying last {len(timestamps)} captures through NEW pipeline\n")

    summary = []
    for ts in timestamps:
        orig_path = debug_dir / f"{ts}_orig.png"
        result_path = debug_dir / f"{ts}_result.json"
        image = cv2.imread(str(orig_path))
        if image is None:
            print(f"[{ts}] could not read orig.png — skip")
            continue
        try:
            with open(result_path) as f:
                old = json.load(f)
        except Exception:
            old = None

        t0 = time.perf_counter()
        warped, _ = detect_board_and_warp(image, settings.WARP_SIZE)
        grid_size = infer_grid_size(warped)
        cells = split_cells(warped, grid_size, settings.CELL_INSET)
        board, confidences = recognize_cells(
            cells, templates, reader, settings.OCR_CONFIDENCE_THRESHOLD,
            warped_gray=warped, grid_size=grid_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        old_board = old["board"] if old else None
        old_grid = old["grid_size"] if old else None
        old_ms = old.get("total_ms") if old else None

        if old_board and old_grid == grid_size:
            diffs = []
            for r in range(grid_size):
                for c in range(grid_size):
                    if board[r][c] != old_board[r][c]:
                        diffs.append((r, c, old_board[r][c], board[r][c]))
        elif old_grid != grid_size:
            diffs = "GRID_CHANGED"
        else:
            diffs = None

        flat_conf = [(r, c, board[r][c], confidences[r][c])
                     for r in range(grid_size) for c in range(grid_size)]
        min_conf = min(flat_conf, key=lambda x: x[3])
        unrecognized = sum(1 for row in board for cell in row if cell == "?")

        grid_change = "" if old_grid == grid_size else f"  [old said {old_grid}x{old_grid}]"
        print(f"[{ts}] {grid_size}x{grid_size}  new={elapsed_ms:.0f}ms  old={old_ms or '?':>5}ms",
              f"unrecognized={unrecognized}  min_conf=({min_conf[0]},{min_conf[1]}){min_conf[2]}@{min_conf[3]:.2f}{grid_change}")
        for r in range(grid_size):
            new_row = " ".join(f"{x:>2}" for x in board[r])
            if old_board and old_grid == grid_size:
                old_row = " ".join(f"{x:>2}" for x in old_board[r])
                mark = "*" if old_board[r] != board[r] else " "
            else:
                old_row = ""
                mark = " "
            print(f"  {mark} NEW: {new_row}    OLD: {old_row}")
        if isinstance(diffs, list) and diffs:
            print(f"  Cell diffs (old -> new):")
            for r, c, ol, nl in diffs:
                ol_conf = old["confidences"][r][c] if old else 0
                nl_conf = confidences[r][c]
                print(f"    ({r},{c}) {ol}@{ol_conf:.2f} -> {nl}@{nl_conf:.2f}")
        print()
        summary.append({
            "ts": ts, "grid_size": grid_size, "elapsed_ms": elapsed_ms,
            "old_ms": old_ms,
            "diffs": len(diffs) if isinstance(diffs, list) else diffs,
            "unrecognized": unrecognized,
        })

    print("=" * 64)
    print(f"{'timestamp':>16}  grid  new_ms  old_ms  changed  unrec")
    for s in summary:
        if s['diffs'] is None:
            diffs_str = "  ?"
        elif isinstance(s['diffs'], str):
            diffs_str = s['diffs']
        else:
            diffs_str = f"{s['diffs']:>3}"
        old_ms_str = f"{s['old_ms']:>6.0f}" if s['old_ms'] else "     ?"
        print(f"{s['ts']:>16}  {s['grid_size']}x{s['grid_size']}  "
              f"{s['elapsed_ms']:6.0f}  {old_ms_str}  {diffs_str}  {s['unrecognized']:>3}")
    new_total = sum(s["elapsed_ms"] for s in summary)
    old_total = sum(s["old_ms"] for s in summary if s["old_ms"])
    print(f"\nTotal new: {new_total:.0f}ms   Total old: {old_total:.0f}ms   "
          f"Speedup: {old_total/new_total:.1f}x" if new_total else "")

    return 0


if __name__ == "__main__":
    sys.exit(main())
