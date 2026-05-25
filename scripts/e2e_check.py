"""End-to-end pipeline check on a real board image.

Loads an image, runs the full pipeline (detect -> warp -> split -> recognize -> solve),
prints board + timing.

Usage: python -m scripts.e2e_check data/6x6.PNG
"""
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
from app.solver import load_trie, solve


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    img_path = sys.argv[1]
    image = cv2.imread(img_path)
    if image is None:
        print(f"Failed to read {img_path}")
        return 1

    t0 = time.perf_counter()
    templates = load_templates(str(settings.TEMPLATES_DIR))
    print(f"Templates: {len(templates) if templates else 0} loaded")

    reader = init_easyocr()
    print(f"EasyOCR ready in {(time.perf_counter()-t0)*1000:.0f}ms")

    dict_path = settings.DICTIONARY_COMMON_PATH if settings.COMMON_WORDS_ONLY else settings.DICTIONARY_PATH
    trie = load_trie(str(dict_path), settings.MIN_WORD_LENGTH)
    print(f"Trie loaded")

    print(f"\nProcessing {img_path}...")
    t_total = time.perf_counter()

    t = time.perf_counter()
    warped, _ = detect_board_and_warp(image, settings.WARP_SIZE)
    print(f"  board_detect:  {(time.perf_counter()-t)*1000:6.1f}ms")

    t = time.perf_counter()
    grid_size = infer_grid_size(warped)
    print(f"  grid_infer:    {(time.perf_counter()-t)*1000:6.1f}ms  -> {grid_size}x{grid_size}")

    t = time.perf_counter()
    cells = split_cells(warped, grid_size, settings.CELL_INSET)
    print(f"  cell_split:    {(time.perf_counter()-t)*1000:6.1f}ms")

    t = time.perf_counter()
    board, confidences = recognize_cells(
        cells, templates, reader, settings.OCR_CONFIDENCE_THRESHOLD,
        warped_gray=warped, grid_size=grid_size,
    )
    print(f"  recognize:     {(time.perf_counter()-t)*1000:6.1f}ms")

    t = time.perf_counter()
    all_words, _ = solve(board, grid_size, trie, 0)
    print(f"  solve:         {(time.perf_counter()-t)*1000:6.1f}ms")

    total_ms = (time.perf_counter() - t_total) * 1000
    print(f"  TOTAL:         {total_ms:6.1f}ms")

    print("\nBoard:")
    for row in board:
        print("  " + " ".join(f"{c:>2}" for c in row))

    print(f"\nWords found: {len(all_words)}")
    print("Top 20:", all_words[:20])

    # Show low-confidence cells
    print("\nLowest-confidence cells (template):")
    flat = [(r, c, board[r][c], confidences[r][c])
            for r in range(grid_size) for c in range(grid_size)]
    flat.sort(key=lambda x: x[3])
    for r, c, letter, conf in flat[:5]:
        print(f"  ({r},{c}) {letter} {conf:.3f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
