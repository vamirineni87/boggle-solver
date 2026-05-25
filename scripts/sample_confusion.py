"""Extract sample cell images for a specific (production, template) confusion pair.

Usage: python -m scripts.sample_confusion T I [N]
       python -m scripts.sample_confusion E F 20
"""
import cv2
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import settings
from app.cell_extract import split_cells, preprocess_cell
from app.recognition import load_templates, _template_match_verified


def _normalize(letter: str) -> str:
    return "QU" if letter == "Q" else letter


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    target_prod = sys.argv[1].upper()
    target_tpl = sys.argv[2].upper()
    max_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    templates = load_templates(str(settings.TEMPLATES_DIR))
    debug_dir = PROJECT_ROOT / "debug"
    out_dir = PROJECT_ROOT / "debug_audit" / f"confusion_{target_prod}_to_{target_tpl}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        try:
            old.unlink()
        except OSError:
            pass

    timestamps = sorted(
        f.replace("_result.json", "")
        for f in os.listdir(debug_dir)
        if f.endswith("_result.json")
    )

    saved = 0
    examined = 0
    for ts in timestamps:
        if saved >= max_samples:
            break
        try:
            with open(debug_dir / f"{ts}_result.json") as f:
                result = json.load(f)
        except Exception:
            continue
        board = result.get("board")
        grid_size = result.get("grid_size")
        confs = result.get("confidences")
        if not (board and grid_size and confs):
            continue
        if len(board) != grid_size or any(len(row) != grid_size for row in board):
            continue
        warped = cv2.imread(str(debug_dir / f"{ts}_warp.png"), cv2.IMREAD_GRAYSCALE)
        if warped is None:
            continue
        cells = split_cells(warped, grid_size, settings.CELL_INSET)
        for r in range(grid_size):
            for c in range(grid_size):
                pl = _normalize(board[r][c])
                if pl != target_prod:
                    continue
                proc = preprocess_cell(cells[r * grid_size + c])
                tpl_letter, tpl_conf = _template_match_verified(proc, templates, use_structural_disambig=False)
                tl = _normalize(tpl_letter)
                if tl != target_tpl:
                    continue
                examined += 1
                prod_conf = confs[r][c] or 0.0
                # Save side-by-side: original cell + preprocessed
                orig_cell = cv2.resize(cells[r * grid_size + c], (120, 120))
                proc_resized = cv2.resize(proc, (120, 120))
                # Stack horizontally with a thin separator
                sep = 255 * (orig_cell[:, :2] * 0 + 1)
                combined = cv2.hconcat([orig_cell, sep, proc_resized])
                fname = (f"{saved:02d}_{grid_size}x{grid_size}_{ts}_r{r}c{c}_"
                         f"PROD-{target_prod}-{prod_conf:.2f}_"
                         f"TPL-{target_tpl}-{tpl_conf:.2f}.png")
                cv2.imwrite(str(out_dir / fname), combined)
                saved += 1
                if saved >= max_samples:
                    break
            if saved >= max_samples:
                break

    print(f"Saved {saved} samples for confusion {target_prod} -> {target_tpl} in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
