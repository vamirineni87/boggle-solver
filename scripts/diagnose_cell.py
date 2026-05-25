"""Score one specific cell against every template, sorted high to low.

Usage: python -m scripts.diagnose_cell <timestamp> <row> <col>
       python -m scripts.diagnose_cell 20260217_120256 3 4
"""
import cv2
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import settings
from app.cell_extract import split_cells, preprocess_cell
from app.recognition import load_templates, _count_holes, TEMPLATE_HOLES


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 1
    ts = sys.argv[1]
    r, c = int(sys.argv[2]), int(sys.argv[3])

    templates = load_templates(str(settings.TEMPLATES_DIR))
    debug_dir = PROJECT_ROOT / "debug"
    with open(debug_dir / f"{ts}_result.json") as f:
        result = json.load(f)
    grid_size = result["grid_size"]
    warped = cv2.imread(str(debug_dir / f"{ts}_warp.png"), cv2.IMREAD_GRAYSCALE)
    cells = split_cells(warped, grid_size, settings.CELL_INSET)
    cell = cells[r * grid_size + c]
    proc = preprocess_cell(cell)

    print(f"Cell ({r},{c}) production said: {result['board'][r][c]} (conf {result['confidences'][r][c]:.3f})")
    print(f"Preprocessed cell shape: {proc.shape}")
    print(f"Holes in cell: {_count_holes(proc)}")
    print()

    scores = []
    for letter, tpl in templates.items():
        result_match = cv2.matchTemplate(proc, tpl, cv2.TM_CCOEFF_NORMED)
        score = float(result_match.max())
        scores.append((letter, score, TEMPLATE_HOLES.get(letter, 0)))
    scores.sort(key=lambda x: -x[1])

    print(f"{'letter':>6}  {'score':>7}  {'expected_holes':>14}")
    for letter, score, holes in scores:
        print(f"{letter:>6}  {score:>7.4f}  {holes:>14}")

    # Save the preprocessed cell + top-3 templates side by side for visual debug
    out_dir = PROJECT_ROOT / "debug_audit" / "cell_diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_to_show = [("cell", proc)]
    for letter, _, _ in scores[:5]:
        cells_to_show.append((letter, templates[letter]))
    # Resize all to 100x100 and stack horizontally with labels via cv2.putText
    panels = []
    for label, img in cells_to_show:
        resized = cv2.resize(img, (100, 100))
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        panel = cv2.copyMakeBorder(rgb, 20, 5, 5, 5, cv2.BORDER_CONSTANT, value=(200, 200, 200))
        cv2.putText(panel, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        panels.append(panel)
    combined = cv2.hconcat(panels)
    out_path = out_dir / f"{ts}_r{r}c{c}.png"
    cv2.imwrite(str(out_path), combined)
    print(f"\nSaved visual to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
