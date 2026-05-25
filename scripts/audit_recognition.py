"""Audit template-matching vs the production-served board across all debug captures.

For every debug/*_result.json, re-runs template matching on each cell and
compares to what the hybrid pipeline actually returned. Reports:
  - agreement rate (template vs production)
  - confusion patterns (which letter is being swapped for which)
  - per-letter agreement rate
  - template-confidence distribution on agreements vs disagreements
  - template-only timing per grid size
  - a sample of disagreement cells written to debug_audit/ for manual review

Uses multiprocessing across boards for speed.

Run: python -m scripts.audit_recognition
     python -m scripts.audit_recognition --grid 6 --min-prod-conf 0.85
"""
import argparse
import cv2
import json
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.settings import settings
from app.cell_extract import split_cells, preprocess_cell
from app.recognition import load_templates, _template_match_verified


# Loaded once per worker process by init_worker
_worker_templates = None
_worker_filter = None  # (grid_size_filter_or_None, min_prod_conf)


def init_worker(templates_dir: str, grid_filter, min_prod_conf):
    global _worker_templates, _worker_filter
    _worker_templates = load_templates(templates_dir)
    _worker_filter = (grid_filter, min_prod_conf)


def _normalize(letter: str) -> str:
    """Normalize bare Q to QU so template/production comparisons are apples-to-apples."""
    return "QU" if letter == "Q" else letter


def process_one(args):
    """Run template matching on every cell of one debug capture.

    Returns a dict with summary stats + per-disagreement records (no images,
    just enough info to re-extract a cell later).
    """
    debug_dir, ts = args
    debug_dir = Path(debug_dir)
    result_path = debug_dir / f"{ts}_result.json"
    warp_path = debug_dir / f"{ts}_warp.png"

    try:
        with open(result_path) as f:
            result = json.load(f)
    except Exception:
        return None

    board = result.get("board")
    grid_size = result.get("grid_size")
    confs = result.get("confidences")
    if not board or not grid_size or not confs:
        return None
    grid_filter, min_prod_conf = _worker_filter
    if grid_filter is not None and grid_size != grid_filter:
        return None
    # Guard against jagged boards (older captures with partial recognition)
    if len(board) != grid_size or any(len(row) != grid_size for row in board):
        return None
    if len(confs) != grid_size or any(len(row) != grid_size for row in confs):
        return None

    warped = cv2.imread(str(warp_path), cv2.IMREAD_GRAYSCALE)
    if warped is None:
        return None

    cells = split_cells(warped, grid_size, settings.CELL_INSET)

    agreements = 0
    disagreements = []
    unrecognized = 0
    agreement_tpl_confs = []
    disagreement_tpl_confs = []
    per_letter_total = Counter()
    per_letter_agree = Counter()

    t0 = time.perf_counter()
    for r in range(grid_size):
        for c in range(grid_size):
            idx = r * grid_size + c
            proc = preprocess_cell(cells[idx])
            tpl_letter, tpl_conf = _template_match_verified(proc, _worker_templates, use_structural_disambig=False)
            prod_letter = board[r][c]

            if prod_letter in ("?", "", None):
                unrecognized += 1
                continue

            prod_conf = confs[r][c]
            if prod_conf is None:
                prod_conf = 0.0
            if prod_conf < min_prod_conf:
                continue

            tl = _normalize(tpl_letter)
            pl = _normalize(prod_letter)

            per_letter_total[pl] += 1
            if tl == pl:
                agreements += 1
                agreement_tpl_confs.append(tpl_conf)
                per_letter_agree[pl] += 1
            else:
                disagreement_tpl_confs.append(tpl_conf)
                disagreements.append({
                    "ts": ts, "r": r, "c": c,
                    "prod": pl, "prod_conf": float(prod_conf),
                    "tpl": tl, "tpl_conf": float(tpl_conf),
                    "grid_size": grid_size,
                })
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return {
        "grid_size": grid_size,
        "elapsed_ms": elapsed_ms,
        "agreements": agreements,
        "unrecognized": unrecognized,
        "disagreements": disagreements,
        "agreement_tpl_confs": agreement_tpl_confs,
        "disagreement_tpl_confs": disagreement_tpl_confs,
        "per_letter_total": dict(per_letter_total),
        "per_letter_agree": dict(per_letter_agree),
    }


def _percentiles(values, ps):
    if not values:
        return [0.0] * len(ps)
    s = sorted(values)
    n = len(s)
    return [s[min(int(p * n), n - 1)] for p in ps]


def _safe_unlink(p):
    try:
        p.unlink()
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=None, help="Only audit boards of this grid size (e.g. 6)")
    parser.add_argument("--min-prod-conf", type=float, default=0.0,
                        help="Skip cells where production confidence is below this threshold")
    args = parser.parse_args()

    templates = load_templates(str(settings.TEMPLATES_DIR))
    if not templates:
        print("ERROR: No templates loaded from", settings.TEMPLATES_DIR)
        return 1
    print(f"Loaded {len(templates)} templates")
    if args.grid:
        print(f"Filter: grid_size = {args.grid}")
    if args.min_prod_conf > 0:
        print(f"Filter: production confidence >= {args.min_prod_conf}")

    debug_dir = PROJECT_ROOT / "debug"
    timestamps = sorted(
        f.replace("_result.json", "")
        for f in os.listdir(debug_dir)
        if f.endswith("_result.json")
    )
    print(f"Found {len(timestamps)} debug captures")

    workers = max(1, cpu_count() - 1)
    print(f"Running across {workers} workers...\n")

    args_iter = [(str(debug_dir), ts) for ts in timestamps]
    t_total = time.perf_counter()
    with Pool(workers, initializer=init_worker,
              initargs=(str(settings.TEMPLATES_DIR), args.grid, args.min_prod_conf)) as pool:
        results = pool.map(process_one, args_iter, chunksize=8)
    wall_s = time.perf_counter() - t_total

    # Aggregate
    boards_processed = 0
    skipped = 0
    total_cells = 0
    total_agreements = 0
    total_unrecognized = 0
    all_disagreements = []
    per_board_times = defaultdict(list)
    agreement_tpl_confs = []
    disagreement_tpl_confs = []
    per_letter_total = Counter()
    per_letter_agree = Counter()

    for r in results:
        if r is None:
            skipped += 1
            continue
        boards_processed += 1
        gs = r["grid_size"]
        per_board_times[gs].append(r["elapsed_ms"])
        total_agreements += r["agreements"]
        total_unrecognized += r["unrecognized"]
        all_disagreements.extend(r["disagreements"])
        agreement_tpl_confs.extend(r["agreement_tpl_confs"])
        disagreement_tpl_confs.extend(r["disagreement_tpl_confs"])
        per_letter_total.update(r["per_letter_total"])
        per_letter_agree.update(r["per_letter_agree"])
        total_cells += r["agreements"] + len(r["disagreements"]) + r["unrecognized"]

    if total_cells == 0:
        print("No cells processed. Exiting.")
        return 0
    counted = total_agreements + len(all_disagreements)

    print("=" * 64)
    print(f"Boards processed: {boards_processed}  (skipped: {skipped})")
    print(f"Wall clock: {wall_s:.1f}s")
    print(f"Total cells: {total_cells}  (unrecognized in prod: {total_unrecognized})")
    if counted:
        print(f"Agreements:   {total_agreements} ({100*total_agreements/counted:.2f}%)")
        print(f"Disagreements: {len(all_disagreements)} ({100*len(all_disagreements)/counted:.2f}%)")
    print()

    print("Template-only timing per board (single-threaded equivalent):")
    for size in sorted(per_board_times):
        times = per_board_times[size]
        times_sorted = sorted(times)
        median = times_sorted[len(times_sorted) // 2]
        mean = sum(times) / len(times)
        print(f"  {size}x{size}: n={len(times):4d}  mean={mean:6.1f}ms  median={median:6.1f}ms  max={max(times):6.1f}ms")
    print()

    print("Disagreement confusion (top 25, production_letter -> template_letter):")
    patterns = Counter((d["prod"], d["tpl"]) for d in all_disagreements)
    for (prod, tpl), count in patterns.most_common(25):
        print(f"  {prod:>2} -> {tpl:<2}  {count:4d}")
    print()

    print("Per-letter template agreement rate (sorted by miss rate, descending):")
    rows = []
    for letter in sorted(per_letter_total):
        total = per_letter_total[letter]
        agree = per_letter_agree.get(letter, 0)
        miss = total - agree
        rate = 100 * agree / total if total else 0
        rows.append((letter, total, agree, miss, rate))
    rows.sort(key=lambda r: r[4])
    for letter, total, agree, miss, rate in rows:
        bar = "#" * int(rate / 4)
        print(f"  {letter:>2}  n={total:5d}  agree={agree:5d}  miss={miss:4d}  {rate:5.1f}%  {bar}")
    print()

    print("Template-confidence distribution (deciles):")
    deciles = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    pa = _percentiles(agreement_tpl_confs, deciles)
    pd = _percentiles(disagreement_tpl_confs, deciles)
    print(f"  percentile:  {'  '.join(f'{int(p*100):>3}%' for p in deciles)}")
    print(f"  agreements:  {'  '.join(f'{v:.2f}' for v in pa)}")
    print(f"  disagreements:{' '.join(f' {v:.2f}' for v in pd)}")
    print()

    print("Disagreements by grid size:")
    by_size = Counter(d["grid_size"] for d in all_disagreements)
    for size in sorted(per_board_times):
        total_cells_for_size = size * size * len(per_board_times[size])
        miss = by_size.get(size, 0)
        pct = 100 * miss / total_cells_for_size if total_cells_for_size else 0
        print(f"  {size}x{size}: {miss} disagreements ({pct:.2f}% of {total_cells_for_size} cells)")
    print()

    # Sample cells for manual review
    out_dir = PROJECT_ROOT / "debug_audit"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*.png"):
        _safe_unlink(old)

    # B_highprod = production was very confident -> if disagreed, likely template wrong (missing template)
    # C_lowprod  = production was uncertain -> likely template right (production error)
    # D_conflict = both confident -> the most interesting disputes
    high = [d for d in all_disagreements if d["prod_conf"] >= 0.80]
    low = [d for d in all_disagreements if d["prod_conf"] < 0.80]
    conflict = [d for d in all_disagreements if d["prod_conf"] >= 0.90 and d["tpl_conf"] >= 0.90]

    samples_B = sorted(high, key=lambda d: -d["prod_conf"])[:30]
    samples_C = sorted(low, key=lambda d: d["prod_conf"])[:30]
    samples_D = sorted(conflict, key=lambda d: -(d["prod_conf"] + d["tpl_conf"]))[:30]

    def save_samples(samples, prefix):
        # Group by ts so we read each warp PNG only once
        by_ts = defaultdict(list)
        for i, d in enumerate(samples):
            by_ts[d["ts"]].append((i, d))
        for ts, items in by_ts.items():
            warped = cv2.imread(str(debug_dir / f"{ts}_warp.png"), cv2.IMREAD_GRAYSCALE)
            if warped is None:
                continue
            gs = items[0][1]["grid_size"]
            cells = split_cells(warped, gs, settings.CELL_INSET)
            for i, d in items:
                cell = cells[d["r"] * gs + d["c"]]
                cell_resized = cv2.resize(cell, (120, 120))
                fname = (f"{prefix}_{i:02d}_{gs}x{gs}_{ts}_r{d['r']}c{d['c']}_"
                         f"PROD-{d['prod']}-{d['prod_conf']:.2f}_"
                         f"TPL-{d['tpl']}-{d['tpl_conf']:.2f}.png")
                cv2.imwrite(str(out_dir / fname), cell_resized)

    save_samples(samples_B, "B_highprod")
    save_samples(samples_C, "C_lowprod")
    save_samples(samples_D, "D_conflict")
    print(f"Saved sample disagreement cells to {out_dir}/")
    print("  B_highprod_*  = production was very confident (likely template missing/wrong)")
    print("  C_lowprod_*   = production was uncertain (likely template correct, production error)")
    print("  D_conflict_*  = both methods confident (genuinely interesting disputes)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
