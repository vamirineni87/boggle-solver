# Boggle Solver — Project Guide

## What This Project Does
FastAPI server that receives iPhone screenshots of Boggle boards, auto-detects the grid (4x4/5x5/6x6), recognizes letters with template matching (EasyOCR only as a tiebreaker for uncertain cells), solves via Trie+DFS, and pushes results via ntfy.sh.

## Architecture
```
POST /solve (multipart form or raw image body)
  → decode (OpenCV)
  → detect_board_and_warp()    [board_detect.py]  — cell-grouping → contour → Hough → center crop, then perspective warp
  → infer_grid_size()          [board_detect.py]  — cell contour counting
  → split_cells()              [cell_extract.py]  — uniform grid on warped square with edge inset
  → recognize_cells()          [recognition.py]   — template matching primary; full-board EasyOCR tiebreaker for low-confidence cells
  → solve()                    [solver.py]        — Trie + DFS with bitmask visited
  → send_notification()        [notifier.py]      — ntfy.sh (background, non-blocking)
  → _save_debug_artifacts()    [server.py]        — debug/<ts>_result.json always; images only when DEBUG
  → return JSON response
```

## Project Layout
```
app/
  server.py          FastAPI app: /health, /solve, /debug/cells, /api/settings (GET/POST), /settings page
  settings.py        Dataclass config with env overrides + live-editable field registry
  board_detect.py    Board localization + perspective warp + grid size inference
  cell_extract.py    Cell cropping, CLAHE/Otsu, bbox-normalize, montage debug view
  recognition.py     Template matching (primary) + EasyOCR tiebreaker + Q→QU
  solver.py          TrieNode (__slots__), Trie, DFS with bitmask visited, returns word start positions
  notifier.py        Async ntfy.sh POST (NOTIFY_WORDS_PER_GROUP words per length, sorted by board position)
  metrics.py         StageTimer context manager for per-stage timing
scripts/
  calibration.py         Board detection verify, OCR test, template capture
  audit_recognition.py   Re-run template matching over all debug captures vs. served board
  replay_last.py         Replay latest N debug captures through current pipeline and diff
  e2e_check.py           Full pipeline on one image, prints board + timings
  diagnose_detection.py  Why board detection fails on a screenshot
  diagnose_cell.py       Score one cell (<ts> <row> <col>) against every template
  check_disagreements.py Cells where EasyOCR and templates disagree
  sample_confusion.py    Dump sample cells for a confusion pair (e.g. T I)
  check_spur.py          G-spur ratio check for G/O/C disambiguation
templates/letters/   26 game-font templates (A–Z with QU.png), 64x64, bbox-normalized at load
tests/               pytest suite (37 tests): solver, board_detect, recognition, settings
dictionary.txt         TWL06 word list (~137k words)
dictionary_common.txt  Common-word subset (~23k words), used when COMMON_WORDS_ONLY=true (default)
debug/               Per-request artifacts (gitignored)
run.bat              Starts the server on port 10001
```

## Environment
- Machine: A9950X3D2 (Ryzen 9 9950X3D2, RTX 5070 Ti). Moved here from DESKTOP-ASHOK on 2026-11-29.
- Python: uv venv at `E:\venvs\boggle` on **Python 3.13**. The system Python is 3.15, and easyocr's scikit-image dependency has no 3.15 wheel yet. Never `pip install` into the global Python.
- torch is the CUDA build (cu130) and sees the GPU, but EasyOCR stays `gpu=False`: on this CPU a full-board read takes ~300ms, versus ~660ms on the GPU.
- `python` below means `E:\venvs\boggle\Scripts\python.exe`. Activate the venv first with `E:\venvs\boggle\Scripts\activate`.

## Commands
```bash
# Create venv + install pinned dependencies (one-time)
uv venv E:\venvs\boggle --python 3.13
uv pip install --python E:\venvs\boggle\Scripts\python.exe -r requirements.txt

# Run server (port 10001)
run.bat     # or: python -m uvicorn app.server:app --host 0.0.0.0 --port 10001

# Run tests
python -m pytest tests/ -v

# Calibration / template capture
python -m scripts.calibration <screenshot.png> [--grid-size 4] [--save-templates]

# Recognition audit + replay over debug captures
python -m scripts.audit_recognition
python -m scripts.replay_last 10

# Test solve endpoint
curl -F "file=@screenshot.png" http://localhost:10001/solve

# Debug cell extraction
curl -F "file=@screenshot.png" http://localhost:10001/debug/cells -o cells.png

# Live settings
curl http://localhost:10001/api/settings
curl -X POST -H "Content-Type: application/json" -d '{"NOTIFY_WORDS_PER_GROUP": 10}' http://localhost:10001/api/settings
```

## Key Design Decisions
- **Board detection**: cell-grouping runs first (immune to the "Minimum N characters!" banner fused to 6x6 boards), then contour, Hough, center-crop fallback.
- **Not-a-board rejection**: if more than half the cells score below `OCR_CONFIDENCE_THRESHOLD` (`is_probably_not_board()`), EasyOCR is skipped and `/solve` returns 422 `{"error": "not_a_board"}` with no notification. Real boards have 0–1 weak cells; wrong screenshots (home screen, mid-animation) have nearly all cells weak.
- **Grid size inference**: cell contour counting on warped board (16→4x4, 25→5x5, 36→6x6).
- **Template-primary recognition**: CLAHE → Otsu → bbox-normalize each cell so cell and template share letter scale, then TM_CCOEFF_NORMED against the 26 templates, filtered by hole count (±1). Cells with <20 dark pixels become `?`.
- **EasyOCR tiebreaker**: runs on the full inverted board only if some cell's template conf < `OCR_CONFIDENCE_THRESHOLD` (0.50). Overrides a cell only when template conf < 0.50 AND EasyOCR conf > 0.80. Skipping it saves ~3–4s per request.
- **Structural R/P and C/G disambiguators** exist but are disabled (`use_structural_disambig=False`) because they were tuned for un-normalized cells.
- **Solver**: bitmask visited (int bitset) + TrieNode walking for O(1) prefix checks; returns each word's start position.
- **EasyOCR threading**: single-threaded batch, torch.set_num_threads(4), CPU mode (faster than GPU for this workload on the current machine).
- **Notification**: background task; min length 3 for ≤5x5, 4 for 6x6; up to `NOTIFY_WORDS_PER_GROUP` words per length group, sorted top-to-bottom/left-to-right by start cell; word list also logged pipe-joined.
- **Live settings**: `/api/settings` and the `/settings` mobile page edit a whitelisted set of fields in memory (not persisted). Changing `COMMON_WORDS_ONLY` or `MIN_WORD_LENGTH` rebuilds the trie.
- **Request handling**: accepts multipart form upload and raw image body (iOS Shortcuts compatibility).
- **1 uvicorn worker**: avoids duplicating PyTorch model + Trie in RAM.

## Configuration
All `Settings` fields are overridable via environment variables. ★ = also editable live via `/api/settings`.
- `NTFY_TOPIC` ★ — ntfy.sh topic (default "boggle-solver")
- `NTFY_URL` — ntfy server (default https://ntfy.sh)
- `MIN_WORD_LENGTH` ★ — minimum word length (default 3)
- `MAX_RESULTS` ★ — max words returned in JSON (default 50)
- `COMMON_WORDS_ONLY` ★ — use dictionary_common.txt (default true)
- `NOTIFY_WORDS_PER_GROUP` ★ — words per length group in ntfy (default 20)
- `OCR_CONFIDENCE_THRESHOLD` ★ — template conf below this triggers EasyOCR (default 0.50)
- `DEBUG` ★ — also save orig/warp/cells images per request (default false; result.json is always saved)
- `CELL_INSET` — fraction cropped from cell edges (default 0.15)
- `MAX_UPLOAD_BYTES` — upload limit (default 5,000,000)
- `TORCH_NUM_THREADS` — CPU threads for EasyOCR (default 4)
- `WARP_SIZE` — board warp resolution in px (default 400)
- `PORT` — server port (default 10001)

## Testing Notes
- Solver tests use hardcoded boards + mini dictionaries; one perf test uses the full dictionary (<500ms on 4x4)
- Board detection tests use synthetic OpenCV-generated grid images
- Recognition tests cover OCR text cleaning/confusion mapping and template loading/matching
- Settings tests cover type coercion, error handling, and trie rebuild triggers

## Common Issues
- **EasyOCR first run**: downloads ~100MB model to `~/.EasyOCR`; cached afterwards.
- **Same-second requests**: debug files are named by second (`%Y%m%d_%H%M%S`), so two requests within one second overwrite each other's `result.json`.
- **Windows firewall**: allow inbound TCP 10001 for iPhone access.
- **Metrics source**: `debug/*_result.json` (always written) holds board, confidences, detection method, rejection reason, and stage timings for every request. Image-based scripts (audit_recognition, replay_last, diagnose_*) need `DEBUG=true` captures.
- **422 not_a_board**: the screenshot wasn't a recognizable board (wrong screen, board mid-animation). Retake the screenshot.
- **"Q" handling**: recognition converts Q→QU; the solver iterates all chars per cell.
- **iOS Shortcut 422**: if iOS sends a raw body instead of multipart, the server handles both.
- **boggle-solver-plan.md** is the original (fixed-pixel, Tesseract) plan and is historical only.
