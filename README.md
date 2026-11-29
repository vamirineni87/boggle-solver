# Boggle Solver

A FastAPI server that solves Boggle boards from iPhone screenshots. Take a screenshot, fire an iOS Shortcut, and get the answers as a push notification.

## How It Works

```
iPhone Screenshot
  → iOS Shortcut (POST to server)
    → Auto-detect board region (contour detection + perspective warp)
      → Infer grid size (4x4 / 5x5 / 6x6)
        → Letter recognition (template matching; EasyOCR tiebreaker for uncertain cells)
          → Solve via Trie + DFS
            → Push notification (ntfy.sh)
```

## Prerequisites

- **Python 3.13**: easyocr needs scikit-image, which has no Python 3.15 wheel yet
- **[uv](https://docs.astral.sh/uv/)**: creates the venv and can download Python 3.13 itself

No system-level OCR install needed — EasyOCR is pure Python.

## Installation

```bash
cd boggle

# Create a project venv on Python 3.13 and install pinned dependencies (CUDA torch build)
uv venv E:\venvs\boggle --python 3.13
uv pip install --python E:\venvs\boggle\Scripts\python.exe -r requirements.txt
```

Run the commands below with the venv active (`E:\venvs\boggle\Scripts\activate`), or use `run.bat`, which calls the venv's Python directly.

On the first run, EasyOCR will download its English model (~100 MB). This is cached for future use.

## Quick Start

### 1. Start the server

```bash
run.bat
# or, with the venv active:
python -m uvicorn app.server:app --host 0.0.0.0 --port 10001
```

The server loads the dictionary (~137k words) and EasyOCR model at startup. This takes a few seconds.

### 2. Test with a screenshot

```bash
curl -F "file=@your_screenshot.png" http://localhost:10001/solve
```

Response:
```json
{
  "grid_size": 4,
  "board": [["C","A","T","S"], ["R","E","P","O"], ["B","O","N","E"], ["D","I","G","S"]],
  "words": ["BONES", "OPENS", "PONES", "..."],
  "word_count": 42,
  "processing_time": 445.1,
  "stage_timings": {"decode": 52.8, "board_detect": 62.4, "grid_infer": 1.7, "cell_split": 0.1, "recognize": 113.5, "solve": 6.3, "total": 445.1},
  "cell_confidences": [[0.95, 0.88, ...], ...]
}
```

### 3. Set up push notifications (ntfy.sh)

1. Install **ntfy** from the App Store (search "ntfy", by Philipp Heckel — free)
2. Open the app → tap **+** (Subscribe to topic)
3. Topic name: `boggle-solver`
4. Server: leave as `https://ntfy.sh` (default)
5. Tap **Subscribe**
6. In the subscription settings, enable **Instant delivery**
7. **Verify it works** — run this from your PC:
   ```bash
   curl -d "test notification" https://ntfy.sh/boggle-solver
   ```
   You should see a notification on your phone within 1-2 seconds.

If no notification appears:
- Check iOS Settings → Notifications → ntfy → make sure Allow Notifications is ON
- Enable **Lock Screen**, **Notification Center**, and **Banners**
- Make sure Instant delivery is enabled in the ntfy app subscription settings
- Try opening the ntfy app and pulling to refresh

### 4. Find your PC's IP address

Run this on your PC:
```bash
ipconfig
```
Look for your Wi-Fi or Ethernet adapter's **IPv4 Address** (e.g., `192.168.1.100`). Your iPhone must be on the **same Wi-Fi network**.

## iOS Shortcut Setup

Pick one of these three options:

### Option A: Share Sheet Shortcut (recommended)

Take a screenshot, tap Share, tap "Solve Boggle".

1. Open the **Shortcuts** app → tap **+** to create new
2. Tap the name at top → rename to **Solve Boggle**
3. Add actions in order:

**Action 1 — Receive the screenshot**
- Tap **Add Action** → search **"Receive"**
- Select **"Receive ___ input from ___"**
- Configure: **Receive Images input from Share Sheet**

**Action 2 — Send to server**
- Tap **+** → search **"Get Contents of URL"**
- URL: `http://<your-pc-ip>:10001/solve`
- Tap **Show More**:
  - Method: **POST**
  - Request Body: **Form**
  - Tap **Add new field** → choose **File**
  - Key: `file`
  - Value: tap the field → select **Shortcut Input**

**Action 3 (optional) — Confirmation**
- Tap **+** → search **"Show Notification"**
- Text: `Boggle sent! Check ntfy for results.`

4. Tap the **settings icon** (top right):
   - Enable **Show in Share Sheet**
   - Under Share Sheet Types → check **Images**
5. Tap **Done**

**Usage**: Screenshot → tap thumbnail → Share → **Solve Boggle**

### Option B: One-Tap Home Screen Button

Grabs the latest screenshot automatically — one tap to solve.

1. Create a new shortcut → name it **Solve Boggle**
2. Add actions:

**Action 1 — Get latest screenshot**
- **Add Action** → search **"Find Photos"**
- Tap **Add Filter** → set **Media Type** is **Screenshot**
- Tap **Sort By** → **Creation Date**, **Latest First**
- Toggle **Limit** ON → set to **1**

**Action 2 — Send to server**
- **Add Action** → search **"Get Contents of URL"**
- URL: `http://<your-pc-ip>:10001/solve`
- Tap **Show More**:
  - Method: **POST**
  - Request Body: **Form**
  - **Add new field** → **File** → Key: `file` → Value: select **Photos** (from step 1)

**Action 3 (optional)** — **Show Notification**: `Boggle solved!`

3. Tap **Done**
4. Add to Home Screen: settings icon → **Add to Home Screen** → choose an icon

**Usage**: Screenshot the Boggle board → tap the Home Screen icon

### Option C: Fully Automatic (zero taps)

Runs automatically every time you take a screenshot. iOS 15.4+ required.

1. Open Shortcuts → **Automation** tab → tap **+**
2. Select **Create Personal Automation**
3. Scroll to **Screenshot** (under Events) → tap it → **Next**
4. Add the same two actions as Option B:
   - Find Photos (latest 1 screenshot)
   - Get Contents of URL (POST to your server)
5. Tap **Next**
6. Toggle **OFF** "Ask Before Running" → confirm
7. Tap **Done**

**Usage**: Just take a screenshot. The solve fires automatically in the background.

> **Tip**: This triggers on *every* screenshot. To make it Boggle-only, add a **"Choose from Menu"** action before the HTTP request with options "Solve" / "Cancel".

**Note**: iOS Shortcuts may send the image as a raw body instead of a multipart form field. The server handles both formats automatically.

## Calibration (Optional but Recommended)

Calibration creates game-specific letter templates that improve OCR accuracy significantly.

```bash
# Auto-detect board and verify OCR accuracy
python -m scripts.calibration screenshot.png

# Override grid size if auto-detection is wrong
python -m scripts.calibration screenshot.png --grid-size 5

# Save cell crops as letter templates for fast matching
python -m scripts.calibration screenshot.png --save-templates
```

The calibration tool will:
- Display the detected + warped board region
- Show a cell montage for visual inspection
- Print OCR results per cell with confidence scores
- Optionally save templates to `templates/letters/`

Run `--save-templates` once with a clean screenshot where you know all the letters. This populates the template cache for accurate recognition. The repo already ships 26 game-font templates (A–Z, with `QU.png`).

### Diagnostic scripts

All read from `debug/` captures:

| Script | Purpose |
|--------|---------|
| `python -m scripts.audit_recognition` | Re-run template matching on every capture and compare to the served board |
| `python -m scripts.replay_last 10` | Replay the latest N captures through the current pipeline and diff |
| `python -m scripts.e2e_check <img>` | Run the full pipeline on one image, print board + timings |
| `python -m scripts.diagnose_detection <img>` | Explain why board detection fails |
| `python -m scripts.diagnose_cell <ts> <row> <col>` | Score one cell against every template |
| `python -m scripts.check_disagreements` | List cells where EasyOCR and templates disagree |
| `python -m scripts.sample_confusion T I [N]` | Dump sample cells for a confusion pair |
| `python -m scripts.check_spur` | G-spur ratio check for G/O/C |

## API Reference

### `GET /health`
Health check. Returns `{"status": "ok", "trie_loaded": true}`.

### `POST /solve`
Main endpoint. Accepts a screenshot as multipart form upload or raw image body.

**Request**: `multipart/form-data` with field `file`, or raw image body with `Content-Type: image/png`

**Response** (JSON):
| Field | Type | Description |
|-------|------|-------------|
| `grid_size` | int | Detected grid size (4, 5, or 6) |
| `board` | string[][] | 2D array of detected letters |
| `words` | string[] | Found words, sorted by length desc (top 50) |
| `word_count` | int | Number of words returned |
| `processing_time` | float | Total time in milliseconds |
| `stage_timings` | object | Per-stage breakdown (ms) |
| `cell_confidences` | float[][] | Template-match score per cell (or EasyOCR confidence if it overrode the cell) |

**Errors**:
- `400` — Not an image file, couldn't decode, or empty body
- `413` — File too large (max 5 MB)
- `422` — `{"error": "not_a_board", ...}`: more than half the cells matched no letter (e.g. home screen, or the board was mid-animation). No notification is sent.

### `POST /debug/cells`
Debug endpoint. Returns a PNG montage image of all extracted cells.

**Request**: multipart form with field `file` (raw body not supported here)
**Response**: `image/png`

### `GET /api/settings`
Returns `{"settings": {...}, "field_types": {...}}` for the live-editable fields.

### `POST /api/settings`
JSON body with any subset of editable fields, e.g. `{"NOTIFY_WORDS_PER_GROUP": 10}`. Returns `{"updated": {...}}`, or `400` with `{"errors": {...}}`. Changes live in memory only and reset on restart. Changing `COMMON_WORDS_ONLY` or `MIN_WORD_LENGTH` rebuilds the dictionary trie.

### `GET /settings`
Mobile-friendly settings page (open `http://<your-pc-ip>:10001/settings` on your phone).

## Configuration

All settings can be overridden via environment variables. ★ = also editable live via `/api/settings` / `/settings`.

| Variable | Default | Description |
|----------|---------|-------------|
| `NTFY_TOPIC` ★ | `boggle-solver` | ntfy.sh topic for push notifications |
| `NTFY_URL` | `https://ntfy.sh` | ntfy.sh server URL |
| `MIN_WORD_LENGTH` ★ | `3` | Minimum word length to find |
| `MAX_RESULTS` ★ | `50` | Maximum words in JSON response |
| `COMMON_WORDS_ONLY` ★ | `true` | Use `dictionary_common.txt` (~23k words) instead of full TWL06 |
| `NOTIFY_WORDS_PER_GROUP` ★ | `20` | Words per length group in the push notification |
| `OCR_CONFIDENCE_THRESHOLD` ★ | `0.50` | Template score below this triggers the EasyOCR tiebreaker |
| `DEBUG` ★ | `false` | Also save screenshot/warp/cell images per request (see Debug Mode) |
| `CELL_INSET` | `0.15` | Fraction cropped from cell edges (avoids grid lines) |
| `MAX_UPLOAD_BYTES` | `5000000` | Maximum upload file size |
| `TORCH_NUM_THREADS` | `4` | CPU threads for EasyOCR inference |
| `WARP_SIZE` | `400` | Board warp resolution in pixels |
| `PORT` | `10001` | Server port |

Example (Windows cmd):
```bash
set DEBUG=true && uvicorn app.server:app --host 0.0.0.0 --port 10001
```

## Debug Mode

Every `/solve` request writes a small `result.json`, so per-request metrics always accumulate. Set `DEBUG=true` (env var, or toggle on the `/settings` page) to also save the images:

```
debug/
  <YYYYMMDD_HHMMSS>_result.json   Always: board, confidences, detection method, rejection reason, words, stage timings
  <YYYYMMDD_HHMMSS>_orig.png      DEBUG only: original screenshot
  <YYYYMMDD_HHMMSS>_warp.png      DEBUG only: perspective-warped board
  <YYYYMMDD_HHMMSS>_cells.png     DEBUG only: cell extraction montage
```

The image-based diagnostic scripts need `DEBUG=true` captures. `debug/` is gitignored.

Use the `/debug/cells` endpoint for quick visual verification without enabling full debug mode.

## Windows Firewall

The server binds to `0.0.0.0:10001`. Windows Firewall blocks inbound connections by default. To allow your iPhone to reach the server:

1. Open **Windows Defender Firewall with Advanced Security**
2. Click **Inbound Rules** > **New Rule**
3. Rule Type: **Port**
4. Protocol: **TCP**, Specific port: **10001**
5. Action: **Allow the connection**
6. Profile: **Private** (your home network)
7. Name: `Boggle Solver`

Or via PowerShell (admin):
```powershell
New-NetFirewallRule -DisplayName "Boggle Solver" -Direction Inbound -Protocol TCP -LocalPort 10001 -Action Allow -Profile Private
```

## How the Solver Works

1. **Board Detection**: Tries four methods in order: **cell-grouping** (clusters the individual letter tiles; immune to the "Minimum N characters!" banner attached to 6x6 boards), then **largest square contour**, then **Hough lines**, then a **center crop**. The board is then perspective-warped to a 400×400 square. If more than half the cells then match no letter, the image is rejected as "not a board" (422) before the slow EasyOCR pass.

2. **Grid Size Inference**: Otsu threshold + contour counting on the warped board image. Cell-like contours are counted and mapped to the nearest grid size (16→4x4, 25→5x5, 36→6x6).

3. **Cell Extraction**: The warped square is divided into an NxN grid. Each cell is cropped with a 15% inset (to avoid grid lines), resized to 64×64, contrast-enhanced (CLAHE), binarized (Otsu), and then **bbox-normalized**: cropped to the letter, padded square and resized, so cells and templates share the same letter scale.

4. **Letter Recognition** (template-primary):
   - **Templates**: Each cell is matched against the 26 game-font templates (normalized cross-correlation). Candidates are filtered by enclosed-hole count (e.g. B=2, A/D/O/P/R=1). Near-empty cells become `?`.
   - **EasyOCR tiebreaker**: Runs only if some cell scores below `OCR_CONFIDENCE_THRESHOLD` (0.50). It reads the whole inverted board, and replaces a cell only when the template score is < 0.50 **and** EasyOCR is > 0.80. Clean boards skip it entirely, which saves ~3–4 s.
   - OCR confusions are auto-corrected: 0→O, 1→I, 5→S, |/!→I, (/{→C.
   - Q is always treated as QU (standard Boggle rule).

5. **Trie + DFS Solver**: The dictionary is loaded into a prefix tree at startup (common-word subset by default). DFS explores all paths from every cell (8-directional adjacency), using bitmask tracking to prevent cell revisits. Branches are pruned when no dictionary word starts with the current prefix. Results are sorted longest-first, and each word's start cell is recorded.

6. **Push Notification**: Words are sent to ntfy.sh as a background task, so the response isn't blocked. Each length group shows up to `NOTIFY_WORDS_PER_GROUP` (default 20) words, ordered by their start cell (top-to-bottom, left-to-right), plus counts per length. 4x4/5x5 boards include 3-letter words; 6x6 boards start at 4 letters.

## Performance (from 216 real requests in `debug/`)

Template-primary pipeline (since 2026-05-24), 6x6 boards where EasyOCR was skipped:

| Stage | Typical |
|-------|---------|
| decode | ~50 ms |
| board_detect | ~60–90 ms |
| recognize | ~110–300 ms |
| solve | ~5–15 ms |
| **total** | **~450–700 ms** |

When the EasyOCR tiebreaker runs, `recognize` jumps to ~4–8 s. The old EasyOCR-primary pipeline had a median total of ~3.5 s.

These numbers come from the previous PC. On the current machine (Ryzen 9 9950X3D2), a clean 6x6 solves in **~90 ms total**, and an EasyOCR full-board read takes ~300 ms on CPU.

## Running Tests

```bash
python -m pytest tests/ -v
```

37 tests covering:
- Solver correctness, QU handling, no-revisit, sort order, performance
- Board detection with synthetic grid images
- OCR text cleaning, confusion mapping, template matching
- Settings: type coercion, validation errors, trie rebuild triggers

## Project Structure

```
boggle/
  app/
    __init__.py
    server.py              FastAPI app: solve, debug, live settings API + page
    settings.py            Dataclass config + env overrides + editable-field registry
    board_detect.py        Cell-grouping/contour/Hough detection + perspective warp
    cell_extract.py        Cell cropping, CLAHE/Otsu, bbox-normalize
    recognition.py         Template matching + EasyOCR tiebreaker
    solver.py              Trie + DFS solver with bitmask visited
    notifier.py            ntfy.sh async push notifications
    metrics.py             Per-stage timing utility
  scripts/
    calibration.py         CLI calibration + template capture tool
    audit_recognition.py, replay_last.py, e2e_check.py, diagnose_*.py,
    check_*.py, sample_confusion.py   Diagnostics over debug/ captures
  templates/
    letters/               26 game-font letter templates (A–Z, QU)
  tests/
    test_solver.py         Solver unit tests
    test_board_detect.py   Board detection tests
    test_recognition.py    OCR/recognition tests
    test_settings.py       Settings + live-update tests
  dictionary.txt           TWL06 Scrabble word list (~137k words)
  dictionary_common.txt    Common-word subset (~23k words, default)
  requirements.txt         Python dependencies
  run.bat                  Start the server on port 10001
  boggle-solver-plan.md    Original design plan (historical)
  CLAUDE.md                Developer guide for Claude Code
  README.md                This file
```
