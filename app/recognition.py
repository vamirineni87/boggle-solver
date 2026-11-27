import logging
from pathlib import Path

import cv2
import numpy as np

from app.cell_extract import preprocess_cell, normalize_letter_bbox

logger = logging.getLogger("boggle")

# Common OCR confusion mappings
CONFUSION_MAP = {
    "0": "O",
    "1": "I",
    "5": "S",
    "|": "I",
    "!": "I",
    "{": "C",
    "(": "C",
}


def load_templates(templates_dir: str) -> dict[str, np.ndarray] | None:
    """Load letter template images from a directory. Returns None if no templates found."""
    tpl_dir = Path(templates_dir)
    if not tpl_dir.exists():
        return None

    templates = {}
    for img_path in tpl_dir.glob("*.png"):
        letter = img_path.stem.upper()
        if letter.isalpha() or letter == "QU":
            tpl = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if tpl is not None:
                tpl = cv2.resize(tpl, (64, 64))
                _, tpl = cv2.threshold(tpl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                if np.mean(tpl) < 128:
                    tpl = cv2.bitwise_not(tpl)
                # Apply same bbox normalization as preprocess_cell so cells and
                # templates share the same letter-to-frame ratio.
                templates[letter] = normalize_letter_bbox(tpl, 64)

    return templates if templates else None


def _generate_synthetic_templates(size: int = 64) -> dict[str, np.ndarray]:
    """Generate synthetic letter templates using OpenCV's built-in font.

    These are a rough fallback for cells that EasyOCR's text detector misses
    (typically thin letters like I, V). Not accurate enough for primary recognition
    but useful for filling gaps.
    """
    templates = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        img = np.ones((size, size), dtype=np.uint8) * 255
        font_scale = 1.5
        thickness = 2
        text_size = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        x = (size - text_size[0]) // 2
        y = (size + text_size[1]) // 2
        cv2.putText(img, letter, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 0, thickness)
        templates[letter] = img
    return templates


def _count_holes(binary_img: np.ndarray) -> int:
    """Count enclosed regions (holes) in a binarized letter image."""
    inv = cv2.bitwise_not(binary_img)
    contours, hierarchy = cv2.findContours(inv, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    return sum(1 for i in range(len(hierarchy[0])) if hierarchy[0][i][3] != -1)


# Expected hole counts per letter (from game font templates)
TEMPLATE_HOLES = {
    "A": 1, "B": 2, "C": 0, "D": 1, "E": 0, "F": 0, "G": 0, "H": 0,
    "I": 0, "J": 0, "K": 0, "L": 0, "M": 0, "N": 0, "O": 1, "P": 1,
    "QU": 1, "R": 1, "S": 0, "T": 0, "U": 0, "V": 0, "W": 0, "X": 0,
    "Y": 0, "Z": 0,
}


def _template_match(cell_processed: np.ndarray, templates: dict[str, np.ndarray]) -> tuple[str, float]:
    """Match a preprocessed cell against all templates using normalized cross-correlation."""
    best_letter = "?"
    best_score = -1.0

    for letter, tpl in templates.items():
        result = cv2.matchTemplate(cell_processed, tpl, cv2.TM_CCOEFF_NORMED)
        score = result.max()
        if score > best_score:
            best_score = score
            best_letter = letter

    return best_letter, float(best_score)


def _disambiguate_cg(cell_processed: np.ndarray) -> str:
    """Distinguish C from G using center-right pixel density.

    G has a horizontal bar/spur extending inward from the right side at
    mid-height that C lacks. We check a center-right region for dark pixels.
    """
    h, w = cell_processed.shape
    center_right = cell_processed[int(h * 0.4):int(h * 0.6), int(w * 0.45):int(w * 0.8)]
    total_dark = max(np.sum(cell_processed < 128), 1)
    cr_dark = np.sum(center_right < 128)
    ratio = cr_dark / total_dark
    return "G" if ratio > 0.10 else "C"


def _disambiguate_rp(cell_processed: np.ndarray) -> str:
    """Distinguish R from P using lower-right quadrant pixel density.

    R has a diagonal leg extending into the lower-right area that P lacks.
    Across 76 validated samples: R min=0.121, P max=0.056 — clean separation.
    """
    h, w = cell_processed.shape
    lower_right = cell_processed[h // 2:, w // 2:]
    total_dark = max(np.sum(cell_processed < 128), 1)
    lr_dark = np.sum(lower_right < 128)
    ratio = lr_dark / total_dark
    return "R" if ratio > 0.08 else "P"


def _template_match_verified(
    cell_processed: np.ndarray,
    templates: dict[str, np.ndarray],
    use_structural_disambig: bool = True,
) -> tuple[str, float]:
    """Template match with structural verification.

    Applies hole-count verification and (optionally) R/P + C/G structural
    disambiguation. The disambiguators are tuned for un-normalized cells; pass
    use_structural_disambig=False when working with bbox-normalized inputs to
    let raw matching decide.
    """
    # Get all scores sorted
    scores = []
    for letter, tpl in templates.items():
        result = cv2.matchTemplate(cell_processed, tpl, cv2.TM_CCOEFF_NORMED)
        scores.append((letter, result.max()))
    scores.sort(key=lambda x: -x[1])

    if not scores:
        return "?", 0.0

    cell_holes = _count_holes(cell_processed)

    # Try each candidate, pick the first one with compatible hole count
    for letter, score in scores:
        expected_holes = TEMPLATE_HOLES.get(letter, 0)
        # Allow ±1 tolerance since hole detection isn't perfectly reliable
        if abs(cell_holes - expected_holes) <= 1:
            if use_structural_disambig:
                if letter in ("R", "P"):
                    correct = _disambiguate_rp(cell_processed)
                    if correct != letter:
                        correct_score = next((s for l, s in scores if l == correct), score)
                        return correct, float(correct_score)
                if letter in ("C", "G"):
                    correct = _disambiguate_cg(cell_processed)
                    if correct != letter:
                        correct_score = next((s for l, s in scores if l == correct), score)
                        return correct, float(correct_score)
            return letter, float(score)

    # If nothing matches with compatible holes, return top match anyway
    return scores[0][0], float(scores[0][1])


def init_easyocr():
    """Initialize EasyOCR reader for English."""
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        logger.info("EasyOCR reader initialized (CPU)")
        return reader
    except Exception as e:
        logger.error("Failed to init EasyOCR: %s", e)
        return None


def _easyocr_full_board(
    warped_gray: np.ndarray,
    grid_size: int,
    reader,
) -> dict[tuple[int, int], tuple[str, float]]:
    """Run EasyOCR on the full warped board image.

    Much more accurate than per-cell EasyOCR because the text detector
    works better with spatial context from multiple characters.
    Returns {(row, col): (letter, confidence)}.
    """
    # Invert: game has white letters on dark cells -> dark letters on white bg
    inverted = cv2.bitwise_not(warped_gray)

    results = reader.readtext(
        inverted,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        detail=1,
        paragraph=False,
        min_size=5,
        text_threshold=0.3,
        low_text=0.2,
    )

    cell_size = warped_gray.shape[0] / grid_size
    detections: dict[tuple[int, int], tuple[str, float]] = {}

    for bbox, text, conf in results:
        cx = (bbox[0][0] + bbox[2][0]) / 2
        cy = (bbox[0][1] + bbox[2][1]) / 2
        r = min(int(cy / cell_size), grid_size - 1)
        c = min(int(cx / cell_size), grid_size - 1)

        text = _clean_ocr_text(text)
        if not text:
            continue

        # Keep highest-confidence detection per cell
        if (r, c) not in detections or conf > detections[(r, c)][1]:
            detections[(r, c)] = (text, conf)

    return detections


def _clean_ocr_text(text: str) -> str:
    """Clean and normalize OCR output to a single letter."""
    text = text.upper().strip()
    if not text:
        return ""

    # Apply confusion map
    result = []
    for ch in text:
        result.append(CONFUSION_MAP.get(ch, ch))
    text = "".join(result)

    # Keep only alpha characters
    alpha = "".join(c for c in text if c.isalpha())
    if not alpha:
        return ""

    # Return first letter (or "QU" if Q detected)
    if alpha[0] == "Q":
        return "QU"
    return alpha[0]


# Real boards have at most ~1 low-confidence cell; a non-board screenshot
# (e.g. home screen) leaves most cells unmatched. Above this fraction we
# treat the image as "not a board".
NOT_BOARD_LOW_CONF_FRACTION = 0.5


def is_probably_not_board(confidences, confidence_threshold: float = 0.50) -> bool:
    """True if more than NOT_BOARD_LOW_CONF_FRACTION of cells are below threshold.

    Accepts a flat list or a 2D list of per-cell confidences.
    """
    flat = [c for row in confidences for c in (row if isinstance(row, list) else [row])]
    if not flat:
        return True
    low = sum(1 for c in flat if c < confidence_threshold)
    return low / len(flat) > NOT_BOARD_LOW_CONF_FRACTION


def recognize_cells(
    cells: list[np.ndarray],
    templates: dict[str, np.ndarray] | None,
    easyocr_reader,
    confidence_threshold: float = 0.75,
    warped_gray: np.ndarray | None = None,
    grid_size: int | None = None,
) -> tuple[list[list[str]], list[list[float]]]:
    """Recognize letters using template-primary pipeline.

    1. Run template matching on every cell. Audit shows ~99% accuracy on real
       6x6 boards once cells/templates share a bbox-normalized letter scale.
    2. If any cell's template confidence is below confidence_threshold, run
       full-board EasyOCR as a tiebreaker for those uncertain cells only.

    Falls back to synthetic OpenCV-font templates if real ones aren't loaded.
    """
    n = grid_size if grid_size else int(len(cells) ** 0.5)
    tpl = templates if templates else _generate_synthetic_templates()

    processed = [preprocess_cell(c) for c in cells]
    letters: list[str] = []
    confidences: list[float] = []
    for proc in processed:
        # Empty/glare cells: very few dark pixels means the cell has no real
        # letter. Skip template matching to avoid confident-wrong matches.
        if np.count_nonzero(proc < 128) < 20:
            letters.append("?")
            confidences.append(0.0)
            continue
        letter, conf = _template_match_verified(proc, tpl, use_structural_disambig=False)
        letters.append(letter)
        confidences.append(conf)

    # Fall back to EasyOCR only for cells where template is uncertain.
    low_conf_idxs = [i for i, c in enumerate(confidences) if c < confidence_threshold]
    if is_probably_not_board(confidences, confidence_threshold):
        # Most cells failed to match any letter: this isn't a board (wrong
        # screenshot). EasyOCR can't rescue it, so skip the multi-second pass.
        logger.info(
            "Template uncertain on %d/%d cells — likely not a board, skipping EasyOCR",
            len(low_conf_idxs), n * n,
        )
    elif low_conf_idxs and easyocr_reader is not None and warped_gray is not None:
        logger.info(
            "Template uncertain on %d/%d cells (conf < %.2f) — running EasyOCR tiebreaker",
            len(low_conf_idxs), n * n, confidence_threshold,
        )
        ocr = _easyocr_full_board(warped_gray, n, easyocr_reader)
        for i in low_conf_idxs:
            r, c = divmod(i, n)
            if (r, c) not in ocr:
                continue
            ocr_letter, ocr_conf = ocr[(r, c)]
            # Template and EasyOCR confidence scales aren't comparable (one is
            # cross-correlation, the other a softmax probability). Only let
            # EasyOCR override when template is genuinely uncertain AND
            # EasyOCR has a strong opinion. On agreement, keep template's conf.
            if ocr_letter == letters[i]:
                continue
            if confidences[i] < 0.50 and ocr_conf > 0.80:
                logger.info(
                    "EasyOCR override (%d,%d): tpl=%s(%.2f) -> ocr=%s(%.2f)",
                    r, c, letters[i], confidences[i], ocr_letter, ocr_conf,
                )
                letters[i] = ocr_letter
                confidences[i] = ocr_conf

    # Handle Q -> QU
    for i in range(len(letters)):
        if letters[i] == "Q":
            letters[i] = "QU"

    # Reshape to 2D
    board = [letters[r * n:(r + 1) * n] for r in range(n)]
    conf_2d = [confidences[r * n:(r + 1) * n] for r in range(n)]

    return board, conf_2d
