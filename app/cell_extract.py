import cv2
import numpy as np

# CLAHE is stateless across apply() calls; reuse one instance.
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def split_cells(board_gray: np.ndarray, grid_size: int, inset: float = 0.15) -> list[np.ndarray]:
    """Split a warped square board image into individual cell images."""
    h, w = board_gray.shape
    cell_h = h / grid_size
    cell_w = w / grid_size
    inset_y = int(cell_h * inset)
    inset_x = int(cell_w * inset)

    cells = []
    for r in range(grid_size):
        for c in range(grid_size):
            y1 = int(r * cell_h) + inset_y
            y2 = int((r + 1) * cell_h) - inset_y
            x1 = int(c * cell_w) + inset_x
            x2 = int((c + 1) * cell_w) - inset_x
            cell = board_gray[y1:y2, x1:x2]
            cells.append(cell)

    return cells


def preprocess_cell(cell_gray: np.ndarray, target_size: int = 64) -> np.ndarray:
    """Preprocess a cell for template matching: CLAHE, binarize, bbox-normalize.

    The bbox-normalize step crops to the letter's tight bounding box, pads to a
    square preserving aspect ratio, then resizes to target_size. This makes
    template matching invariant to how much of the cell the letter occupies,
    which would otherwise let narrow templates (I) win against wider ones (T)
    when cell letters are larger than template letters.
    """
    resized = cv2.resize(cell_gray, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    enhanced = _CLAHE.apply(resized)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) < 128:
        binary = cv2.bitwise_not(binary)

    return normalize_letter_bbox(binary, target_size)


def normalize_letter_bbox(binary_img: np.ndarray, target_size: int = 64, padding: int = 2) -> np.ndarray:
    """Crop a binary image to the letter's bounding box, pad to square, resize.

    Input: binary image with dark letter on white background.
    Output: target_size x target_size image where the letter fills a consistent
    fraction of the frame, aspect ratio preserved (narrow I stays narrow).
    """
    ys, xs = np.where(binary_img < 128)
    if len(ys) == 0:
        return cv2.resize(binary_img, (target_size, target_size), interpolation=cv2.INTER_AREA)

    h, w = binary_img.shape
    y0 = max(0, int(ys.min()) - padding)
    y1 = min(h, int(ys.max()) + 1 + padding)
    x0 = max(0, int(xs.min()) - padding)
    x1 = min(w, int(xs.max()) + 1 + padding)

    cropped = binary_img[y0:y1, x0:x1]
    ch, cw = cropped.shape
    side = max(ch, cw)
    square = np.full((side, side), 255, dtype=np.uint8)
    pad_y = (side - ch) // 2
    pad_x = (side - cw) // 2
    square[pad_y:pad_y + ch, pad_x:pad_x + cw] = cropped

    return cv2.resize(square, (target_size, target_size), interpolation=cv2.INTER_AREA)


def make_cell_montage(cells: list[np.ndarray], grid_size: int, cell_display_size: int = 80) -> np.ndarray:
    """Create a montage image of all cells for debugging."""
    rows = []
    for r in range(grid_size):
        row_cells = []
        for c in range(grid_size):
            idx = r * grid_size + c
            cell = cells[idx]
            resized = cv2.resize(cell, (cell_display_size, cell_display_size))
            # Add border
            bordered = cv2.copyMakeBorder(resized, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=128)
            row_cells.append(bordered)
        rows.append(np.hstack(row_cells))
    return np.vstack(rows)
