import cv2
import numpy as np
import pytest
from app.recognition import _clean_ocr_text, _template_match, load_templates


def test_clean_ocr_basic():
    assert _clean_ocr_text("A") == "A"
    assert _clean_ocr_text("a") == "A"
    assert _clean_ocr_text("Q") == "QU"
    assert _clean_ocr_text("q") == "QU"


def test_clean_ocr_confusion():
    assert _clean_ocr_text("0") == "O"
    assert _clean_ocr_text("1") == "I"
    assert _clean_ocr_text("5") == "S"


def test_clean_ocr_empty():
    assert _clean_ocr_text("") == ""
    assert _clean_ocr_text("  ") == ""
    assert _clean_ocr_text("123") == "I"  # "1" maps to "I"


def test_clean_ocr_multi_char():
    # Only first alpha char returned
    assert _clean_ocr_text("AB") == "A"
    assert _clean_ocr_text("QU") == "QU"


def test_load_templates_nonexistent():
    result = load_templates("/nonexistent/path")
    assert result is None


def test_template_match_synthetic():
    """Create two synthetic templates and verify matching works."""
    # Template for "A" - distinctive pattern
    tpl_a = np.zeros((64, 64), dtype=np.uint8)
    tpl_a[10:54, 10:54] = 255
    cv2.putText(tpl_a, "A", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)

    # Template for "B"
    tpl_b = np.zeros((64, 64), dtype=np.uint8)
    tpl_b[10:54, 10:54] = 255
    cv2.putText(tpl_b, "B", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)

    templates = {"A": tpl_a, "B": tpl_b}

    # Create a test cell that looks like "A"
    test_cell = np.zeros((64, 64), dtype=np.uint8)
    test_cell[10:54, 10:54] = 255
    cv2.putText(test_cell, "A", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3)

    letter, conf = _template_match(test_cell, templates)
    assert letter == "A"
    assert conf > 0.5


def test_not_board_rejects_mostly_unmatched():
    from app.recognition import is_probably_not_board
    # Home-screen screenshot from debug/20261126_204635: 13/16 cells < 0.5
    confs = [[0.31, 0.82, 0.14, 0.21], [0.1, 1.0, 0.24, 0.2],
             [0.11, 0.25, 0.13, 0.81], [0.05, 0.13, 0.27, -0.04]]
    assert is_probably_not_board(confs, 0.50)


def test_not_board_accepts_real_board_with_one_weak_cell():
    from app.recognition import is_probably_not_board
    confs = [[0.95] * 6 for _ in range(6)]
    confs[2][3] = 0.30
    assert not is_probably_not_board(confs, 0.50)


def test_not_board_flat_list_and_empty():
    from app.recognition import is_probably_not_board
    assert not is_probably_not_board([0.9] * 16, 0.50)
    assert is_probably_not_board([], 0.50)
