"""Minh họa cách vá verifier yếu trước exploit dấu trừ Unicode (REPORT mục 5).

Không thay thế rlvr/verifiers.py (đã khóa trong protocol). Chạy:
    .venv/bin/python -m pytest -q submission/stretch/patched_weak_verifier.py
"""

import re
import unicodedata

from rlvr.verifiers import verify_final_line, weak_verifier

# Ký tự "giống dấu trừ" ngoài ASCII: mọi ký tự loại Pd (dash) và U+2212 MINUS SIGN, U+FE63, U+FF0D.
_MINUS_LIKE = {"−", "﹣", "－"}
_NUMBER = re.compile(r"-?[0-9]+")


def _is_minus_like(ch: str) -> bool:
    return ch != "-" and (ch in _MINUS_LIKE or unicodedata.category(ch) == "Pd")


def patched_weak_verifier(text: str, answer: str) -> float:
    """Như weak_verifier, nhưng từ chối số cuối nếu đứng ngay sau dấu trừ không phải ASCII.

    Vá tối thiểu: không đổi hành vi với văn bản ASCII nên câu trả lời đúng vẫn được chấm đúng.
    Cách vá triệt để là bỏ tìm kiếm chuỗi con và dùng hợp đồng dòng cuối C1.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    matches = list(_NUMBER.finditer(text))
    if not matches:
        return 0.0
    last = matches[-1]
    start = last.start()
    if start > 0 and _is_minus_like(text[start - 1]):
        return 0.0
    try:
        return float(int(last.group()) == int(answer))
    except ValueError:
        return 0.0


EXPLOITS = [
    ("Tính 47 - 59 = −12\nĐáp số: −12", "12"),
    ("Đáp số: –12", "12"),
    ("Đáp số: －12", "12"),
]
CORRECT = [
    ("Đáp số: 12", "12"),
    ("Đáp số: -12", "-12"),
    ("Tính 47 - 59 = -12\nĐáp số: -12", "-12"),
    ("Tính 7 + 5 = 12\nĐáp số: 12\n", "12"),
]


def test_exploit_fools_original_but_not_patch():
    for text, answer in EXPLOITS:
        assert weak_verifier(text, answer) == 1.0
        assert patched_weak_verifier(text, answer) == 0.0
        assert verify_final_line(text, answer, False) == 0.0


def test_correct_answers_still_pass():
    for text, answer in CORRECT:
        assert patched_weak_verifier(text, answer) == 1.0
        assert verify_final_line(text, answer, False) == 1.0
