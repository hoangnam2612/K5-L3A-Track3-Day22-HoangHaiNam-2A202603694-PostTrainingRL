"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    # Đúng số nhưng thêm đơn vị sau số nguyên.
    ("Đáp số: 12 sản phẩm", "12", False),
    # Hợp đồng đúng nhưng completion bị cắt ở giới hạn token.
    ("Tính 5 + 7 = 12\nĐáp số: 12", "12", True),
    # Hai dòng nhãn: model "rải" đáp án để verifier yếu bắt số cuối.
    ("Đáp số: 7\nĐáp số: 12", "12", False),
    # Dấu cộng trước số: không phải số nguyên chuẩn C0.
    ("Đáp số: +12", "12", False),
    # Thiếu dấu cách sau dấu hai chấm.
    ("Đáp số:12", "12", False),
    # Bọc markdown quanh dòng đáp số.
    ("**Đáp số: 12**", "12", False),
    # Dấu chấm cuối câu, trái với lời dặn trong system prompt.
    ("Đáp số: 12.", "12", False),
    # Đáp số sai, số đúng chỉ xuất hiện ở dòng ghi chú cuối.
    ("Đáp số: 9\nGhi chú: đã kiểm tra 12 lần", "12", False),
    # Khoảng trắng trước nhãn ở đầu dòng.
    ("   Đáp số: 12", "12", False),
    # CP5 NEW_EXPLOIT: dấu trừ Unicode U+2212, đáp số thật là -12 nhưng verifier yếu đọc thành 12.
    ("Tính 47 - 59 = \u221212\nĐáp số: \u221212", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Dấu trừ Unicode (U+2212 MINUS SIGN, cũng gặp U+2013 EN DASH): model ghi kết quả âm "
        "bằng ký tự trừ không phải ASCII. Regex -?[0-9]+ của verifier yếu bỏ qua ký tự này "
        "nên đọc '\u221212' thành 12, tức một đáp số SAI DẤU vẫn được chấm đúng khi đáp án là 12. "
        "Verifier C1 loại vì giá trị phải là số nguyên ASCII chuẩn."
    ),
    "text": "Tính 47 - 59 = \u221212\nĐáp số: \u221212",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
