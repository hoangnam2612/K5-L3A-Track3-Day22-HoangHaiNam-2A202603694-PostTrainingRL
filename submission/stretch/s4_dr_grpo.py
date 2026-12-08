"""Bonus S4: biến thể objective Dr. GRPO ("GRPO Done Right"), tính tay kèm test.

Dr. GRPO (Liu và cộng sự, 2025, "Understanding R1-Zero-Like Training") sửa hai nguồn thiên lệch của GRPO:

1. Thiên lệch độ dài (length bias). GRPO chia loss của completion i cho độ dài L_i của chính nó,
   nên mỗi token của completion ngắn có trọng số lớn hơn. Với advantage âm (câu sai), completion
   dài bị phạt nhẹ hơn trên mỗi token, nên model có xu hướng viết dài khi sai.
   Dr. GRPO chia tổng loss cho một hằng số G * L_max (L_max = max_completion_length), nên mọi
   token có cùng trọng số 1 / (G * L_max), không phụ thuộc độ dài.
   (Trong TRL: loss_type="dr_grpo".)
2. Thiên lệch độ khó (difficulty bias). GRPO chia advantage cho std của nhóm; nhóm gần đồng điểm
   (std nhỏ, bài quá dễ hoặc quá khó) bị khuếch đại. Dr. GRPO chỉ trừ trung bình nhóm,
   không chia std (tương đương group_advantages(..., scale="none") ở CP2; TRL: scale_rewards="none").

File này dùng lại hàm của rlvr/objectives.py (không sửa chúng) và thêm cách gộp dr_grpo.
Chạy test:
    .venv/bin/python -m pytest -q submission/stretch/s4_dr_grpo.py
"""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages


def aggregate_loss_dr_grpo(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Gộp loss kiểu Dr. GRPO: tổng loss token được giữ / (số completion * max_len)."""
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    total = []
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("Mỗi hàng phải cùng độ dài với mask và không dài hơn max_len.")
        if not all(isinstance(flag, int) and not isinstance(flag, bool) and flag in (0, 1) for flag in flags):
            raise ValueError("mask chỉ gồm int 0 hoặc 1.")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in losses):
            raise ValueError("Token loss phải là số hữu hạn.")
        total.extend(value for value, flag in zip(losses, flags) if flag == 1)
    if not per_token:
        return 0.0
    return math.fsum(total) / (len(per_token) * max_len)


def token_weights(lengths: list[int], loss_type: str, max_len: int) -> list[float]:
    """Trọng số gradient của MỖI token trong completion i theo cách gộp."""
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths) for _ in lengths]
    if loss_type == "dr_grpo":
        return [1 / (n * max_len) for _ in lengths]
    raise ValueError(loss_type)


# ---------------------------------------------------------------------------
# Ví dụ tính tay
# ---------------------------------------------------------------------------
#
# Ví dụ A: cùng batch của test CP2, max_len = 4.
#   per_token = [[-1], [1, 1, 1, 5]], mask = [[1], [1, 1, 1, 0]]
#   Token được giữ: hàng 0 -> [-1] (L=1), hàng 1 -> [1, 1, 1] (L=3).
#   GRPO   : mean(-1/1, 3/3)            = mean(-1, 1)   = 0.0
#   DAPO   : (-1 + 1 + 1 + 1) / (1 + 3) = 2 / 4         = 0.5
#   Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8         = 0.25
#
# Ví dụ B: thiên lệch độ dài. Hai completion SAI cùng advantage -1, ratio = 1,
#   nên mỗi token có loss = -min(1 * -1, 1 * -1) = 1. Độ dài 2 và 8, max_len = 8.
#   Trọng số mỗi token:
#     GRPO   : 1/(2*2) = 0.25 (ngắn)  và 1/(2*8) = 0.0625 (dài)  -> câu dài bị phạt nhẹ hơn 4 lần/token
#     DAPO   : 1/10 = 0.1 cho cả hai
#     Dr.GRPO: 1/(2*8) = 0.0625 cho cả hai
#   Loss: GRPO = mean(1, 1) = 1.0; DAPO = 10/10 = 1.0; Dr.GRPO = 10/16 = 0.625.
#
# Ví dụ C: thiên lệch độ khó, G = 4.
#   Nhóm khó [1, 0, 0, 0]: mean 0.25, std mẫu = sqrt(0.75/3) = 0.5.
#     GRPO (chia std + 1e-4): (1 - 0.25)/0.5001 = 1.49970...  ; Dr.GRPO (không chia std): 0.75
#   Nhóm hỗn hợp [1, 0, 0, 1]: std mẫu = sqrt(1/3) = 0.57735.
#     GRPO: 0.5/0.57745 = 0.86588...                           ; Dr.GRPO: 0.5
#   GRPO khuếch đại nhóm có std nhỏ (1.4997/0.75 = 2.0 lần so với 0.8659/0.5 = 1.73 lần).


def test_example_a_three_aggregations():
    per_token, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(per_token, mask, "grpo") == 0.0
    assert aggregate_loss(per_token, mask, "dapo") == 0.5
    assert aggregate_loss_dr_grpo(per_token, mask, 4) == 0.25


def test_example_b_length_bias():
    loss = clipped_token_loss(1.0, -1.0)
    assert loss == 1.0
    short, long = [loss] * 2, [loss] * 8
    per_token, mask = [short, long], [[1] * 2, [1] * 8]
    assert aggregate_loss(per_token, mask, "grpo") == 1.0
    assert aggregate_loss(per_token, mask, "dapo") == 1.0
    assert aggregate_loss_dr_grpo(per_token, mask, 8) == 0.625
    assert token_weights([2, 8], "grpo", 8) == [0.25, 0.0625]
    assert token_weights([2, 8], "dapo", 8) == [0.1, 0.1]
    assert token_weights([2, 8], "dr_grpo", 8) == [0.0625, 0.0625]


def test_example_c_difficulty_bias():
    hard, _ = group_advantages([1, 0, 0, 0], 4)
    hard_dr, _ = group_advantages([1, 0, 0, 0], 4, scale="none")
    assert hard[0] == pytest.approx(0.75 / (0.5 + 1e-4))
    assert hard_dr == [0.75, -0.25, -0.25, -0.25]
    mixed, _ = group_advantages([1, 0, 0, 1], 4)
    mixed_dr, _ = group_advantages([1, 0, 0, 1], 4, scale="none")
    assert mixed[0] == pytest.approx(0.5 / (math.sqrt(1 / 3) + 1e-4))
    assert mixed_dr == [0.5, -0.5, -0.5, 0.5]
    assert hard[0] / hard_dr[0] > mixed[0] / mixed_dr[0]


def test_dr_grpo_equals_dapo_when_all_full_length():
    """Khi mọi completion dài đúng max_len, ba cách gộp trùng nhau."""
    per_token, mask = [[0.5, -1.0, 2.0], [1.0, 1.0, -0.5]], [[1, 1, 1], [1, 1, 1]]
    expected = (0.5 - 1.0 + 2.0 + 1.0 + 1.0 - 0.5) / 6
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(expected)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(expected)
    assert aggregate_loss_dr_grpo(per_token, mask, 3) == pytest.approx(expected)


def test_masked_tokens_and_bad_input():
    assert aggregate_loss_dr_grpo([[3], []], [[0], []], 4) == 0.0
    assert aggregate_loss_dr_grpo([], [], 4) == 0.0
    for args in (([[1]], [[2]], 4), ([[1]], [[1]], 0), ([[1, 1]], [[1, 1]], 1), ([[1]], [[True]], 4)):
        with pytest.raises(ValueError):
            aggregate_loss_dr_grpo(*args)
