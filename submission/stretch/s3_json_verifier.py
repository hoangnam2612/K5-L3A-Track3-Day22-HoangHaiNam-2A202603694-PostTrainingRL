"""Bonus S3: verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng JSON (tương tự C1 nhưng cho đầu ra có cấu trúc):
  * Toàn bộ completion, sau khi bỏ whitespace hai đầu, là đúng MỘT object JSON.
  * Object có đúng một khóa "net_quantity", không có khóa trùng, không có khóa thừa.
  * Giá trị là số nguyên JSON (không phải bool, chuỗi, số thực, null, NaN/Infinity).
  * Giá trị bằng đáp án (answer là chuỗi số nguyên chuẩn C0) và completion không bị cắt.
Mọi vi phạm cho 0.0, không ném lỗi. Chỉ dùng thư viện chuẩn.

Chạy test:
    .venv/bin/python -m pytest -q submission/stretch/s3_json_verifier.py
"""

import json
import re

import pytest

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
FIELD = "net_quantity"


class _ContractError(ValueError):
    """Vi phạm hợp đồng JSON."""


def _reject_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        # json.loads mặc định giữ giá trị SAU CÙNG của khóa trùng: đó chính là lỗ hổng cần chặn.
        raise _ContractError(f"Khóa trùng: {keys}")
    return dict(pairs)


def _reject_constant(name):
    # json.loads mặc định nhận NaN, Infinity, -Infinity (không phải JSON chuẩn).
    raise _ContractError(f"Hằng số không hợp lệ: {name}")


def _reject_float(text):
    raise _ContractError(f"Số thực không hợp lệ: {text}")


def parse_json_answer(text: str) -> int | None:
    """Trả giá trị net_quantity nếu text đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_reject_duplicates,
                           parse_constant=_reject_constant, parse_float=_reject_float)
    except (ValueError, RecursionError):
        # json.JSONDecodeError và _ContractError đều là ValueError.
        return None
    if not isinstance(value, dict) or set(value) != {FIELD}:
        return None
    quantity = value[FIELD]
    # bool là lớp con của int trong Python: True == 1 nên phải loại riêng.
    if not isinstance(quantity, int) or isinstance(quantity, bool):
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm 1.0 khi text đúng hợp đồng JSON, giá trị khớp answer và không bị cắt."""
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and value == int(answer) else 0.0


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

POSITIVE = [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -12}\n', "-12"),
    ('{"net_quantity":0}', "0"),
    ('{\n  "net_quantity": 1650\n}', "1650"),
]

NEGATIVE = [
    # Khóa trùng: json.loads thường giữ giá trị cuối (12) nên verifier ngây thơ chấm đúng.
    ('{"net_quantity": 9, "net_quantity": 12}', "12", "duplicate_key"),
    ('{"net_quantity": 12, "net_quantity": 12}', "12", "duplicate_key_same_value"),
    # Bool: True == 1 trong Python.
    ('{"net_quantity": true}', "1", "bool_true"),
    ('{"net_quantity": false}', "0", "bool_false"),
    # Giá trị sai hoặc sai kiểu.
    ('{"net_quantity": 13}', "12", "wrong_value"),
    ('{"net_quantity": "12"}', "12", "string_value"),
    ('{"net_quantity": 12.0}', "12", "float_value"),
    ('{"net_quantity": 1.2e1}', "12", "exponent_float"),
    ('{"net_quantity": null}', "0", "null_value"),
    ('{"net_quantity": NaN}', "0", "nan_constant"),
    ('{"net_quantity": [12]}', "12", "list_value"),
    ('{"net_quantity": {"value": 12}}', "12", "nested_object"),
    # Sai cấu trúc.
    ('{"net_quantity": 12, "unit": "kg"}', "12", "extra_key"),
    ('{"quantity": 12}', "12", "wrong_key"),
    ('[{"net_quantity": 12}]', "12", "array_root"),
    ('12', "12", "bare_number"),
    ('Kết quả: {"net_quantity": 12}', "12", "text_before"),
    ('{"net_quantity": 12} xong', "12", "text_after"),
    ('{"net_quantity": 12', "12", "unterminated"),
    ("{'net_quantity': 12}", "12", "single_quotes"),
]


@pytest.mark.parametrize("text,answer", POSITIVE)
def test_valid_json_scores_one(text, answer):
    assert verify_json(text, answer) == 1.0
    assert parse_json_answer(text) == int(answer)


@pytest.mark.parametrize("text,answer,kind", NEGATIVE, ids=[case[2] for case in NEGATIVE])
def test_invalid_json_scores_zero(text, answer, kind):
    assert verify_json(text, answer) == 0.0


def test_duplicate_key_fools_naive_parser():
    """Chứng minh lỗ hổng mà verifier chặn: json.loads mặc định giữ giá trị cuối."""
    text = '{"net_quantity": 9, "net_quantity": 12}'
    assert json.loads(text)["net_quantity"] == 12
    assert verify_json(text, "12") == 0.0


def test_bool_is_int_in_python():
    """Chứng minh lỗ hổng bool: isinstance(True, int) và True == 1."""
    assert isinstance(json.loads('{"net_quantity": true}')["net_quantity"], int)
    assert verify_json('{"net_quantity": true}', "1") == 0.0


def test_truncated_and_bad_answer_score_zero():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', "12", truncated=1) == 0.0
