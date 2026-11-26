import pytest

from promptlab.labels import INVALID
from promptlab.parsing import parse_output


@pytest.mark.parametrize("text,fmt,strict,lenient", [
    ("pending_transfer", "f0", "pending_transfer", "pending_transfer"),
    ("The intent is pending_transfer.", "f0", INVALID, "pending_transfer"),
    ("Pending_Transfer", "f0", INVALID, "pending_transfer"),
    ("other", "f0", "other", "other"),
    ("on the other hand", "f0", INVALID, INVALID),
    ("pending_transfer or failed_transfer", "f0", INVALID, INVALID),  # ambiguous => invalid, never guessed
    ('{"intent": "failed_transfer"}', "f1", "failed_transfer", "failed_transfer"),
    ('Sure: {"intent": "failed_transfer"}', "f1", INVALID, "failed_transfer"),
    ('```json\n{"intent":"failed_transfer"}\n```', "f1", INVALID, "failed_transfer"),
    ('{"intent": "refund_please"}', "f1", INVALID, INVALID),
    ('{"intent": "other"}', "f1", "other", "other"),
    ("garbage", "f1", INVALID, INVALID),
    ("", "f1", INVALID, INVALID),
])
def test_strict_and_lenient(text, fmt, strict, lenient):
    p = parse_output(text, fmt)
    assert (p.strict, p.lenient) == (strict, lenient)


def test_json_validity_levels():
    p = parse_output('Here: {"intent": "failed_transfer"}', "f1")
    assert (p.json_strict, p.json_extractable, p.schema_valid) == (False, True, False)
    p = parse_output('{"intent": "failed_transfer"}', "f1")
    assert (p.json_strict, p.json_extractable, p.schema_valid) == (True, True, True)


def test_hallucinated_label_flag():
    assert parse_output('{"intent": "refund_status"}', "f1").invalid_label
    assert parse_output("refund_status", "f0").invalid_label
    assert not parse_output("on the other hand", "f0").invalid_label
