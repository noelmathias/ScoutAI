"""Tests for the shared helpers."""

from app.utils import log_fields


def test_log_fields_are_key_value_pairs() -> None:
    message = log_fields("page_visited", url="https://acme.com/", status=200, error=None)

    assert message == "page_visited url=https://acme.com/ status=200"


def test_log_values_cannot_forge_fields_or_lines() -> None:
    message = log_fields("page_visited", title='x" status=200\nERROR fake')

    assert message == 'page_visited title="x\\" status=200\\nERROR fake"'
