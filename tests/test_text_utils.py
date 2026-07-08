import datetime

import pytest

from pneumonia_detection import text_utils


@pytest.mark.parametrize("code, prefix", [
    (1, "Timestamp: "),
    (2, "Timestamp: "),
    (3, "Date now: "),
    (4, "Date today: "),
])
def test_date_time_prefixes(code, prefix):
    result = text_utils.date_time(code)
    assert result.startswith(prefix)


def test_date_time_format_code_1_is_parseable():
    result = text_utils.date_time(1)
    stamp = result.replace("Timestamp: ", "")
    parsed = datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    assert isinstance(parsed, datetime.datetime)


def test_date_time_code_4_matches_today():
    result = text_utils.date_time(4)
    assert str(datetime.date.today()) in result


def test_date_time_unknown_code_returns_none():
    assert text_utils.date_time(99) is None
    assert text_utils.date_time(0) is None


def test_debug_prints_value(capsys):
    text_utils.debug("hello")
    captured = capsys.readouterr()
    assert "hello" in captured.out
    assert "-" * 40 in captured.out


@pytest.mark.parametrize("raw, expected", [
    ("normal", "Normal"),
    ("PNEUMONIA", "Pneumonia"),
    ("chest_x_ray", "Chest X Ray"),
    ("class-1", "Class  "),
    ("a1b2c3", "A B C "),
])
def test_name_correct(raw, expected):
    assert text_utils.name_correct(raw) == expected


def test_name_correct_preserves_comma_and_colon():
    assert text_utils.name_correct("a,b:c") == "A,B:C"


def test_name_correct_empty_string():
    assert text_utils.name_correct("") == ""
