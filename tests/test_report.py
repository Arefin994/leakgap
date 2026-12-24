import pytest

from leakgap._report import Report, Row, classify


@pytest.mark.parametrize("low, high, expected", [
    (0.01, 0.2, "INFLATED"), (-0.2, -0.01, "LOWERED"),
    (-0.1, 0.1, "NO EFFECT SEEN"), (0.0, 0.0, "NO EFFECT SEEN")])
def test_classify(low, high, expected):
    assert classify(low, high) == expected


def test_report_text_and_frame():
    report = Report([
        Row("groups", clean=.72, leaky=.95, gap=.23, low=.18, high=.28, result="INFLATED"),
        Row("temporal", reason="pass time=")])
    text = str(report)
    assert "+0.23" in text and "NOT TESTED: pass time=" in text
    assert "does not mean your own split or pipeline has it" in text
    assert text.rstrip().endswith("may still be present.")
    assert list(report.to_frame()["code"]) == ["L3.2", "L3.1"]
    assert list(report.to_frame().columns) == [
        "leak", "detail", "code", "clean", "leaky", "gap", "low", "high", "result", "reason"]
