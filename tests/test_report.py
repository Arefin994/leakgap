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


def test_long_step_names_do_not_run_into_the_code():
    assert "(a_very_long_transformer_name)  L1.2" in str(
        Report([Row("preprocessing", "a_very_long_transformer_name")]))


def test_large_and_small_numbers_stay_readable():
    big = Row("groups", clean=-2.018e11, leaky=-3.388e10, gap=1.679e11, low=1.2e11, high=2.1e11, result="INFLATED")
    small = Row("spatial", clean=-3e-5, leaky=-1e-5, gap=2e-5, low=1e-5, high=3e-5, result="INFLATED")
    lines = str(Report([big, small])).splitlines()
    assert lines[1].split() == ["groups", "L3.2", "-2.02e+11", "-3.39e+10", "+1.68e+11",
                                "+1.2e+11", "to", "+2.1e+11", "INFLATED"]
    assert "+2e-05" in lines[2]


def test_latex_export():
    assert "tabular" in Report([Row("groups")]).to_frame().to_latex()
