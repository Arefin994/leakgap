from dataclasses import asdict, dataclass

import pandas as pd

# Report order. Codes: Kapoor and Narayanan (2023), PMC10499856.
CODES = {
    "no_test_set": "L1.1",
    "exact_duplicates": "L1.4",
    "near_duplicates": "L1.4",
    "preprocessing": "L1.2",
    "resampling": "L1.2",
    "selection": "L1.3",
    "tuning": "-",
    "suspect": "L2",
    "temporal": "L3.1",
    "windows": "L3.1",
    "groups": "L3.2",
    "spatial": "L3.3",
}

FOOTER = """\
INFLATED means this leak would raise this model's score. It does not mean your own split or pipeline has it.
Leaks marked NOT TESTED, and leaks nobody described to leakgap, may still be present."""


@dataclass
class Row:
    leak: str
    detail: str = ""
    clean: float | None = None
    leaky: float | None = None
    gap: float | None = None
    low: float | None = None
    high: float | None = None
    result: str = "NOT TESTED"
    reason: str = ""


def classify(low, high):
    if low > 0:
        return "INFLATED"
    if high < 0:
        return "LOWERED"
    return "NO EFFECT SEEN"


def _numbers(row):
    """Format a row's scores: three decimals normally, three significant digits otherwise."""
    if row.gap is None:
        return ["-"] * 4
    kind = ".3f" if 0.1 <= max(abs(row.clean), abs(row.leaky)) < 1000 else ".3g"
    interval = f"{row.low:+{kind}} to {row.high:+{kind}}"
    return [f"{row.clean:{kind}}", f"{row.leaky:{kind}}", f"{row.gap:+{kind}}", interval]


class Report:
    def __init__(self, rows):
        self.rows = rows

    def to_frame(self):
        frame = pd.DataFrame([asdict(row) for row in self.rows])
        frame.insert(2, "code", frame["leak"].map(CODES))
        return frame

    def __str__(self):
        table = [["leak", "code", "clean", "leaky", "gap", "95% interval", "result"]]
        for row in self.rows:
            name = f"{row.leak} ({row.detail})" if row.detail else row.leak
            result = f"{row.result}: {row.reason}" if row.reason else row.result
            table.append([name, CODES[row.leak], *_numbers(row), result])
        widths = [max(map(len, column)) for column in zip(*table)]
        lines = []
        for cells in table:
            padded = [
                cell.rjust(width) if column in (2, 3, 4) else cell.ljust(width)
                for column, (cell, width) in enumerate(zip(cells, widths))]
            lines.append("  ".join(padded).rstrip())
        return "\n".join([*lines, "", FOOTER])

    __repr__ = __str__
