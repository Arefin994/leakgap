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


class Report:
    def __init__(self, rows):
        self.rows = rows

    def to_frame(self):
        frame = pd.DataFrame([asdict(row) for row in self.rows])
        frame.insert(2, "code", frame["leak"].map(CODES))
        return frame

    def __str__(self):
        names = [f"{row.leak} ({row.detail})" if row.detail else row.leak for row in self.rows]
        width = max(map(len, ["leak", *names])) + 1
        lines = [f"{'leak':<{width}}{'code':<6}{'clean':>7}{'leaky':>7}{'gap':>8}  {'95% interval':<17} result"]
        for row, name in zip(self.rows, names):
            if row.gap is None:
                numbers = f"{'-':>7}{'-':>7}{'-':>8}  {'-':<17}"
            else:
                interval = f"{row.low:+.2f} to {row.high:+.2f}"
                numbers = f"{row.clean:>7.2f}{row.leaky:>7.2f}{row.gap:>+8.2f}  {interval:<17}"
            result = f"{row.result}: {row.reason}" if row.reason else row.result
            lines.append(f"{name:<{width}}{CODES[row.leak]:<6}{numbers} {result}")
        return "\n".join([*lines, "", FOOTER])

    __repr__ = __str__
