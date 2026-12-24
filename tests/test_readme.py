import re
from pathlib import Path


def test_first_example_runs_and_prints_the_documented_report(capsys):
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    exec(re.search(r"```python\n(.*?)```", text, re.S).group(1), {})
    printed = capsys.readouterr().out
    assert "INFLATED" in printed
    documented = re.search(r"```text\n(.*?)```", text, re.S).group(1)
    assert [line.split()[0] for line in documented.splitlines() if line] == [
        line.split()[0] for line in printed.splitlines() if line]
