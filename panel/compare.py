"""Check the aggregate result and the substitutions without reading patch content."""

import csv
import json
import math
import sys
from pathlib import Path


def verify(a, b, field):
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError(field)
        for k in a:
            verify(a[k], b[k], field + "." + k)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            raise ValueError(field)
        for i, item in enumerate(a):
            verify(item, b[i], f"{field}[{i}]")
    elif isinstance(a, float) and isinstance(b, (float, int)):
        if not math.isclose(a, b, abs_tol=1e-10, rel_tol=0):
            raise ValueError(field)
    elif a != b:
        raise ValueError(field)


def main():
    root = Path(sys.argv[1])
    expected = json.loads(Path(__file__).with_name("expected.json").read_text())
    results = json.loads((root / "findings.json").read_text())
    verify(expected, results, "result")
    with open(root / "panel.csv", newline="") as stream:
        data = list(csv.DictReader(stream))
    if len(data) != 16800:
        raise ValueError("Incomplete panel table")
    for i, arm in enumerate(["single_prompt", "split_prompt"]):
        for m, values in {
            "luna": [-1221, -1769],
            "mini": [-1140, -1973],
            "terra": [873, 2266],
            "gemini_3_7_flash": [3561, 3013],
        }.items():
            rows = [
                r
                for r in data
                if r["extra"] == m and r["arm"] == arm and r["style"] == "raw"
            ]
            if len(rows) != 700 or len({r["task"] for r in rows}) != 700:
                raise ValueError("Duplicate or missing tasks")
            delta = sum(int(r["six"]) - int(r["four"]) for r in rows)
            verify(values[i], delta, arm + "." + m)
            print(f"{arm:15} {m:17} {delta / 567:+.2f} pp")
    print("All aggregate checks matched.")


if __name__ == "__main__":
    main()
