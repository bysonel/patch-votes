"""Rebuild a fixed subsample by scalar set operations, then verify every reported total."""

import csv
import hashlib
import json
import sys
from itertools import combinations, product
from pathlib import Path

from outside import LABELS, NAMES, files, trial
from source import catalog


def parse(text):
    key = None
    active = False
    lines = set()
    for line in text.splitlines():
        if line.startswith("diff --git "):
            key = line
            active = False
        elif line.startswith("@@ "):
            active = True
        elif (
            key is not None
            and active
            and line.startswith(("+", "-"))
            and line[1:].strip()
        ):
            lines.add((key, line[:1], line[1:].strip()))
    return lines or ({text} if text.strip() else set())


def control(patches, labels, m):
    sets = [parse(t) for t in patches]
    order = [hashlib.sha256(t.encode()).hexdigest() for t in patches]
    similarity = [
        [len(a & b) / len(a | b) if a and b else 0 for b in sets] for a in sets
    ]

    def outcome(choices, voters, votes=None):
        if not choices:
            return 0

        def key(i):
            value = sum(similarity[i][j] / (votes[j] if votes else 1) for j in voters)
            return -round(value, 12), order[i], i

        return labels[min(choices, key=key)]

    total = [0] * 6
    for three in product(range(5), range(5, 10), range(10, 15)):
        for two in combinations(sorted(set(range(5 * m, 5 * m + 5)) - set(three)), 2):
            small = [i for i in three if sets[i]]
            large = small + [i for i in two if sets[i]]
            votes = {i: sum(i // 5 == j // 5 for j in large) for i in large}

            out = [
                outcome(small, small),
                outcome(large, large),
                outcome(large, small),
                outcome(large, large, votes),
                int(any(labels[i] for i in small)),
                int(any(labels[i] for i in large)),
            ]
            total = [a + b for a, b in zip(total, out, strict=True)]
    return total


def validation(root):
    with (root / "replication.csv").open() as f:
        data = list(csv.DictReader(f))
    idx = {(r["setting"], r["task"], r["extra"], int(r["block"])): r for r in data}
    assert len(idx) == len(data) == 6000
    observed = {}
    for setting in ("nano_zero", "r2e_default"):
        ids, raw = files(root, catalog(), setting)
        for case in ids[::100]:
            for b in (0, 1):
                batch = [raw[j * 10 + b * 5 + i] for j in range(3) for i in range(5)]
                texts = [v.get(case, "") for v, y in batch]
                labels = [int(case in y) for v, y in batch]
                for m, model in enumerate(NAMES):
                    row = idx[
                        setting, hashlib.sha256(case.encode()).hexdigest(), model, b
                    ]
                    assert control(texts, labels, m) == [
                        int(row[name])
                        for name in [
                            "base",
                            "raw",
                            "candidates",
                            "balanced",
                            "oracle3",
                            "oracle5",
                        ]
                    ]
        for extra in NAMES:
            subset = [
                r for r in data if r["setting"] == setting and r["extra"] == extra
            ]
            for r in subset:
                assert int(r["oracle5"]) >= int(r["oracle3"])
                assert int(r["gains"]) - int(r["losses"]) == int(r["raw"]) - int(
                    r["base"]
                )
                assert int(r["decision"]) == int(r[r["policy"]])
            rates = {
                name: sum(int(r[name]) for r in subset) / 7500
                for name in LABELS
                + ["oracle3", "oracle5", "decision", "single", "gains", "losses"]
            }
            observed[setting, extra] = rates
            if extra == "qwen":
                print(setting, {k: round(v, 3) for k, v in rates.items()})
                for repo in sorted({r["repo"] for r in subset}):
                    other = [r for r in subset if r["repo"] != repo]
                    assert sum(int(r["raw"]) - int(r["base"]) for r in other) < 0
    totals = json.loads(Path(__file__).with_name("totals.json").read_text())
    for (setting, m), values in observed.items():
        assert {k: round(v * 7500) for k, v in values.items()} == totals[
            setting + "_" + m
        ]
    for setting in ("nano_zero", "r2e_default"):
        values = [
            round((observed[setting, m]["raw"] - observed[setting, m]["base"]) * 7500)
            for m in NAMES
        ]
        print(setting, values)
    print("Scalar checks passed for 60 paired groups of 750 draws each.")


if __name__ == "__main__":
    if "--short" in sys.argv:
        try:
            trial(["x"] * 14, [0] * 14, 0)
        except ValueError as exc:
            print(exc)
            sys.exit(2)
        sys.exit(0)
    validation(Path(sys.argv[1]))
