"""Compare all folds with the earlier replay and reconstruct a fixed subset directly."""

import csv
import json
import sys
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external"))
from validate import parse

from matched import GROUPS, NAMES, catalog, files


def direct(texts, passes):
    changes = list(map(parse, texts))
    keys = [sha256(t.encode()).hexdigest() for t in texts]
    sims = [
        [len(a & b) / len(a | b) if a and b else 0 for b in changes] for a in changes
    ]

    def best(ids, cross=False):
        ids = [i for i in ids if changes[i]]
        sizes = Counter(i // 5 for i in ids)

        def rank(i):
            value = sum(
                sims[i][j] / sizes[j // 5] for j in ids if not cross or j // 5 != i // 5
            )
            return (-round(value, 12), keys[i], i)

        return passes[min(ids, key=rank)] if ids else 0

    runs = [range(a, a + 5) for a in (0, 5, 10)]
    for i, name in enumerate(NAMES):
        yield "one_" + name, 150 * sum(passes[t] for t in runs[i])
        yield "five_" + name, 750 * best(runs[i])
        sets = [list(combinations(r, 3 if m == i else 1)) for m, r in enumerate(runs)]
        for key, cross in (("equal_", False), ("other_", True)):
            yield (
                key + name,
                3 * sum(best(a + b + c, cross) for a, b, c in product(*sets)),
            )


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def verify(root):
    previous = read(root / "replication.csv")
    lookup = {(r["task"], r["block"], r["setting"], r["extra"]): r for r in previous}
    assert len(lookup) == len(previous) == 6000
    current = read(root / "matched.csv")
    table = {(r["task"], r["block"], r["setting"]): r for r in current}
    assert len(table) == len(current) == 2000
    for idx, r in table.items():
        for m in NAMES:
            ref = lookup[(*idx, m)]
            assert ref["balanced"] == r["equal_" + m] and ref["single"] == r["one_test"]
            assert ref["one"] == r["one_pick"] and ref["repo"] == r["repo"]
            assert ref[m] == r["one_" + m] and int(r["five_" + m]) in {0, 750}
    totals = {}
    for group in GROUPS:
        keys, data = files(root, catalog(), group)
        for task in keys[::37]:
            for b in (0, 1):
                samples = [data[i * 10 + b * 5 + j] for i in range(3) for j in range(5)]
                row = table[sha256(task.encode()).hexdigest(), str(b), group]
                for k, value in direct(
                    [s.get(task, "") for s, w in samples],
                    [int(task in w) for s, w in samples],
                ):
                    assert value == int(row[k]), (k, value, row[k])
        test = [r for r in current if r["setting"] == group]
        repos = {r["repo"] for r in test}
        assert len(test) == 1000 and len(repos) == 12
        for b, repo in product(("0", "1"), repos):
            held = [r for r in test if r["repo"] == repo and r["block"] == b]
            for key in ("one_", "five_", "other_", "equal_"):

                def total(m, key=key, test=test, b=b, repo=repo):
                    return sum(int(r[key + m]) for r in test if r["block"] != b) - sum(
                        int(r[key + m])
                        for r in test
                        if r["block"] != b and r["repo"] == repo
                    )

                best = max(NAMES, key=total)
                assert held and all(
                    r[key + "pick"] == best and r[key + "test"] == r[key + best]
                    for r in held
                )
            assert all(r["repeated"] == r["five_" + r["one_pick"]] for r in held)
        names = ["one_test", "repeated", "five_test", "equal_test", "other_test"] + [
            p + m for p in ("equal_", "other_", "five_") for m in NAMES
        ]
        sums = {k: sum(int(r[k]) for r in test) for k in names}
        totals[group] = sums
        print(group, {k: round(v / 7500, 3) for k, v in sums.items()})
        for key in ("repeated", "five_test"):

            def delta(r, key=key):
                return int(r["equal_qwen"]) - int(r[key])

            deleted = [
                sum(delta(r) for r in test if r["repo"] != repo)
                / sum(7.5 for r in test if r["repo"] != repo)
                for repo in repos
            ]
            print(
                key,
                "range in percentage points after dropping each repository",
                round(min(deleted), 3),
                round(max(deleted), 3),
            )
    assert totals == json.loads(Path(__file__).with_name("expected.json").read_text())
    print("Verified 2,000 rows, including 56 by separate enumeration")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
