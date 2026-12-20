"""Select a patch before revealing any verifier rewards. Never execute benchmark patches."""

import csv
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

MODELS = ("luna", "terra", "mini", "gemini_3_7_flash")
ARMS = ("single_prompt", "split_prompt")
STYLES = ("raw", "unique", "balanced")
DRAWS = tuple(product(*[range(i * 3, i * 3 + 3) for i in range(4)]))


def changed(diff):
    result = set()
    file = None
    hunk = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            file = line[11:]
            hunk = False
        elif file and line.startswith("@@ "):
            hunk = True
        elif hunk and line[:1] in {"-", "+"} and line[1:].strip():
            result.add((file, line[0], line[1:].strip()))
    if diff.strip() and not result:
        result.add(("", "binary-or-metadata", sha256(diff.encode()).hexdigest()))
    return frozenset(result)


def similarity(a, b):
    overlap = len(a.intersection(b))
    return overlap / (len(a) + len(b) - overlap) if overlap else 0.0


def slate(texts):
    if len(texts) != 12:
        raise ValueError("Expected three submissions per model")
    sets = [changed(t) for t in texts]
    order = sorted(range(12), key=lambda i: (sha256(texts[i].encode()).digest(), i))
    jaccard = np.array([[similarity(a, b) for b in sets] for a in sets])

    # Scores are functions of the text alone.
    def pick(options):
        valid = [i for i in order if i in options and sets[i]]
        if not valid:
            return [-1] * 3
        unique = list({sets[i]: i for i in reversed(valid)}.values())
        count = Counter(i // 3 for i in valid)
        sim = jaccard[np.ix_(valid, valid)]
        weights = np.array(
            [[1.0, float(i in unique), 1.0 / count[i // 3]] for i in valid]
        )
        best = np.round(sim @ weights, 12).argmax(axis=0)
        return [valid[i] for i in best]

    six = []
    for m in range(4):
        memo = {}
        answers = []
        for four in DRAWS:
            ids = tuple(sorted(set(four) | set(range(m * 3, m * 3 + 3))))
            if ids not in memo:
                memo[ids] = pick(ids)
            answers.append(memo[ids])
        six.append(answers)
    return (
        np.asarray([pick(x) for x in DRAWS]),
        np.asarray(six),
        np.asarray(list(map(bool, sets))),
    )


def aggregate(texts, rewards):
    start, end, ok = slate(texts)
    y = np.array(
        [int(s == 1 and keep) for s, keep in zip(rewards, ok, strict=True)] + [0]
    )
    initial = y[start]
    possible = y[np.asarray(DRAWS)].max(axis=1)
    for j, extra in enumerate(MODELS):
        upper = np.maximum(possible, y[j * 3 : j * 3 + 3].max())
        for z, style in enumerate(STYLES):
            a = initial[:, z]
            b = y[end[j, :, z]]
            yield {
                "extra": extra,
                "style": style,
                "trials": len(a),
                "four": int(a.sum()),
                "six": int(b.sum()),
                "available4": int(possible.sum()),
                "available6": int(upper.sum()),
                "losses": int((a > b).sum()),
                "gains": int((b > a).sum()),
                "switches": int((start[:, z] != end[j, :, z]).sum()),
            }


def load(root, arm):
    rows = defaultdict(dict)
    for model in MODELS:
        for run in (1, 2, 3):
            file = root / "data" / arm / f"{model}-run{run}.parquet"
            parts = pq.read_table(
                file,
                columns=[
                    "instance_id",
                    "submission",
                    "reward",
                    "cost_usd",
                    "status",
                    "model",
                    "run",
                    "condition",
                ],
            )
            for item in parts.to_pylist():
                key = MODELS.index(model) * 3 + run - 1
                assert (item["model"], item["run"], item["condition"]) == (
                    model,
                    run,
                    arm,
                )
                slot = rows[item["instance_id"]]
                assert key not in slot
                slot[key] = item
    assert len(rows) == 700 and all(len(x) == 12 for x in rows.values())
    return rows


def main():
    root = Path(sys.argv[1])
    smoke = "--smoke" in sys.argv
    out = []
    for arm in ARMS:
        batch = load(root, arm)
        for idx, (key, items) in enumerate(sorted(batch.items())):
            if smoke and idx not in (0, 100, 300, 600):
                continue
            texts = [items[i]["submission"] or "" for i in range(12)]
            scores = [items[i]["reward"] for i in range(12)]
            repo = re.match(r"instance_(.+?)-[a-f0-9]{40}(?:-|$)", key)[1]
            common = {
                "arm": arm,
                "repo": repo,
                "task": sha256(key.encode()).hexdigest(),
                "absent": sum(not t.strip() for t in texts),
                "flagged": sum(t["status"] == "failed" for t in items.values()),
            }
            for j, m in enumerate(MODELS):
                common[m] = sum(
                    bool(texts[i].strip()) and scores[i] == 1
                    for i in range(j * 3, j * 3 + 3)
                )
                common[m + "_usd"] = sum(
                    items[i]["cost_usd"] or 0 for i in range(j * 3, j * 3 + 3)
                )
            for trial in aggregate(texts, scores):
                out.append({**common, **trial})
        print(arm, len(batch), "loaded", flush=True)
    if smoke:
        assert len(out) == 96
        print("eight tasks checked")
        return
    with open(root / "panel.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for arm, m, style in product(ARMS, MODELS, STYLES):
        items = [
            r for r in out if (r["arm"], r["extra"], r["style"]) == (arm, m, style)
        ]
        assert len(items) == 700
        print(
            arm,
            m,
            style,
            *[
                round(sum(r[t] for r in items) / 567, 3)
                for t in ("available4", "available6", "four", "six", "losses", "gains")
            ],
        )


if __name__ == "__main__":
    main()
