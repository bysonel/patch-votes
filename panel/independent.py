"""An independent, scalar implementation of the primary comparison."""

import csv
import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def atoms(raw):
    result = set()
    tokens = set()
    for part in re.split(r"(?m)^diff --git ", raw)[1:]:
        name = part.partition("\n")[0]
        for hunk in re.split(r"(?m)^@@ .*$", "\n" + part)[1:]:
            for entry in hunk.splitlines():
                if entry.startswith(("+", "-")) and entry[1:].strip():
                    result.add((name, entry[0] + entry[1:].strip()))
                    for word in re.findall(r"\w+|[^\w\s]", entry[1:]):
                        tokens.add((name, entry[0] + word))
    if not result and raw.strip():
        result.add(("misc", digest(raw)))
        tokens.update(result)
    return result, tokens


def evaluate(group, token=False, reverse=False):
    edits = [atoms(r[3] or "")[int(token)] for r in group]
    hashes = [digest(r[3] or "") for r in group]
    wins = [bool(x) and r[4] == 1 for r, x in zip(group, edits)] + [False]
    sim = [[len(x & y) / len(x | y) if x and y else 0 for y in edits] for x in edits]

    @lru_cache(None)
    def pick(ids):
        choices = [i for i in ids if edits[i]]
        if not choices:
            return (-1,) * 3
        choices.sort(key=lambda i: (hashes[i], i), reverse=reverse)
        unique = []
        for i in choices:
            if not any(edits[i] == edits[j] for j in unique):
                unique.append(i)
        rates = {i: sum(t // 3 == i // 3 for t in choices) for i in choices}

        def top(electors, w):
            return max(
                choices,
                key=lambda i: round(sum(sim[i][j] / w.get(j, 1) for j in electors), 12),
            )

        return top(choices, {}), top(unique, {}), top(choices, rates)

    rows = np.zeros((3, 6), dtype=int)
    extra_candidates_only = 0
    for ids in itertools.product(range(3), range(3, 6), range(6, 9), range(9, 12)):
        six = (0, 1, 2, *ids[1:])
        valid = [i for i in six if edits[i]]
        if valid and not (token or reverse):
            # Keep six candidates eligible, but only the original four cast ballots.
            winner = min(
                valid,
                key=lambda i: (-round(sum(sim[i][j] for j in ids), 12), hashes[i], i),
            )
            extra_candidates_only += int(wins[winner])
        for k, (a, b) in enumerate(zip(pick(ids), pick(six))):
            rows[k] += [
                wins[a],
                wins[b],
                any(wins[i] for i in ids),
                any(wins[i] for i in six),
                wins[a] and not wins[b],
                wins[b] and not wins[a],
            ]
    pick.cache_clear()
    return rows, extra_candidates_only


def evaluate_policy(rows):
    # Select by equal task weights in the OTHER repositories only.
    repos = sorted({r["repo"] for r in rows})
    y = np.asarray(
        [
            [int(r[col]) / 81 for col in ["four", "six", "unique6", "balanced6"]]
            + [int(r[m]) / 3 for m in ["luna", "terra", "mini", "gemini_3_7_flash"]]
            for r in rows
        ]
    )
    policy = np.zeros((len(rows), 3))
    choices = []
    for repo in repos:
        test = np.asarray([r["repo"] == repo for r in rows])
        train = y[~test].mean(axis=0)
        options = [
            int(np.argmax(train[:4])),
            4 + int(np.argmax(train[4:])),
            int(np.argmax(train)),
        ]
        choices.append([repo, *options])
        policy[test] = y[test][:, options]
    return {
        "panel": policy[:, 0].mean(),
        "one_model": policy[:, 1].mean(),
        "either": policy[:, 2].mean(),
        "choices": choices,
    }


def summary(rows, arm):
    out = {"arm": arm}
    for key in [
        "four",
        "six",
        "unique4",
        "unique6",
        "balanced6",
        "losses",
        "gains",
        "available4",
        "available6",
        "reverse4",
        "reverse6",
        "candidates_only",
        "token4",
        "token6",
        "gemini_3_7_flash",
    ]:
        out[key] = sum(int(r[key]) for r in rows) / (
            len(rows) * (3 if key == "gemini_3_7_flash" else 81)
        )
    for trial in ["all", "complete"]:
        subset = [
            r
            for r in rows
            if trial == "all" or (int(r["absent"]) == int(r["flagged"]) == 0)
        ]
        diffs = defaultdict(list)
        for r in subset:
            diffs[r["repo"]].append((int(r["six"]) - int(r["four"])) / 81)
        totals = np.array([[sum(v), len(v)] for v in diffs.values()])
        loo = totals.sum(axis=0) - totals
        rng = np.random.default_rng(20261220)
        boot = totals[rng.integers(len(totals), size=(20000, len(totals)))].sum(axis=1)
        out[trial] = {
            "tasks": len(subset),
            "negative": int((totals[:, 0] < 0).sum()),
            "delta": float(totals[:, 0].sum() / len(subset)),
            "minloo": float(min(loo[:, 0] / loo[:, 1])),
            "maxloo": float(max(loo[:, 0] / loo[:, 1])),
            "repo_bootstrap": np.quantile(
                boot[:, 0] / boot[:, 1], [0.025, 0.975]
            ).tolist(),
        }
    out["crossfit"] = evaluate_policy(rows)
    return out


def main():
    root = Path(sys.argv[1])
    with (root / "panel.csv").open() as f:
        panels = list(csv.DictReader(f))
    ref = {(r["arm"], r["task"], r["style"]): r for r in panels if r["extra"] == "luna"}
    assert len(ref) == 4200
    res = []
    allrows = []
    for arm in ["single_prompt", "split_prompt"]:
        records = duckdb.execute(
            """select instance_id,model,run,submission,reward from read_parquet(?)
          order by 1,case model when 'luna' then 0 when 'terra' then 1 when 'mini' then 2 else 3 end,run""",
            [str(root / f"data/{arm}/*.parquet")],
        ).fetchall()
        rows = []
        for name, stream in itertools.groupby(records, lambda x: x[0]):
            group = list(stream)
            assert len(group) == 12
            actual, candidates_only = evaluate(group)
            for i, method in enumerate(["raw", "unique", "balanced"]):
                r = ref[arm, digest(name), method]
                expected = [
                    int(r[k])
                    for k in [
                        "four",
                        "six",
                        "available4",
                        "available6",
                        "losses",
                        "gains",
                    ]
                ]
                assert actual[i].tolist() == expected, (
                    digest(name),
                    expected,
                    actual[i],
                )
            row = dict(ref[arm, digest(name), "raw"])
            row.update(
                candidates_only=candidates_only,
                unique4=int(actual[1, 0]),
                unique6=int(actual[1, 1]),
                balanced6=int(actual[2, 1]),
            )
            row["reverse4"], row["reverse6"] = map(
                int, evaluate(group, reverse=True)[0][0, :2]
            )
            row["token4"], row["token6"] = map(
                int, evaluate(group, token=True)[0][0, :2]
            )
            rows.append(row)
        assert len(rows) == 700
        report = summary(rows, arm)
        print(arm, "700 tasks checked", flush=True)
        res.append(report)
        allrows.extend(rows)
    with (root / "stress.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    (root / "findings.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
