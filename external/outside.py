"""Replication with a disjoint benchmark. Only the public patches and score files are read."""

import csv
import json
import sys
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np

from source import catalog, screen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "panel"))
from panel import changed, similarity

LABELS = ["base", "raw", "candidates", "balanced", "qwen", "deepswe", "devstral"]
NAMES = LABELS[-3:]


def files(root, idx, setting):
    rows = []
    all_ids = set()
    for m, r in product(range(3), range(10)):
        file = root / idx[setting, m, r, "pred"]["path"]
        obj = (
            [json.loads(x) for x in file.read_text().splitlines()]
            if file.suffix == ".jsonl"
            else json.loads(file.read_text())
        )
        submitted = {o["instance_id"]: (o["model_patch"] or "") for o in obj}
        result = json.loads((root / idx[setting, m, r, "score"]["path"]).read_text())
        if len(obj) != len(submitted) or set(result["submitted_ids"]) != set(submitted):
            raise ValueError((setting, m, r, "prediction IDs"))
        wins = set(result["resolved_ids"])
        if not wins <= {i for i, v in submitted.items() if v.strip()}:
            raise ValueError((setting, m, r, "pass without patch"))
        rows.append((submitted, wins))
        all_ids.update(submitted)
    assert len(all_ids) == 500
    return sorted(all_ids), rows


@lru_cache(None)
def draws(extra):
    draws = []
    for start in product(range(5), range(5, 10), range(10, 15)):
        for pair in combinations(
            [i for i in range(5 * extra, 5 * extra + 5) if i != start[extra]], 2
        ):
            draws.append((*start, *pair))
    assert len(draws) == 750
    return np.asarray(draws)


def select(texts, extra):
    sets = [changed(s) for s in texts]
    if len(sets) != 15:
        raise ValueError("Need three groups of five patches")
    sim = np.array([[similarity(a, b) for b in sets] for a in sets])
    order = np.empty(15, dtype=int)
    order[sorted(range(15), key=lambda i: (sha256(texts[i].encode()).digest(), i))] = (
        np.arange(15)
    )
    idx = draws(extra)
    valid = np.asarray([bool(x) for x in sets])[idx]
    block = sim[idx[:, :, None], idx[:, None, :]]

    def choose(score, eligible):
        scores = np.where(eligible, np.round(score, 12), -1)
        tied = (scores == scores.max(axis=1, keepdims=True)) & eligible
        arg = np.where(tied, order[idx], 99).argmin(axis=1)
        return np.where(eligible.any(axis=1), idx[np.arange(len(idx)), arg], -1)

    old = block[:, :, :3].sum(axis=2)
    new = block.sum(axis=2)
    earlier = valid.copy()
    earlier[:, 3:] = False
    multiplier = np.where(
        idx // 5 == extra,
        1 / np.maximum(1, valid[:, [extra, 3, 4]].sum(axis=1, keepdims=True)),
        1.0,
    )
    balanced = (block * multiplier[:, None, :]).sum(axis=2)
    return np.stack(
        [
            choose(old, earlier),
            choose(new, valid),
            choose(old, valid),
            choose(balanced, valid),
        ],
        axis=1,
    )


def trial(texts, labels, extra):
    decisions = select(texts, extra)
    y = np.asarray(list(labels) + [0], dtype=int)
    selected = y[decisions]
    a, b = selected[:, 0], selected[:, 1]
    coverage = y[draws(extra)]
    out = dict(zip(LABELS[:4], map(int, selected.sum(axis=0))))
    for j, name in enumerate(NAMES):
        out[name] = int(y[j * 5 : j * 5 + 5].sum()) * 150
    return {
        **out,
        "oracle3": int(coverage[:, :3].max(axis=1).sum()),
        "oracle5": int(coverage.max(axis=1).sum()),
        "losses": int(sum(a > b)),
        "gains": int(sum(b > a)),
    }


def transfer(rows):
    out = []
    for held in sorted({r["repo"] for r in rows}):
        for block in (0, 1):
            train = [r for r in rows if r["block"] != block and r["repo"] != held]
            test = [r for r in rows if r["block"] == block and r["repo"] == held]
            assert not {r["task"] for r in train} & {r["task"] for r in test}
            scores = {p: sum(r[p] for r in train) for p in LABELS}
            chosen = max(LABELS, key=scores.get)
            solo = max(NAMES, key=scores.get)
            for r in test:
                out.append(
                    dict(
                        **r, policy=chosen, one=solo, decision=r[chosen], single=r[solo]
                    )
                )
    return out


def main():
    root = Path(sys.argv[1])
    smoke = "--smoke" in sys.argv
    idx = catalog()
    allowed = screen(root, idx)
    if allowed != ["nano_zero", "r2e_default"]:
        raise ValueError(allowed)
    results = []
    counts = []
    for setting in allowed:
        keys, data = files(root, idx, setting)
        if smoke:
            keys = keys[::125]
        for task in keys:
            repo = task.rsplit("-", 1)[0]
            for b in (0, 1):
                runs = [
                    (sub.get(task, ""), int(task in wins))
                    for i, (sub, wins) in enumerate(data)
                    if (i % 10) // 5 == b
                ]
                values, labels = zip(*runs)
                for m in range(3):
                    counts.append(
                        dict(
                            task=sha256(task.encode()).hexdigest(),
                            setting=setting,
                            repo=repo,
                            block=b,
                            extra=NAMES[m],
                            empty=sum(not v.strip() for v in values),
                            **trial(values, labels, m),
                        )
                    )
        if smoke:
            continue
        for model in NAMES:
            subset = [
                r for r in counts if r["extra"] == model and r["setting"] == setting
            ]
            records = transfer(subset)
            assert len(records) == 1000
            results.extend(records)
            keys2 = ["oracle3", "oracle5", *LABELS, "decision", "single"]
            print(
                setting,
                model,
                len({r["repo"] for r in records}),
                [round(sum(r[col] for r in records) / 7500, 3) for col in keys2],
                flush=True,
            )
    if smoke:
        assert len(counts) == 48
        print("Eight tasks checked")
    else:
        with open(root / "replication.csv", "w", newline="") as fp:
            out = csv.DictWriter(fp, fieldnames=list(results[0]))
            out.writeheader()
            out.writerows(results)


if __name__ == "__main__":
    main()
