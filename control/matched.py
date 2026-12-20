"""Compare five calls to one model with the same number spread across three."""

import csv
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external"))
from outside import NAMES, changed, draws, files, similarity
from source import catalog, screen

GROUPS = ("nano_zero", "r2e_default")


def pick(texts):
    if len(texts) != 15:
        raise ValueError("Expected five attempts from each of three models")
    sets = list(map(changed, texts))
    sim = np.array([[similarity(a, b) for b in sets] for a in sets])
    ok = np.array(list(map(bool, sets)))
    order = np.empty(15, dtype=int)
    order[sorted(range(15), key=lambda i: (sha256(texts[i].encode()).digest(), i))] = (
        np.arange(15)
    )

    def choose(idx, score):
        valid = ok[idx]
        score = np.where(valid, score.round(12), -1)
        best = valid & (score == score.max(axis=1, keepdims=True))
        winner = np.where(best, order[idx], 99).argmin(axis=1)
        return np.where(valid.any(axis=1), idx[np.arange(len(idx)), winner], -1)

    teams = np.arange(15).reshape(3, 5)
    single = choose(teams, sim[teams[:, :, None], teams[:, None, :]].sum(axis=2))
    out = {}
    for m, name in enumerate(NAMES):
        ids = draws(m)
        same = ids[:, :, None] // 5 == ids[:, None, :] // 5
        counts = (same & ok[ids][:, None, :]).sum(axis=2)
        weights = sim[ids[:, :, None], ids[:, None, :]] / np.maximum(
            1, counts[:, None, :]
        )
        out["equal_" + name] = choose(ids, weights.sum(axis=2))
        out["other_" + name] = choose(ids, np.where(same, 0, weights).sum(axis=2))
        out["five_" + name] = np.full(750, single[m])
        out["one_" + name] = np.where(ok[ids[:, m]], ids[:, m], -1)
    return out


def score(texts, labels):
    choices = pick(texts)
    if len(labels) != 15 or any(
        y not in (0, 1) or (y and not v.strip()) for v, y in zip(texts, labels)
    ):
        raise ValueError("Invalid result or pass without a patch")
    results = np.array([*labels, 0], dtype=int)
    return {key: int(results[chosen].sum()) for key, chosen in choices.items()}


def folds(rows):
    choices = ("one_", "five_", "equal_", "other_")
    for repo in sorted({r["repo"] for r in rows}):
        for block in (0, 1):
            train = [r for r in rows if r["block"] != block and r["repo"] != repo]
            test = [r for r in rows if r["block"] == block and r["repo"] == repo]
            assert (
                train
                and test
                and not {r["task"] for r in train} & {r["task"] for r in test}
            )
            chosen = {
                key: max(NAMES, key=lambda m: sum(r[key + m] for r in train))
                for key in choices
            }
            for r in test:
                yield {
                    **r,
                    **{key + "pick": m for key, m in chosen.items()},
                    **{key + "test": r[key + m] for key, m in chosen.items()},
                    "repeated": r["five_" + chosen["one_"]],
                }


def main(root, smoke):
    idx = catalog()
    if tuple(screen(root, idx)) != GROUPS:
        raise ValueError("Eligibility changed")
    output = []
    for group in GROUPS:
        keys, data = files(root, idx, group)
        rows = []
        for task in keys[::125] if smoke else keys:
            for b in (0, 1):
                texts, labels = zip(
                    *[
                        (s.get(task, ""), int(task in w))
                        for i, (s, w) in enumerate(data)
                        if (i % 10) // 5 == b
                    ]
                )
                rows.append(
                    dict(
                        setting=group,
                        task=sha256(task.encode()).hexdigest(),
                        repo=task.rsplit("-", 1)[0],
                        block=b,
                        **score(texts, labels),
                    )
                )
        tests = list(folds(rows))
        assert len(tests) == (8 if smoke else 1000)
        output.extend(tests)
        print(group, len(tests), "task blocks")
    if not smoke:
        with open(root / "matched.csv", "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)


if __name__ == "__main__":
    if "--short" in sys.argv:
        try:
            pick(["x"] * 14)
        except ValueError as exc:
            print(exc)
            sys.exit(2)
        sys.exit(0)
    main(Path(sys.argv[1]), "--smoke" in sys.argv)
