"""Small controls with known correct outcomes."""

from matched import NAMES, folds, pick, score


def reject(text, results):
    try:
        score(text, results)
    except ValueError:
        return
    raise AssertionError("Invalid input passed")


def diff(s):
    return "diff --git a/a b/a\n@@ -0,0 +1 @@\n+" + s


x, y, z = list(map(diff, "xyz"))
empty = [""] * 15
assert all(not v for v in score(empty, [0] * 15).values())
reject(empty, [1] + [0] * 14)
reject(empty[:-1], [0] * 14)
reject([x] * 15, [0] * 14 + [2])
reject([x] * 15, [0] * 14)
assert set(score([x] * 15, [1] * 15).values()) == {750}
# Both external generators agree. Every within-model majority wins its own ballot.
texts = [x, x, x, y, z] + [y] * 10
out = pick(texts)
assert set(out["five_qwen"]) <= {0, 1, 2}
assert all(texts[i] == y for i in out["other_qwen"])
assert (out["one_qwen"] < 3).sum() == 450
assert score(texts, [1] * 3 + [0] * 12)["five_qwen"] == 750
assert score(texts, [0] * 3 + [1] * 12)["five_qwen"] == 0
assert (pick([x] + [""] * 14)["five_qwen"] == 0).all()
assert (pick([x] + [""] * 14)["five_deepswe"] == -1).all()
# Only opposite block and other repository may dictate the choice.
rows = [
    dict(
        task=k,
        repo=k,
        block=b,
        **{
            p + m: 750 * int(i == int(k == "b" and b == 1))
            for p in ("one_", "five_", "equal_", "other_")
            for i, m in enumerate(NAMES)
        },
    )
    for b in (0, 1)
    for k in ("a", "b")
]
for row in folds(rows):
    assert row["one_pick"] == (
        "deepswe" if row["task"] == "a" and row["block"] == 0 else "qwen"
    )
print("Controls passed for missing patches, majorities, labels and folds")
