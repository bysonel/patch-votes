import sys
import unittest

from panel import aggregate, changed, similarity, slate


def patch(*symbols):
    return "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n" + "".join(
        "+" + s + "\n" for s in symbols
    )


class Controls(unittest.TestCase):
    def test_files(self):
        p = patch("  a")
        q = patch("a")
        self.assertEqual(similarity(changed(p), changed(q)), 1)
        self.assertEqual(
            similarity(changed(p), changed(q.replace("a/x b/x", "a/z b/z"))), 0
        )
        self.assertEqual(similarity(changed(q), changed(q.replace("+a", "-a"))), 0)
        self.assertEqual(len(changed("")), 0)

    def test_concentrated(self):
        texts = (
            [patch("a")] * 3
            + [patch("b", "c")] * 3
            + [patch("b", "d")] * 3
            + [patch("b", "d", "c")] * 3
        )
        r = list(aggregate(texts, [0] * 3 + [1] * 9))
        raw, unique, balanced = r[:3]
        self.assertEqual((raw["four"], raw["six"]), (81, 0))
        self.assertEqual((unique["four"], unique["six"]), (81, 81))
        self.assertEqual((balanced["four"], balanced["six"]), (81, 81))
        r = list(aggregate(texts, [1] * 3 + [0] * 9))
        self.assertEqual((r[0]["four"], r[0]["six"]), (0, 81))

    def test_empty(self):
        rows = list(aggregate([""] * 12, [1] * 12))
        self.assertTrue(all(x["available6"] == x["six"] == 0 for x in rows))

    def test_one(self):
        r = list(aggregate([patch("A")] + [""] * 11, [1] + [0] * 11))
        self.assertEqual(r[0]["four"], 27)
        self.assertEqual(r[0]["six"], 81)
        self.assertEqual(r[3]["six"], 27)


if __name__ == "__main__":
    if "--bad" in sys.argv:
        try:
            slate([patch("x")] * 11)
        except ValueError as err:
            print(err)
            sys.exit(2)
        sys.exit(1)
    unittest.main()
