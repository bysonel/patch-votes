import argparse
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

DATASET = "JetBrains-Research/SWE-TaskFlow-SWE-Bench-Pro-Trajectories"
REV = "a5ec6ad8428715a689ee62cf7cef82334773c958"
KEYS = [
    "condition",
    "model",
    "run",
    "instance_id",
    "task_record_sha256",
    "status",
    "reward",
    "resolved",
]
MODELS = ["luna", "terra", "mini", "gemini_3_7_flash"]
CONDITIONS = ["single_prompt", "split_prompt"]


def download(root, item):
    name = item["path"]
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/{name}"
        tmp = path.with_suffix(".tmp")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "420", "-o", str(tmp), url],
            check=True,
        )
        if tmp.stat().st_size != item["size"]:
            raise ValueError(name)
        tmp.replace(path)
    h = sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != item["lfs"]["oid"]:
        raise ValueError("checksum mismatch: " + name)
    rows = pq.read_table(path, columns=KEYS).to_pylist()
    assert len(rows) == len({r["instance_id"] for r in rows}) == 700
    for row in rows:
        cond, mod, run = (row[k] for k in ("condition", "model", "run"))
        assert name == f"data/{cond}/{mod}-run{run}.parquet"
        assert row["resolved"] == (row["reward"] == 1)
        row["repo"] = re.match(
            r"instance_(.+?)-[a-f0-9]{40}(?:-|$)", row["instance_id"]
        )[1]
    print(
        name,
        len(rows),
        len({r["repo"] for r in rows}),
        dict(Counter(r["status"] for r in rows)),
        flush=True,
    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    opt = parser.parse_args()
    paths = {
        f"data/{c}/{m}-run{i}.parquet"
        for c in CONDITIONS
        for m in MODELS
        for i in range(1, 4)
    }
    items = json.loads(Path(__file__).with_name("manifest.json").read_text())
    assert len(items) == 24 and {t["path"] for t in items} == paths
    if opt.smoke:
        items = [
            i
            for i in items
            if i["path"]
            in (
                "data/single_prompt/luna-run1.parquet",
                "data/split_prompt/terra-run1.parquet",
            )
        ]
    with ThreadPoolExecutor(3) as pool:
        rows = [
            r
            for part in pool.map(lambda item: download(opt.root, item), items)
            for r in part
        ]
    assert len({r["repo"] for r in rows}) == 11
    assert len({r["instance_id"] for r in rows}) == 700
    if not opt.smoke:
        assert (
            len(
                {
                    (r["condition"], r["instance_id"], r["task_record_sha256"])
                    for r in rows
                }
            )
            == 1400
        )
    print(len(rows), "checked")


if __name__ == "__main__":
    main()
