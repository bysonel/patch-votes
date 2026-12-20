"""Match public SWE-bench Verified results against Table 1 before using patches."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PREFIX = "https://huggingface.co/datasets/ASSERT-KTH/agentic-evals-artifacts/resolve/5db0c4b69382d160a313d7ceaded915398c63e13/"
PAPER = {
    "nano_default": [(16.4, 15, 17.2), (31.4, 28.8, 32.4), (63.5, 61.8, 65)],
    "nano_zero": [(16.4, 14.4, 18), (20.4, 18.2, 21.4), (63.8, 60.6, 66.6)],
    "r2e_default": [(23.9, 21.4, 26.4), (34.4, 31.6, 37), (34.9, 32.2, 37)],
    "r2e_zero": [(22.3, 19.8, 25.2), (19.2, 17, 21.6), (35.4, 32, 37.8)],
}


def identify(name):
    folder, directory, filename = name.split("/")
    tool = "nano" if folder.startswith("nano-agent-") else "r2e"
    setting = tool + ("_zero" if folder.endswith("temp0") else "_default")
    model = 0 if "Qwen" in folder else 1 if "DeepSWE" in folder else 2
    run = int(directory.rsplit("_", 1)[1])
    kind = (
        "score"
        if filename.endswith(".json")
        and ("swebv_eval" in filename or filename.startswith("nano-agent-"))
        else "pred"
    )
    if ".." in name or not (0 <= run < 10):
        raise ValueError(name)
    return setting, model, run, kind


def download(root, item):
    path = root / item["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "--fail",
                "-sSL",
                "--retry",
                "4",
                "--retry-delay",
                "2",
                "--max-time",
                "60",
                "-o",
                str(tmp),
                PREFIX + item["path"],
            ],
            check=True,
        )
        tmp.replace(path)
    data = path.read_bytes()
    if item["sha256"]:
        ok = hashlib.sha256(data).hexdigest() == item["sha256"]
    else:
        ok = (
            hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            == item["oid"]
        )
    if not ok or len(data) != item["size"]:
        raise ValueError(item["path"])


def catalog():
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    idx = {identify(i["path"]): i for i in manifest}
    assert len(idx) == len(manifest) == 240
    return idx


def match(actual, expected):
    return all(abs(a - b) < 0.050001 for a, b in zip(actual, expected, strict=True))


def screen(root, idx):
    allowed = []
    for setting, targets in PAPER.items():
        clean = True
        for model, expected in enumerate(targets):
            runs = []
            mismatches = 0
            for run in range(10):
                filename = root / idx[setting, model, run, "score"]["path"]
                result = json.loads(filename.read_text())
                if not (
                    (
                        setting.startswith("nano")
                        == filename.name.startswith("nano-agent-")
                    )
                    and (f"run_{run}__" in filename.name)
                ):
                    mismatches += 1
                assert len(set(result["resolved_ids"])) == result["resolved_instances"]
                assert result["total_instances"] == 500
                runs.append(len(result["resolved_ids"]))
            actual = (sum(runs) / 50, min(runs) / 5, max(runs) / 5)
            print(
                setting,
                model,
                actual,
                "target",
                expected,
                "filename mismatches",
                mismatches,
                flush=True,
            )
            clean &= not mismatches and match(actual, expected)
        if clean:
            allowed.append(setting)
    return allowed


def main():
    root = Path(sys.argv[1])
    idx = catalog()
    allowed = []
    with ThreadPoolExecutor(4) as pool:
        for kind in ("score", "pred"):
            items = [
                item
                for (s, m, r, k), item in idx.items()
                if k == kind and (kind == "score" or s in allowed)
            ]
            if "--smoke" in sys.argv:
                items = [idx[s, 0, 0, kind] for s in ["nano_zero", "r2e_default"]]
            list(pool.map(lambda v: download(root, v), items))
            print(len(items), kind, "checked", flush=True)
            if kind == "score" and "--smoke" not in sys.argv:
                allowed = screen(root, idx)
                print("Eligible groups", allowed, flush=True)
                if "--only-results" in sys.argv:
                    return


if __name__ == "__main__":
    main()
