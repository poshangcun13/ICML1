"""Merge disjoint worker shards and recompute the full participant inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from heldout_gallery_comparison import load, summarize_trials, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records, rows, archive, seconds = [], [], {}, []
    for folder in args.inputs:
        geometry = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
        scores = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        assert geometry["study"] == scores["study"] == "alljoined"
        trial = load(folder / "trials.npz")
        assert not (trial.keys() & archive.keys())
        records.extend(geometry["records"])
        rows.extend(scores["rows"])
        seconds.append(scores["seconds"])
        archive.update(trial)
    assert sorted(r["case"] for r in records) == [f"sub-{i:02}" for i in range(1, 11)]
    grouped = defaultdict(list)
    for key in sorted(archive, key=lambda k: int(k.split("_")[0])):
        person, width, protocol = key.split("_", 2)
        grouped[int(width), protocol].append(archive[key])
    assert all(len(values) == 10 for values in grouped.values())
    args.out.mkdir(parents=True, exist_ok=False)
    for folder in args.inputs:
        for source in folder.glob("sub-*.npz"):
            copyfile(source, args.out / source.name)
    np.savez_compressed(args.out / "trials.npz", **archive)
    write_json(args.out / "geometry.json", {**geometry, "records": records})
    write_json(args.out / "results.json", {**scores, "rows": rows, "aggregation": summarize_trials(grouped),
                                           "shard_seconds": seconds, "seconds": max(seconds)})


if __name__ == "__main__":
    main()
