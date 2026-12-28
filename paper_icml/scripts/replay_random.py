"""Replay the missing THINGS-EEG2 single-trial Random cells."""
from pathlib import Path
import json
import sys

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
BENCH = PAPER.parent / "research" / "rsvp_benchmark"
sys.path.insert(0, str(BENCH))

from gallery_protocols import GalleryDesign, score_protocol
from verify_gallery_panel import things_packets


def archived_designs(width):
    path = BENCH / "results" / "four_gallery_protocols_things_v1" / f"official_k{width}_galleries.npz"
    with np.load(path, allow_pickle=False) as source:
        schemes = source["protocol_names"].tolist()
        designs = {}
        for name in ("Random", "Target-Hard"):
            index = schemes.index(name)
            designs[name] = GalleryDesign(*(source[f"{index}_{field}"] for field in
                                            ("groups", "probabilities", "target_weights")))
    random = designs["Random"]
    targets = random.groups[np.arange(len(random.groups)), random.target_weights.argmax(1)]
    np.testing.assert_array_equal(np.bincount(targets), np.full(200, 16))
    return designs


def main():
    results = BENCH / "results"
    keys = {}
    for person, seed, task, space, width, model, policy, top1 in json.loads(
        (results / "gallery_causal_things_v2" / "rows.json").read_text(encoding="utf-8")
    ):
        if (task, space, policy) == ("official", "DreamSim", "Target-Hard"):
            keys[person, seed, width, model] = top1
    by_width = {width: archived_designs(width) for width in (4, 8)}
    rows = []
    for person, _, seed, packet in things_packets(results):
        truth = packet.pop("k1_truth")
        ids = packet.pop("candidate_ids")
        photo_rows = np.stack([np.flatnonzero(truth == i) for i in ids])
        for model, score in packet.items():
            model = model.removeprefix("k1_")
            for width, designs in by_width.items():
                control = score_protocol(score, photo_rows, None, designs["Target-Hard"],
                                         diagnostics=False)["EEG"]["top1"]
                np.testing.assert_allclose(control, keys[person, seed, width, model], atol=1e-12, rtol=0)
                random = score_protocol(score, photo_rows, None, designs["Random"],
                                        diagnostics=False)["EEG"]
                rows.append(dict(participant=person, seed=seed, width=width, model=model, **random))
    assert len(rows) == 10 * 2 * 8 * 2
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / "things_random_replay.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified Target-Hard and replayed {len(rows)} paired Random scores.")


if __name__ == "__main__":
    main()
