"""Verify external score archives and replay center and shuffle controls for all eight models."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from data import visuals
from gallery_causal_audit import CLASSICAL, REQUESTED_PANEL, SHUFFLES, full_target_match, shuffled_scores
from gallery_external_baselines import METHODS, archive, summarize_ranks
from gallery_protocols import SEED, build_design, evaluate_packet, ranked_metrics, score_protocol
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import SEEDS, archive_scores, fixed_interval, summarize


RECENT = ("alignvis_v1", "ubp_v1", "avde_v4", "neurobridge_v2")
CORE = ("Target-Hard", "Balanced-Hard")


def things_packets(root):
    truth = np.tile(np.arange(200), 24)
    folders = {m: (root/"gallery_classical_eeg_v1", name) for m, name in CLASSICAL.items()}
    folders["ViEEG + RN50"] = (root/"neurodisc_benchmark_vieeg_v1", "vieeg_rn50")
    for person in range(1, 11):
        for seed in SEEDS:
            packet = {"candidate_ids": np.arange(200), "k1_truth": truth}
            for model, (folder, stem) in folders.items():
                packet["k1_"+model] = archive_scores(folder/f"within_{person}", f"{stem}_{seed}_sub{person:02}", "official_k1", truth)
            for version in RECENT:
                scores = archive(root/f"gallery_recent_{version}"/f"sub-{person:02}_{seed}.npz")
                np.testing.assert_array_equal(scores.pop("truth"), truth)
                packet.update({"k1_"+model: x for model, x in scores.items()})
            yield person, "official", seed, packet


def study_design(root, study, orha_views):
    if study == "orha":
        replay = root/"orha_photo_gallery_replay_v1"
        design = json.loads((replay/"design.json").read_text(encoding="utf-8"))
        photos = {f"fold-{i}": np.asarray(split["fine"]) for i, split in enumerate(design["splits"], 1)}
        np.testing.assert_array_equal(np.sort(np.concatenate(list(photos.values()))), np.arange(64))
        geometry = {"DreamSim": np.load(replay/"dreamsim.npy", allow_pickle=False),
                    "DINO-base": np.load(root/"orha_dino_base_features_v1/dino_base.npy", allow_pickle=False),
                    "CLIP": archive(orha_views or root/"gallery_external_views_orha_v2/views.npz")["clip"]}
        return design["subjects"], photos, geometry
    if study == "alljoined":
        for person in range(1, 11):
            with np.load(root/"alljoined_photo_data_v2"/f"sub-{person:02}_epochs.npz", allow_pickle=False) as epochs:
                assert not np.intersect1d(epochs["fit_ids"]//10, epochs["val_ids"]//10).size
    base = root/"neurodisc_dreamsim_features_v1"
    geometry = {"DreamSim": archive(base/"dreamsim/gallery.npz")["test"],
                "DINO-base": archive(base/"dreamsim_base/gallery.npz")["test"],
                "CLIP": visuals()["test"]}
    return list(range(1, 11)), {"official": np.arange(200)}, geometry


def known_gallery_prior_top1(design):
    """Best image-only score when the audited gallery-generation distribution is known."""
    distinct, inverse = np.unique(design.groups, axis=0, return_inverse=True)
    mass = np.zeros(distinct.shape)
    np.add.at(mass, inverse, design.probabilities[:, None] * design.target_weights)
    return float(mass.max(axis=1).sum())


def setup_designs(out, photos, features):
    designs, receipts = {}, {}
    for task, ids in photos.items():
        for space, visual in features.items():
            for width in (4, 8):
                sim, policies = build_design(visual[ids], width)
                if space == "DreamSim":
                    policies["matched Target-Hard"], policies["matched Balanced-Hard"] = full_target_match(
                        sim, policies["Symmetric-Hard"], width
                    )
                for left, right in (CORE, ("matched Target-Hard", "matched Balanced-Hard")):
                    if left in policies:
                        np.testing.assert_array_equal(policies[left].groups, policies[right].groups)
                        np.testing.assert_array_equal(policies[left].probabilities, policies[right].probabilities)
                assert policies["Symmetric-Hard"].groups.shape[1] == width
                file = out/f"{task}_{space}_{width}_galleries.npz"
                fields = {name+"_"+key: getattr(gallery, key) for name, gallery in policies.items()
                          for key in ("groups", "probabilities", "target_weights")}
                np.savez_compressed(file, candidate_ids=ids, **fields)
                priors = {name: known_gallery_prior_top1(design) for name, design in policies.items()}
                for policy in ("Balanced-Hard", "Symmetric-Hard"):
                    np.testing.assert_allclose(priors[policy], 1 / width, rtol=0, atol=1e-10)
                receipts[f"{task}/{space}/{width}"] = {"file": file.name, "sha256": sha256(file),
                                                       "known_gallery_prior_top1": priors}
                designs[task, space, width] = sim, policies
    return designs, receipts


def check_fits(folder, trials, epochs):
    records = [json.loads(row) for row in (folder/"fits.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = Counter((person, task, seed, method) for person, task, seed in trials for method in METHODS)
    actual = Counter(tuple(r[k] for k in ("subject", "task", "seed", "method")) for r in records)
    assert expected == actual
    assert all(1 <= r["best_epoch"] <= epochs and 0 < r["validation_mrr"] <= 1 and r["seconds"] > 0 for r in records)
    return {"fits": len(records), "seconds_by_model": {name: sum(r["seconds"] for r in records if r["method"] == method)
                                                       for method, name in METHODS.items()}}


def compare_values(observed, expected):
    assert observed.keys() == expected.keys()
    for k in observed:
        assert observed[k].keys() == expected[k].keys()
        for metric, value in observed[k].items():
            np.testing.assert_allclose(value, expected[k][metric], rtol=0, atol=1e-12)


def summarize_controls(rows):
    values = defaultdict(lambda: defaultdict(list))
    for person, seed, task, width, scheme, name, condition, value in rows:
        values[width, scheme, name, condition][person].append(value)
    out = {}
    for (width, scheme, name, condition), people in values.items():
        point = [np.mean(observations) for observations in people.values()]
        out.setdefault(str(width), {}).setdefault(scheme, {}).setdefault(name, {})[condition] = fixed_interval(point)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--study", choices=("things", "alljoined", "orha"), required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--orha-views", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root, study = args.results, args.study
    things = study == "things"
    folder = args.run or root / ("gallery_causal_things_v2" if things else f"gallery_external_{study}_v1")
    out = args.out or folder/"panel_verification"
    out.mkdir(exist_ok=False)
    people, photos, geometry = study_design(root, study, args.orha_views)
    trials = [(person, task, seed) for person in people for task in photos for seed in SEEDS]
    expected_files = {f"{person}_{task}_{seed}_scores.npz" for person, task, seed in trials}
    trained = json.loads((folder/"results.json").read_text(encoding="utf-8"))
    expected_metrics = defaultdict(dict)
    if things:
        # THINGS retained its four original recent-model checkpoints and all stored single-trial predictions.
        for person, seed, task, space, width, name, scheme, value in json.loads((folder/"rows.json").read_text(encoding="utf-8")):
            if name in REQUESTED_PANEL and scheme in CORE and space == "DreamSim":
                expected_metrics[person, task, seed, "k1", space, width, scheme][name] = dict(top1=value)
        packets = things_packets(root)
        fit_receipt = {}
    else:
        assert expected_files == {path.name for path in folder.glob("*_scores.npz")}
        for space, rows in json.loads((folder/"rows.json").read_text(encoding="utf-8")).items():
            for person, seed, task, shot, width, scheme, name, values in rows:
                expected_metrics[person, task, seed, shot, space, width, scheme][name] = values
        packets = ((p, t, s, archive(folder/f"{p}_{t}_{s}_scores.npz")) for p, t, s in trials)
        fit_receipt = check_fits(folder, trials, trained["epochs"])
    designs, receipts = setup_designs(out, photos, geometry)
    rows = []
    things_metrics = defaultdict(list)
    verified = 0
    for person, task, seed, packet in packets:
        ids = photos[task]
        np.testing.assert_array_equal(packet["candidate_ids"], ids)
        for shot in ("k1",) if things else ("k1", "k4"):
            truth = packet[shot+"_truth"]
            repeats = 24 if things else (4 if shot == "k1" else 1)
            np.testing.assert_array_equal(np.bincount(truth), np.repeat(repeats, len(ids)))
            saved = {name.removeprefix(shot+"_"): score for name, score in packet.items()
                     if name.startswith(shot+"_") and name != shot+"_truth"}
            assert set(saved) == set(REQUESTED_PANEL)
            for (fold, space, width), (sim, policies) in designs.items():
                if fold != task:
                    continue
                replay = evaluate_packet(saved, truth, sim, policies)
                for scheme in policies:
                    actual = {name: v[scheme] for name, v in replay.items()}
                    if things:
                        things_metrics[space].extend(
                            (person, seed, task, shot, width, scheme, name, v) for name, v in actual.items()
                        )
                    key = person, task, seed, shot, space, width, scheme
                    if not things or key in expected_metrics:
                        prior = expected_metrics.pop(key)
                        compare_values({name: {metric: v[metric] for metric in prior[name]} for name, v in actual.items()}, prior)
                        verified += len(actual)
                if shot != "k1" or space != "DreamSim":
                    continue
                by_photo = np.stack([np.flatnonzero(truth == photo) for photo in range(len(ids))])
                rng = np.random.default_rng(SEED + width)
                shuffles = np.stack([rng.permutation(len(ids)) for _ in range(SHUFFLES)])
                for scheme in CORE:
                    design = policies[scheme]
                    for name, score in saved.items():
                        measures = score_protocol(score, by_photo, sim, design, diagnostics=True)
                        top1 = measures["EEG"]["top1"]
                        centered = measures["NEAR+Center"]["top1"]
                        prefix = person, seed, task, width, scheme, name
                        rows.extend((*prefix, k, v) for k, v in (
                            ("EEG", top1), ("EEG + Center", centered), ("Center gain", centered-top1),
                            ("Image-only", measures["Image-only"]["top1"]),
                        ))
                        if seed == SEEDS[0]:
                            values = shuffled_scores(score, by_photo, sim, design, shuffles).mean(axis=0)
                            rows.extend((*prefix, k, float(v)) for k, v in zip(("Shuffled EEG", "Shuffled EEG + Center"), values))
            if not things:
                full = {}
                for name, score in saved.items():
                    top, mrr = ranked_metrics(score, score[np.arange(len(truth)), truth, None])
                    full[name] = dict(top1=top.mean(), mrr=mrr.mean())
                compare_values(full, expected_metrics.pop((person, task, seed, shot, "DreamSim", len(ids), "Full")))
                verified += len(full)
    assert not expected_metrics
    if things:
        write_json(out/"things_all_feature_spaces.json", {
            "metrics": {space: summarize(data) for space, data in things_metrics.items()},
            "rankings": {space: summarize_ranks(data) for space, data in things_metrics.items()},
        })
    write_json(out/"results.json", dict(study=study, participants=len(people), folds=len(photos), score_packets=len(trials),
                                       metrics_replayed=verified, shuffles=SHUFFLES, galleries=receipts,
                                       models=list(REQUESTED_PANEL), controls=summarize_controls(rows), **fit_receipt))
    write_json(out/"rows.json", rows)
    print(f"Verified {study}: {len(trials)} score packets and {verified} metric cells", flush=True)


if __name__ == "__main__":
    main()
