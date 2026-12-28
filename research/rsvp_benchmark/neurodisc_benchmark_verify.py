"""Independently verify prediction artifacts and aggregate the NeuroDisc benchmark."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from neurodisc_benchmark import ANCHORS, sha256


def audit_design(path, previous):
    with np.load(path, allow_pickle=False) as data, np.load(previous, allow_pickle=False) as old:
        concepts = {part: set(data[part]//10) for part in ("fit", "val", "fine")}
        assert sum(map(len, concepts.values())) == len(set.union(*concepts.values()))
        assert not (concepts["val"] | concepts["fine"]) & set(np.r_[old["fine"], old["val"]]//10)
        for part in concepts:
            groups = data[part].reshape(-1, 4)
            assert np.all(groups//10 == groups[:, :1]//10)
            assert len(np.unique(groups)) == groups.size
        assert np.array_equal(np.sort(data["official"]), np.arange(200))
        assert np.all(np.diff(np.sort(data["draws"], axis=2), axis=2) > 0)
        return {k: len(v) for k, v in concepts.items()}


def audit_eeg(directory):
    provenance = json.loads((directory/"prepared.json").read_text(encoding="utf-8"))
    assert provenance["design_sha256"] == sha256(directory/"design.npz")
    for subject in provenance["config"]["subjects"]:
        partitions = []
        with np.load(directory/f"sub-{subject:02}.npz", allow_pickle=False) as eeg:
            for split in ("fit", "val", "fine", "official1"):
                trials = eeg[split].reshape(-1, 17, 100)
                fingerprints = {hashlib.sha256(memoryview(trial)).digest() for trial in trials}
                assert split == "official1" or len(fingerprints) == len(trials)
                assert all(not fingerprints & earlier for earlier in partitions)
                partitions.append(fingerprints)
    return dict(subjects=len(provenance["config"]["subjects"]), exact_duplicate_epochs_across_splits=0)


def independent_ranks(scores, labels):
    order = np.argsort(-scores, axis=1, kind="stable")
    return (order == labels[:, None]).argmax(axis=1)+1, order[:, 0]


def verify_group(data, score_data, rows):
    outcomes = {}
    for row in rows:
        task, shot = row["task"], row["shots"]
        ledger = f"{'fine' if task in ('fine', 'mixed') else task}_{shot}"
        labels = data[ledger+"_truth"]
        ranks, top = data[ledger+"_rank"], data[ledger+"_top"]
        if score_data is not None:
            scores = score_data[ledger]
            if task == "fine":
                restricted = np.take_along_axis(scores, (labels//4)[:, None]*4+np.arange(4), axis=1)
                np.testing.assert_array_equal(independent_ranks(restricted, labels%4)[0], data[ledger+"_fine"])
            else:
                expected, expected_top = independent_ranks(scores, labels)
                np.testing.assert_array_equal(expected, ranks)
                np.testing.assert_array_equal(expected_top, top)
        if task == "fine":
            ranks = data[ledger+"_fine"]
        assert len(labels) == len(ranks) == row["n"]
        np.testing.assert_allclose(row["top1"], np.mean(ranks == 1))
        np.testing.assert_allclose(row["mrr"], np.mean(1/ranks))
        if task != "fine":
            np.testing.assert_allclose(row["top5"], np.mean(ranks <= 5))
        if task == "mixed":
            np.testing.assert_allclose(row["wrong_photo"], np.mean((top != labels) & (top//4 == labels//4)))
            np.testing.assert_allclose(row["wrong_concept"], np.mean(top//4 != labels//4))
            assert np.isclose(row["top1"] + row["wrong_photo"] + row["wrong_concept"], 1.)
        stride = 4 if task in ("fine", "mixed") else 1
        ids = labels//stride
        outcomes[task, shot] = np.bincount(ids, weights=(ranks == 1)) / np.bincount(ids)
    return outcomes


def cluster_intervals(arrays, rng, draws):
    if not arrays:
        return {}
    p, g = next(iter(arrays.values())).shape
    subject = rng.multinomial(p, np.full(p, 1/p), size=draws).astype(np.float32)/p
    image = rng.multinomial(g, np.full(g, 1/g), size=draws).astype(np.float32)/g
    result = {}
    for key, x in arrays.items():
        bootstrap = ((subject @ x.astype(np.float32))*image).sum(1)
        result[key] = dict(top1=float(x.mean()), ci95=np.quantile(bootstrap, [.025, .975]).tolist())
    return result


def aggregate(runs):
    avg = defaultdict(list)
    for result in runs:
        avg[result["arm"], result["task"], result["shots"], result["method"], result["subject"]].append(result)
    reduced = defaultdict(list)
    for (arm, task, shots, method, subject), rows in avg.items():
        keys = ("top1", "top5", "mrr", "wrong_photo", "wrong_concept", "fit_seconds", "score_seconds")
        reduced[arm, task, shots, method].append(dict(subject=subject, **{
            k: float(np.mean([x[k] for x in rows])) for k in keys if k in rows[0]}))
    return {"/".join(key): dict(subjects=len(rows), **{k: float(np.mean([x[k] for x in rows]))
            for k in rows[0] if k != "subject"}) for key, rows in reduced.items()}


def audit_runs(directories):
    complete = []
    subjects = defaultdict(lambda: defaultdict(list))
    for run in directories:
        metadata = json.loads((run/"run.json").read_text(encoding="utf-8"))
        rows = json.loads((run/"summary.json").read_text(encoding="utf-8"))
        complete.extend(rows)
        groups = defaultdict(list)
        for row in rows:
            source = row["sources"]
            if row["arm"] == "transfer":
                assert row["subject"] not in source
                assert source in metadata["config"]["source_folds"]
            else:
                assert [row["subject"]] == source
            groups[(row["arm"], tuple(source), row["method"], row["seed"], row["subject"])].append(row)
        for (arm, source, method, seed, subject), rows in groups.items():
            assert len(rows) == 6 and len({(row["task"], row["shots"]) for row in rows}) == 6
            folder = run/(arm+"_"+"-".join(str(i) for i in source))
            tag = f"{method}_{seed if seed is not None else 'closed_form'}"
            stem = f"{tag}_sub{subject:02d}"
            assert (folder / f"{tag}.pt").is_file()
            log = [json.loads(line) for line in (folder/f"{tag}_training.jsonl").read_text().splitlines()]
            expected = (len(metadata["config"]["ridge_alphas"]) if seed is None else
                        metadata["config"]["epochs"]*(3 if method in ANCHORS else 1))
            assert len(log) == expected and all(np.isfinite(x.get("loss", 0)) for x in log)
            with np.load(folder/f"{stem}_ranks.npz", allow_pickle=False) as data:
                if metadata["save_scores"]:
                    with np.load(folder/f"{stem}_scores.npz", allow_pickle=False) as score_data:
                        outcomes = verify_group(data, score_data, rows)
                else:
                    outcomes = verify_group(data, None, rows)
            for (task, shot), outcome in outcomes.items():
                subjects[arm, task, shot, method][subject].append(outcome)
    result = defaultdict(dict)
    for (arm, task, shot, method), group in subjects.items():
        ids = sorted(group)
        result[arm, task, shot][method] = ids, np.stack([np.mean(group[i], axis=0) for i in ids])
    return complete, result


def verify_raw(directory, design_path):
    config = json.loads((directory/"run.json").read_text(encoding="utf-8"))
    assert config["design_sha256"] == sha256(design_path)
    with np.load(design_path, allow_pickle=False) as spec:
        for subject in config["sources"]:
            with np.load(directory/f"sub{int(subject):02}_events.npz", allow_pickle=False) as trials:
                groups = []
                for part in ("fit", "val", "fine"):
                    groups.append(set(trials[f"{part}_groups"]))
                    assert np.isin(trials[f"{part}_global_ids"], spec[part]).all()
                assert sum(map(len, groups)) == len(set.union(*groups))
    rows = json.loads((directory/"summary.json").read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    for row in rows:
        i, m, w, task = row["subject"], row["method"], row["window"], row["task"]
        stem = (f"alljoined_{i:02}_{m}_ranks.npz" if row["arm"] == "cross_dataset" else
                f"sub{i:02}_{m}_{w}_{'fine' if task == 'mixed' else task}_ranks.npz")
        with np.load(directory/stem, allow_pickle=False) as data:
            ranks = data["fine" if task == "fine" else "rank"]
            np.testing.assert_allclose(row["top1"], np.mean(ranks == 1))
            np.testing.assert_allclose(row["mrr"], np.mean(1/ranks))
            assert len(ranks) == row["n"]
        grouped["/".join((row["arm"], w, m, task))].append(row)
    return {k: dict(subjects=len(v), queries=sum(x["n"] for x in v),
                    top1=float(np.mean([x["top1"] for x in v])), mrr=float(np.mean([x["mrr"] for x in v])))
            for k, v in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--raw", type=Path, nargs="+", default=[])
    parser.add_argument("--audit-eeg", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    design = audit_design(args.design, args.previous)
    rows, groups = audit_runs(args.runs)
    seed = np.random.default_rng(20261125)
    config = json.loads((args.design.with_name("config.json")).read_text())
    reference = config["comparison_reference"]
    intervals = {}
    for key, group in groups.items():
        arrays = {k: v for k, (_, v) in group.items()}
        if reference in group:
            reference_ids, reference_values = group[reference]
            arrays.update({f"{k}_minus_{reference}": v-reference_values
                           for k, (who, v) in group.items() if who == reference_ids and k != reference})
        for method, control in (("ridge_dreamsim_pca", "ridge_dreamsim_base_pca"),
                                ("cnn_dreamsim", "cnn_dreamsim_base"),
                                ("near_dreamsim", "near_dreamsim_base")):
            if method in group and control in group and group[method][0] == group[control][0]:
                arrays[f"{method}_minus_{control}"] = group[method][1] - group[control][1]
        intervals["/".join(key)] = cluster_intervals(arrays, seed, config["bootstrap_draws"])
    raw = {p.name: verify_raw(p, args.design) for p in args.raw}
    eeg = audit_eeg(args.design.parent) if args.audit_eeg else None
    with args.out.open("x", encoding="utf-8") as target:
        json.dump(dict(design_concepts=design, verified_rows=len(rows), aggregated=aggregate(rows),
                       intervals=intervals, raw=raw, eeg_duplicates=eeg), target, indent=2, allow_nan=False)
    print(f"Verified {len(rows)} main/supplement metric rows and {len(raw)} raw experiments.")


if __name__ == "__main__":
    main()
