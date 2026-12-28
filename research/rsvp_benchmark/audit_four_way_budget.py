"""Audit 4-way BEE with disjoint photo allocation and independent calibration."""

import argparse
from pathlib import Path

import numpy as np

from audit_gallery_comparison import METHODS
from audit_gallery_tail import REVISED, build
from gallery_protocols import SEED
from gallery_quality_metrics import budget_error, collect_trials, stratified_trial_variance
from neurodisc_benchmark import write_json
from verify_gallery_panel import REQUESTED_PANEL


PEOPLE, PHOTO_BUDGET = 4, 8
STUDIES = ("things", "alljoined", "orha")


def fold_arrays(data, protocol, model, people, folds):
    return [np.stack([data[4, protocol, person, fold, model] for person in people]) for fold in folds]


def calibration_proxy(trials, order, count):
    """Fit a fixed per-photo proxy using leave-one-participant calibration residuals."""
    value = trials.mean(axis=-1)
    people, n = value.shape
    if people < 2:
        raise ValueError("Need two or more independent calibration participants")
    leave_one = (value.sum(axis=0)[None, :]-value)/(people-1)
    numerator, denominator = 0., 0.
    for block in np.array_split(order, count):
        if len(block) <= 1:
            continue
        y, x = value[:, block], leave_one[:, block]
        y = y-y.mean(axis=1, keepdims=True)
        x = x-x.mean(axis=1, keepdims=True)
        numerator += len(block)*np.sum(x*y)
        denominator += len(block)*np.sum(x*x)
    scale = float(np.clip(numerator/denominator, 0., 1.)) if denominator > 1e-12 else 0.
    return scale*value.mean(axis=0), scale


def disjoint_covariance(values, order, strata):
    """Expected covariance between two distinct participants' stratified photo estimates."""
    people, n = values.shape
    total = 0.
    for block in np.array_split(order, strata):
        size = len(block)
        centered = values[:, block]-values[:, block].mean(axis=1, keepdims=True)
        # Sum the off-diagonal entries of the participant cross-product matrix.
        product = np.square(centered.sum(axis=0)).sum()-np.square(centered).sum()
        cross = product/(people*(people-1)*size)
        total -= (size/n)**2 * cross/(size-1)
    return float(total)


def balanced_budgets(folds, order, proxies=None, participant_budget=PEOPLE, photo_budget=PHOTO_BUDGET):
    n_folds = len(folds)
    strata = photo_budget//n_folds
    if photo_budget % n_folds or len(order) != n_folds:
        raise ValueError("Photo budget must be shared equally across folds")
    per_person_mean = np.mean([f.mean(axis=(1, 2)) for f in folds], axis=0)
    if proxies is None:
        proxies = [0.]*n_folds
    residual = [v-np.asarray(q)[..., None] for v, q in zip(folds, proxies)]
    error = np.sum([[stratified_trial_variance(x, ind, strata) for x in fold]
                    for fold, ind in zip(residual, order)], axis=0)/n_folds**2
    if any(min(len(group) for group in np.array_split(ind, strata)) < participant_budget for ind in order):
        raise ValueError("Stratum too small for disjoint participant photo allocations")
    covariance = sum(disjoint_covariance(x.mean(axis=2), ind, strata)
                     for x, ind in zip(residual, order))/n_folds**2
    ordinary = budget_error(per_person_mean, error, participant_budget)
    adjusted = ordinary**2+(participant_budget-1)*covariance/participant_budget
    if adjusted < -1e-12:
        raise ValueError("Invalid complementary sampling variance")
    return float(max(0., adjusted)**.5)


def ordinary_budget(folds):
    return float(ordinary_variance(folds).sum()**.5)


def ordinary_variance(folds):
    """Subject, photo and repetition terms for the original fixed-budget estimator."""
    count = len(folds)
    people = len(folds[0])
    pictures = PHOTO_BUDGET//count
    means = np.mean([v.mean(axis=(1, 2)) for v in folds], axis=0)
    subject = (1-PEOPLE/people)*np.var(means, ddof=1)/PEOPLE
    photo = sum((1-pictures/f.shape[1])*f.mean(axis=2).var(axis=1, ddof=1).mean()
                for f in folds)/(pictures*count**2*PEOPLE)
    repetitions = sum(f.var(axis=2).mean() for f in folds)/(pictures*count**2*PEOPLE)
    return np.asarray([subject, photo, repetitions])


def define_groups(people, dataset):
    if dataset != "orha":
        other = "alljoined" if dataset == "things" else "things"
        return [(dataset, people[dataset], other, people[other])]
    split = np.random.default_rng(SEED+412).permutation(people[dataset])
    a, b = [s.tolist() for s in np.array_split(split, 2)]
    return [(dataset, a, dataset, b), (dataset, b, dataset, a)]


def assess(contributions, metadata, study, people):
    result = {}
    plan = define_groups(people, study)
    groups = sorted(metadata[study])
    order = [metadata[study][fold] for fold in groups]
    strata = PHOTO_BUDGET//len(groups)
    for protocol in (*METHODS, REVISED):
        record = {}
        for model in REQUESTED_PANEL:
            full = fold_arrays(contributions[study], protocol, model, people[study], groups)
            fold_results = []
            for dataset, test, source, cal in plan:
                calibration = fold_arrays(contributions[source], protocol, model, cal, groups)
                held = fold_arrays(contributions[dataset], protocol, model, test, groups)
                pair = [calibration_proxy(x, ids, strata) for x, ids in zip(calibration, order)]
                proxy, scale = zip(*pair)
                fold_results.append(dict(size=len(test), coefficients=list(scale), ordinary=ordinary_budget(held),
                    balanced=balanced_budgets(held, order), calibrated=balanced_budgets(held, order, proxy)))
            reference = {key: float(np.average([v[key]**2 for v in fold_results],
                                              weights=[v["size"] for v in fold_results])**.5)
                         for key in ("ordinary", "balanced", "calibrated")}
            components = ordinary_variance(full)
            record[model] = dict(ordinary=float(components.sum()**.5), balanced=balanced_budgets(full, order),
                                 ordinary_variance=components.tolist(),
                                 calibration_comparison=reference, groups=fold_results)
        components = np.mean([v["ordinary_variance"] for v in record.values()], axis=0)
        result[protocol] = dict(models=record,
            full={k: float(np.mean([v[k] for v in record.values()])) for k in ("ordinary", "balanced")},
            ordinary_variance=dict(zip(("subjects", "photos", "trials"), components.tolist())),
            matched={k: float(np.mean([v["calibration_comparison"][k] for v in record.values()]))
                     for k in ("ordinary", "balanced", "calibrated")})
    return dict(study=study, participants=len(people[study]), budget=[PEOPLE, PHOTO_BUDGET],
                split=[dict(evaluation=d, test=[str(x) for x in t], calibration=s, pilot=[str(x) for x in c])
                       for d, t, s, c in plan], scores=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--orha", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tables, metadata, people = {}, {}, {}
    for study in STUDIES:
        design = args.orha if study == "orha" else args.shared
        inputs, _, masses, order = build(args.results, study, [design], widths=(4,))
        trials, _, packets = collect_trials(args.results, study, inputs, masses, measure_qcs=False)
        tables[study], metadata[study] = trials, order
        people[study] = sorted({key[2] for key in trials})
        if len(trials) != packets*16:
            # Four protocols and eight models are pooled over the two seeds.
            raise ValueError(f"Unexpected 4-way query coverage: {study}")
        print(study, "packets", packets, flush=True)
    for study in STUDIES:
        report = assess(tables, metadata, study, people)
        write_json(args.out/f"{study}.json", report)
        print(study, [(name, values["full"], values["matched"]) for name, values in report["scores"].items()],
              flush=True)


if __name__ == "__main__":
    main()
