"""Audit exact candidate sets with saved and independently replayed NEAR scores."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from alljoined_photo import features
from audit_gallery_prior import normalized
from check_eeg_gallery_prior import standardize_scores, weighted_bootstrap
from model import score_ranks
from neurodisc_benchmark import standardize, write_json
from neurodisc_evidence import load_near
from three_dataset_repetition import summarize_scores


SEEDS = (20261123,20261124)
WIDTH = 4


def audit(scores, labels, visual, width):
    visual = normalized(visual.astype(np.float64))
    similarity = visual @ visual.T
    order = similarity.copy()
    np.fill_diagonal(order,-np.inf)
    nearest = np.argsort(-order,axis=1,kind="stable")[:,:width-1]
    groups = np.column_stack((np.arange(len(visual)),nearest))
    queries = [scores[labels==i] for i in range(len(visual))]
    metrics = {f"{scheme}_{method}":np.zeros(len(visual)) for scheme in ("anchor","uniform")
               for method in ("near","cue","near_plus_cue")}
    for i,group in enumerate(groups):
        if not all(len(queries[j]) for j in group):
            raise ValueError("Exact-gallery reweighting needs true EEG queries for each candidate")
        cue = similarity[np.ix_(group,group)].sum(axis=1) - 1
        standardized_cue = standardize_scores(cue)
        predictions = {"near":[],"cue":[],"near_plus_cue":[]}
        for truth, target in enumerate(group):
            measured = queries[target][:,group]
            for method, score in (("near",measured),("cue",cue[None,:]),
                                  ("near_plus_cue",standardize_scores(measured)+standardized_cue)):
                predictions[method].append(summarize_scores(score,truth)[1])
        for method, outcomes in predictions.items():
            metrics[f"anchor_{method}"][i] = outcomes[0]
            metrics[f"uniform_{method}"][i] = np.mean(outcomes)
    if np.max(np.abs(metrics["uniform_cue"]-1/width))>1e-12:
        raise ValueError("The exact candidate-only chance guarantee failed")
    for method in ("near","cue","near_plus_cue"):
        metrics[f"anchor_minus_uniform_{method}"] = metrics[f"anchor_{method}"]-metrics[f"uniform_{method}"]
    for scheme in ("anchor","uniform"):
        metrics[f"{scheme}_near_plus_cue_minus_near"] = metrics[f"{scheme}_near_plus_cue"]-metrics[f"{scheme}_near"]
    return metrics


def aggregate(people):
    arrays = {key:np.stack([person[key] for person in people]) for key in people[0]}
    estimates = weighted_bootstrap(arrays)
    rng = np.random.default_rng(20261124)
    draws = rng.multinomial(len(people),np.full(len(people),1/len(people)),size=12000)/len(people)
    for key in arrays:
        participant_scores = arrays[key].mean(axis=1)
        estimates[key]["fixed_gallery_participant_ci95"] = np.quantile(draws@participant_scores,[.025,.975]).tolist()
        estimates[key]["participant_values"] = participant_scores.tolist()
    return estimates


def seed_mean(views):
    return {key:np.mean([scores[key] for scores in views],axis=0) for key in views[0]}


def things(root, visual, task, width):
    people = []
    for person in range(1,11):
        metrics = []
        for seed in SEEDS:
            p = root/f"within_{person}"/f"near_dreamsim_{seed}_sub{person:02}"
            with (np.load(p.with_name(p.name+"_scores.npz"),allow_pickle=False) as scores,
                  np.load(p.with_name(p.name+"_ranks.npz"),allow_pickle=False) as ranks):
                metrics.append(audit(scores[task],ranks[task+"_truth"],visual,width))
        people.append(seed_mean(metrics))
    return aggregate(people)


def alljoined(root, data, task, width):
    with np.load(data/"features.npz",allow_pickle=False) as archive:
        bank = {key:archive[key] for key in archive.files}
    people = []
    for person in range(1,11):
        path = root/f"sub-{person:02}"
        with (np.load(data/f"sub-{person:02}_epochs.npz",allow_pickle=False) as epochs,
              np.load(path/"standardizer.npz",allow_pickle=False) as scale):
            ids = {k:epochs[k+"_ids"] for k in ("fit","val","fine","official")}
            queries = standardize(epochs[task],scale["center"],scale["scale"])
        picture = features(bank,ids)
        if task=="official":
            raw_cue = bank["test"][ids[task]]
        else:
            at = np.searchsorted(bank["train_ids"],ids[task])
            if not np.array_equal(bank["train_ids"][at],ids[task]):
                raise ValueError("Alljoined image order changed")
            raw_cue = bank["train"][at]
        labels = np.repeat(np.arange(len(queries)),queries.shape[1])
        metrics = []
        for seed in SEEDS:
            near = load_near(path,"near",seed,17,100,128)
            scores = near(queries.flatten(0,1),picture[task])
            with np.load(path/f"ranks_{seed}.npz",allow_pickle=False) as reference:
                ranks = score_ranks(scores,labels)
                saved = reference[f"validation_near_{task}_rank"]
                discrepancies = np.count_nonzero(ranks!=saved)
                if discrepancies:
                    raise ValueError(f"Alljoined NEAR replay {task}, {person}, {seed} changed "
                                     f"{discrepancies}/{len(saved)} ranks")
            metrics.append(audit(scores,labels,raw_cue,width))
        people.append(seed_mean(metrics))
    return aggregate(people)


def orha(root, original, width):
    design = json.loads((root/"design.json").read_text(encoding="utf-8"))
    visual = np.load(root/"dreamsim.npy",allow_pickle=False)
    people = []
    for person in design["subjects"]:
        fold_metric = []
        for fold, selection in enumerate(design["splits"],1):
            metrics = []
            for seed in SEEDS:
                file = f"{person}_{seed}"
                with (np.load(root/f"fold-{fold}"/f"{file}_scores.npz",allow_pickle=False) as data,
                      np.load(original/f"fold-{fold}"/f"{file}_ranks.npz",allow_pickle=False) as prior,
                      np.load(root/f"fold-{fold}"/f"{file}_ranks.npz",allow_pickle=False) as new):
                    if not all(np.array_equal(prior[k],new[k]) for k in new.files):
                        raise ValueError(f"ORHA ranks changed during replay for {file}")
                    if not np.array_equal(data["candidates"],selection["fine"]):
                        raise ValueError(f"ORHA image order changed for {file}")
                    metrics.append(audit(data["k1_near"],data["k1_truth"],visual[data["candidates"]],width))
            fold_metric.append((selection["fine"],seed_mean(metrics)))
        whole = {k:np.full(len(visual),np.nan) for k in fold_metric[0][1]}
        for photo_ids, results in fold_metric:
            for key, values in results.items():
                whole[key][photo_ids] = values
        people.append(whole)
    return aggregate(people)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--study",choices=("things","alljoined","orha"),required=True)
    parser.add_argument("--width",type=int,choices=(4,8,16),default=WIDTH)
    args = parser.parse_args()
    start = perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    root = args.results
    if args.study == "things":
        source = root/"neurodisc_benchmark_anchor_perceptual_v1"
        with (np.load(root/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz",allow_pickle=False) as visual,
              np.load(root/"neurodisc_benchmark_data_v1/design.npz",allow_pickle=False) as split):
            output = {"official":things(source,visual["test"],"official_k1",args.width)}
            positions = {photo:i for i,photo in enumerate(visual["train_ids"])}
            lookup = np.array([positions[photo] for photo in split["fine"]])
            if not np.array_equal(visual["train_ids"][lookup],split["fine"]):
                raise ValueError("THINGS-EEG2 image order changed")
            output["fine"] = things(source,visual["train"][lookup],"fine_k1",args.width)
    elif args.study == "alljoined":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        output = {task:alljoined(root/"alljoined_photo_benchmark_v1",root/"alljoined_photo_data_v2",task,args.width)
                  for task in ("official","fine")}
    else:
        output = {"fine":orha(root/"orha_photo_gallery_replay_v1",root/"orha_photo_benchmark_v1",args.width)}
    write_json(args.out/"results.json",dict(study=args.study,metrics=output,seeds=SEEDS,candidates=args.width,
                                           seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
