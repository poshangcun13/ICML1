"""Replay frozen EEG models under all four matched-gallery protocols."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from alljoined_photo import SEED as ALLJOINED_SEED, features
from gallery_protocols import PROTOCOLS, SEED, build_design, describe, evaluate_packet, ranked_metrics
from model import score_ranks
from neurodisc_benchmark import build_targets, normalize, sha256, standardize, write_json
from neurodisc_evidence import Evidence, Plan, cohort_reliability, load_near, score_views
from strong_gallery_replay import SEEDS


NEAR = "NEAR + DreamSim"
METHODS = {"near":NEAR, "ensemble":"NEAR + fusion", "neurodisc":"NEAR + NeuroDisc"}
THINGS_EXTRA = {
    "NEAR + base DINO": ("neurodisc_benchmark_anchor_perceptual_v1", "near_dreamsim_base", True),
    "Ridge + CLIP": ("neurodisc_benchmark_main_v1", "ridge_clip_closed_form", False),
    "Ridge + CLIP PCA": ("neurodisc_benchmark_main_v1", "ridge_clip_pca_closed_form", False),
    "Ridge + DINO PCA": ("neurodisc_benchmark_main_v1", "ridge_dino_pca_closed_form", False),
    "Temporal CNN + CLIP": ("neurodisc_benchmark_main_v1", "cnn_clip", True),
    "NICE + CLIP": ("neurodisc_benchmark_main_v1", "nice_clip", True),
    "ATM + CLIP": ("neurodisc_benchmark_main_v1", "atm_clip", True),
    "NEAR + CLIP": ("neurodisc_benchmark_main_v1", "near_clip", True),
    "ViEEG + RN50": ("neurodisc_benchmark_vieeg_v1", "vieeg_rn50", True),
    "Temporal CNN + DreamSim": ("neurodisc_benchmark_perceptual_v1", "cnn_dreamsim", True),
    "Temporal CNN + base DINO": ("neurodisc_benchmark_perceptual_v1", "cnn_dreamsim_base", True),
    "Ridge + DreamSim PCA": ("neurodisc_benchmark_perceptual_v1", "ridge_dreamsim_pca_closed_form", False),
    "Ridge + base DINO PCA": ("neurodisc_benchmark_perceptual_v1", "ridge_dreamsim_base_pca_closed_form", False),
}


def load_plans(parent, selection, key):
    lock = parent/selection
    if sha256(lock) != (parent/"selection_sha256.txt").read_text(encoding="utf-8"):
        raise ValueError(f"Invalid validation lock in {parent}")
    plans = json.loads(lock.read_text(encoding="utf-8"))[key]
    return {name: Plan(**plans[name]["plan"]) for name in ("ensemble", "neurodisc")}


def fit_branch(eeg, picture, plans, reliability, seed):
    windows = sorted({p.window for p in plans.values()})
    alphas = sorted({p.alpha for p in plans.values()})
    directions = sorted({p.pair_direction for p in plans.values() if p.pair_weight})
    if reliability is None:
        reliability = {w: torch.ones(len(eeg)//4*6, device="cuda") for w in windows}
    return Evidence(eeg, picture, windows, reliability, alphas, seed, directions)


def matrix_packet(predict, branch, eeg, image, plans):
    near = predict(eeg, image)
    components = branch.scores(eeg, image)
    scores = score_views(torch.from_numpy(near).cuda(), components, plans)
    return {METHODS[key]: scores[key].cpu().numpy() for key in METHODS}


def archive_scores(path, stem, tag, labels):
    with (np.load(path/f"{stem}_scores.npz",allow_pickle=False) as scores,
          np.load(path/f"{stem}_ranks.npz",allow_pickle=False) as ranks):
        np.testing.assert_array_equal(labels, ranks[f"{tag}_truth"])
        return scores[tag]


def things(root):
    data = root/"neurodisc_benchmark_data_v1"
    anchor = root/"neurodisc_benchmark_anchor_perceptual_v1"
    saved = root/"neurodisc_evidence_v2"
    plans = load_plans(saved,"validation.json","dreamsim")
    with (np.load(data/"design.npz",allow_pickle=False) as design,
          np.load(root/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz",allow_pickle=False) as bank,
          np.load(saved/"dreamsim_pca.npz",allow_pickle=False) as pca):
        parts = ("fit","val","fine","official")
        images = dict(zip(parts, [*np.split(bank["train"], np.cumsum([len(design[k]) for k in parts[:2]])),bank["test"]]))
        photo = {k:design[k] for k in ("fine","official")}
        np.testing.assert_array_equal(bank["train_ids"],np.concatenate([design[k] for k in parts[:3]]))
        np.testing.assert_array_equal(bank["test_ids"],photo["official"])
        picture = {k:torch.from_numpy(normalize((v-pca["center"])@pca["basis"]).astype(np.float32)).cuda() for k,v in images.items()}
    source_folds = json.loads((data/"config.json").read_text(encoding="utf-8"))["source_folds"]
    reliabilities = [(set(fold),cohort_reliability(data,anchor,fold)) for fold in source_folds]
    for person in range(1,11):
        folder = anchor/f"within_{person}"
        with (np.load(data/f"sub-{person:02}.npz",allow_pickle=False) as eeg,
              np.load(folder/"standardizer.npz",allow_pickle=False) as ref):
            center,scale = ref["center"],ref["scale"]
            fit = standardize(eeg["fit"],center,scale)
        weights = next(weight for fold,weight in reliabilities if person not in fold)
        branch = fit_branch(fit,picture["fit"],plans,weights,20261127+person)
        targets = build_targets(data,person,center,scale)
        for seed in SEEDS:
            near = load_near(folder,"near_dreamsim",seed,17,100,128)
            with np.load(saved/f"test/dreamsim/sub-{person:02}_{seed}.npz",allow_pickle=False) as ref:
                for task, views in targets.items():
                    for shot,(eeg,truth) in views.items():
                        tag = f"{task}_{shot}"
                        packet = matrix_packet(near,branch,eeg,picture[task],plans)
                        np.testing.assert_array_equal(truth,ref[f"{tag}_truth"])
                        for key, name in METHODS.items():
                            np.testing.assert_array_equal(score_ranks(packet[name],truth),ref[f"{tag}_{key}_ranks"])
                        for name,(directory,method,randomized) in THINGS_EXTRA.items():
                            source = root/directory/f"within_{person}"
                            stem = f"{method}_{seed}_sub{person:02}" if randomized else f"{method}_sub{person:02}"
                            with np.load(source/"standardizer.npz",allow_pickle=False) as stats:
                                np.testing.assert_array_equal(stats["center"],center)
                                np.testing.assert_array_equal(stats["scale"],scale)
                            packet[name] = archive_scores(source,stem,tag,truth)
                        yield person, seed, task, shot, truth, packet, images[task], photo[task]


def alljoined(root):
    baseline = root/"alljoined_photo_benchmark_v1"
    data = root/"alljoined_photo_data_v2"
    plans = load_plans(baseline,"selection.json","validation")
    with (np.load(data/"features.npz",allow_pickle=False) as archive,
          np.load(root/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz",allow_pickle=False) as shared):
        bank = {k: archive[k] for k in archive.files}
        official_vision = shared["test"]
    for person in range(1,11):
        folder = baseline/f"sub-{person:02}"
        with (np.load(data/f"sub-{person:02}_epochs.npz",allow_pickle=False) as archive,
              np.load(folder/"standardizer.npz",allow_pickle=False) as ref):
            ids = {k:archive[k+"_ids"] for k in ("fit","val","fine","official")}
            eeg = {k:standardize(archive[k],ref["center"],ref["scale"]) for k in ("fit","fine","official")}
        np.testing.assert_array_equal(ids["official"],np.arange(len(official_vision)))
        picture = features(bank,ids)
        branch = fit_branch(eeg["fit"],picture["fit"],plans,None,ALLJOINED_SEED+person)
        vision = {"official":official_vision, "fine":bank["train"][np.searchsorted(bank["train_ids"],ids["fine"])]}
        for seed in SEEDS:
            near = load_near(folder,"near",seed,17,100,128)
            with np.load(folder/f"ranks_{seed}.npz",allow_pickle=False) as ref:
                for task in vision:
                    x = eeg[task]
                    if x.shape[1] >= 4 and x.shape[1] % 4 == 0:
                        means = x.reshape(len(x),-1,4,*x.shape[2:]).mean(dim=2)
                        views = {"k1":x,"k4":means}
                    else:
                        views = {"k1":x}
                    for shot,query in views.items():
                        truth = np.repeat(np.arange(len(query)),query.shape[1])
                        packet = matrix_packet(near,branch,query.flatten(0,1),picture[task],plans)
                        if shot=="k1":
                            np.testing.assert_array_equal(truth,ref[f"{task}_truth"])
                            for key,name in METHODS.items():
                                np.testing.assert_array_equal(score_ranks(packet[name],truth),ref[f"validation_{key}_{task}_rank"])
                        yield person,seed,task,shot,truth,packet,vision[task],ids[task]


def orha(root):
    baseline = root/"orha_photo_gallery_replay_v1"
    design = json.loads((baseline/"design.json").read_text(encoding="utf-8"))
    vision = np.load(baseline/"dreamsim.npy",allow_pickle=False)
    for person in design["subjects"]:
        for fold,part in enumerate(design["splits"],1):
            for seed in SEEDS:
                path = baseline/f"fold-{fold}"/f"{person}_{seed}_scores.npz"
                with np.load(path,allow_pickle=False) as ref:
                    ids = ref["candidates"]
                    np.testing.assert_array_equal(ids,part["fine"])
                    for shot in ("k1","k4"):
                        packet = {name:ref[f"{shot}_{key}"] for key,name in METHODS.items()}
                        yield person,seed,f"fold-{fold}",shot,ref[f"{shot}_truth"],packet,vision[ids],ids


@lru_cache
def bootstrap_draws(n):
    rng = np.random.default_rng(SEED)
    return rng.multinomial(n,np.full(n,1/n),size=12000).astype(np.float64)/n


def fixed_interval(values):
    scores = np.asarray(values)
    n = len(scores)
    simulated = bootstrap_draws(n)@scores
    return dict(mean=float(scores.mean()), ci95=np.quantile(simulated,[.025,.975]).tolist(),participants=n)


def summarize(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for subject, seed, task, shot, width, protocol, model, metrics in rows:
        pool = "held_folds" if task.startswith("fold-") else task
        for metric, value in metrics.items():
            grouped[pool,shot,width,model,metric][subject,protocol].append(value)
    result = {}
    for (pool,shot,width,model,metric),values in grouped.items():
        table = result.setdefault(pool,{}).setdefault(shot,{}).setdefault(str(width),{}).setdefault(model,{})
        people = sorted({person for person,_ in values})
        policies = list(dict.fromkeys(policy for _,policy in values))
        estimates = {policy:np.array([np.mean(values[p,policy]) for p in people]) for policy in policies}
        table[metric] = {key:fixed_interval(score) for key,score in estimates.items()}
        if "Balanced-Hard" in estimates:
            table[metric]["Target-Hard minus Balanced-Hard"] = fixed_interval(estimates["Target-Hard"]-estimates["Balanced-Hard"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--study",choices=("things","alljoined","orha"),required=True)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    args.out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    rows, designs, receipt = [], {}, {}
    population = {"things":things,"alljoined":alljoined,"orha":orha}[args.study]
    for person,seed,task,shot,truth,packet,vision,ids in population(args.results):
        bank = f"fine-sub-{person:02}" if args.study=="alljoined" and task=="fine" else task
        for width in (4,8):
            if (bank,width) not in designs:
                similarity, protocols = build_design(vision,width)
                designs[bank,width] = ids.copy(),similarity,protocols
                file = args.out/f"{bank}_k{width}_galleries.npz"
                arrays = {f"{i}_{key}": getattr(policy,key) for i,policy in enumerate(protocols.values())
                          for key in ("groups","probabilities","target_weights")}
                np.savez_compressed(file, candidate_ids=ids, protocol_names=PROTOCOLS, **arrays)
                receipt[f"{bank}/{width}"] = dict(sha256=sha256(file), candidates=len(ids),
                                                   protocols=describe(similarity,protocols))
            known_ids,similarity,protocols = designs[bank,width]
            np.testing.assert_array_equal(ids,known_ids)
            for name,outcomes in evaluate_packet(packet,truth,similarity,protocols).items():
                rows.extend((person,seed,task,shot,width,condition,name,values) for condition,values in outcomes.items())
        for name,matrix in packet.items():
            top1,mrr = ranked_metrics(matrix,matrix[np.arange(len(truth)),truth,None])
            rows.append((person,seed,task,shot,len(ids),"Full",name,dict(top1=float(top1.mean()),mrr=float(mrr.mean()))))
    write_json(args.out/"rows.json",rows)
    write_json(args.out/"results.json",dict(study=args.study, design=receipt, seeds=SEEDS,
                                           metrics=summarize(rows), seconds=perf_counter()-start))
    print(f"Verified {len(rows)} model/protocol rows for {args.study}",flush=True)


if __name__=="__main__":
    main()
