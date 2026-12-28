"""Validation-selected bidirectional EEG decoder and fixed neural score fusion."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from data import visuals
from gallery_external_baselines import archive, cohorts
from gallery_protocols import build_design, PROTOCOLS
from gallery_quality_metrics import capability_and_trials, gallery_index
from neurodisc_benchmark import (fit_standardizer, official_views, repetition_views, standardize,
                                 write_json)
from replay_gallery_coverage import frozen_gallery, uniform_trial_top1
from replay_gallery_frontier import study_packets
from run_gallery_protocols import fixed_interval


DEVICE = "cuda"
RIDGE = (0.03, 0.3, 3.0)
WINDOWS = ((7, 23), (7, 40), (0, 60))
MIXES = (0., .5, 1.)
N = torch.nn.functional.normalize


def tensor(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float32)


def eeg_vector(x, window):
    a, b = window
    data = x[..., a:b]
    return torch.nn.functional.adaptive_avg_pool1d(data, 8).flatten(1)


def ridge(x, y, rate):
    if len(x) < x.shape[1]:
        kernel = x @ x.T
        return x.T @ torch.linalg.solve(kernel + rate*kernel.diag().mean().clamp_min(1e-6)*
                                         torch.eye(len(kernel), device=x.device), y)
    gram = x.T @ x
    return torch.linalg.solve(gram + rate*gram.diag().mean().clamp_min(1e-6)*
                              torch.eye(len(gram), device=x.device), x.T @ y)


def row_standardize(x):
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True).clip(1e-6)


def bank_scores(fit, queries, image, window, rate):
    x = eeg_vector(fit.flatten(0, 1), window).reshape(*fit.shape[:2], -1).mean(1)
    y = tensor(image["fit"])
    mx, my = x.mean(0), y.mean(0)
    x, y = x-mx, y-my
    # Inverse map compares whitened EEG-model residuals with stimulus-evoked templates.
    residual = eeg_vector(fit.flatten(0, 1), window).reshape(*fit.shape[:2], -1)
    noise = (residual-residual.mean(1, keepdim=True)).square().mean((0,1))
    scale = (noise+.25*noise.mean()).sqrt().clamp_min(1e-4)
    x = x/scale
    forward = ridge(x, y, rate)
    inverse = ridge(y, x, rate)
    outputs = {}
    for part, query in queries.items():
        q = (eeg_vector(query, window)-mx)/scale
        features = tensor(image[part])-my
        f = (N(q@forward) @ N(features).T).cpu().numpy()
        b = (N(q) @ N(features@inverse).T).cpu().numpy()
        outputs[part] = (row_standardize(f), row_standardize(b))
    return outputs


def held_things(root, limit):
    data = root/"neurodisc_benchmark_data_v1"
    split = archive(data/"design.npz")
    photo = archive(root/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz")
    clip = visuals()
    ids = {part: split[part] for part in ("fit", "val")}
    lookup = {int(i): j for j,i in enumerate(photo["train_ids"])}
    indexes = {k:[lookup[int(i)] for i in values] for k,values in ids.items()}
    assert not np.intersect1d(ids["fit"], ids["val"]).size
    images = {"dreamsim":{**{k:photo["train"][i] for k,i in indexes.items()}, "test":photo["test"]},
              "clip":{**{k:clip["train"][i] for k,i in ids.items()}, "test":clip["test"]}}
    for person in range(1, (limit or 10)+1):
        with np.load(data/f"sub-{person:02}.npz", allow_pickle=False) as z:
            fit, val = z["fit"], z["val"]
            center, scale = fit_standardizer(fit)
            views = official_views({f"k{k}":standardize(z[f"official{k}"],center,scale) for k in (1,4)})
        yield str(person), "official", standardize(fit,center,scale), standardize(val,center,scale), views["k1"], images, split["official"]


def held(root, study, limit):
    if study=="things":
        yield from held_things(root, limit)
        return
    args = SimpleNamespace(results=root, study=study, limit=limit,
                           views=root/f"gallery_external_views_{study}_v2/views.npz")
    for person, task, eeg, features, _, ids in cohorts(args):
        center, scale = fit_standardizer(eeg["fit"])
        fit, val, test = [standardize(eeg[k],center,scale) for k in ("fit","val","test")]
        yield str(person), task, fit, val, repetition_views(test)["k1"], {
            "dreamsim":features["dreamsim"], "clip":features["clip_h14" if study=="alljoined" else "clip"]}, ids


def eval_context(vision, labels, width, coverage=None):
    rows = np.stack([np.flatnonzero(labels==i) for i in range(len(vision))])
    _, sets = build_design(vision, width)
    result = {p:(gallery_index(sets[p], len(vision)), 0.) for p in PROTOCOLS}
    result["Uniform N-way"] = None,1.
    result["Coverage-maximin"] = result["Symmetric-Hard"] if coverage is None else (
        (None,1.) if coverage[1] >= 1 else (gallery_index(coverage[0],len(vision)),coverage[1]))
    return rows, result


def metric(scores, rows, labels, width, option, uniform=None):
    if option[1]:
        if uniform is None:
            uniform = uniform_trial_top1(scores,labels,width).mean()
        if option[0] is None:
            return float(uniform)
    values,_ = capability_and_trials(scores,None,rows,[],option[0])
    return float(values.mean()+option[1]*(uniform if uniform is not None else 0.))


def coverage_designs(root, study):
    suffix = "_orha" if study=="orha" else ""
    first = root/f"gallery_four_spread{suffix}_v1"
    last = root/f"gallery_tail_external_{'orha' if suffix else 'things'}_8"
    return {**frozen_gallery(first), **frozen_gallery(last)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--study", choices=("things","alljoined","orha"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    official = coverage_designs(args.results,args.study)
    panels = defaultdict(list)
    for person,task,seed,packet in study_packets(args.results,args.study):
        if args.limit and args.study!="orha" and int(person)>args.limit:
            continue
        if args.limit and args.study=="orha" and len({x[0] for x in panels})>=args.limit and (str(person),task) not in panels and str(person) not in {x[0] for x in panels}:
            continue
        panels[str(person),task].append(packet)
    selections, records, tests = [], [], {}
    for person,task,fit,val,(test,labels),images,ids in held(args.results,args.study,args.limit):
        # Fixed validation subset for GPU/LP cost, and full held test pool.
        take = np.linspace(0,len(val)-1, min(64,len(val)), dtype=int)
        v = val[take].flatten(0,1)
        vl = np.repeat(np.arange(len(take)),val.shape[1])
        vm = {k:eval_context(images["dreamsim"]["val"][take],vl,k) for k in (4,8)}
        validation = defaultdict(list)
        prediction = []
        for window in WINDOWS:
            for rate in RIDGE:
                outputs=[]
                for image in images.values():
                    parts={**image,"val":image["val"][take]}
                    outputs.append(bank_scores(fit,{"val":v,"test":test},parts,window,rate))
                for mix in MIXES:
                    score={part:np.mean([(1-mix)*item[part][0]+mix*item[part][1] for item in outputs],axis=0)
                           for part in ("val","test")}
                    idx=len(prediction)
                    prediction.append((window,rate,mix,score["test"]))
                    for k,(rows,schemes) in vm.items():
                        uniform=uniform_trial_top1(score["val"],vl,k).mean()
                        for p,option in schemes.items():
                            validation[k,p].append((metric(score["val"],rows,vl,k,option,uniform),idx))
                    validation[0,"Full"].append((float((score["val"].argmax(1)==vl).mean()),idx))
        sources=panels[person,task]
        assert len(sources)==2
        matrices=defaultdict(list)
        for packet in sources:
            np.testing.assert_array_equal(labels,packet["k1_truth"])
            np.testing.assert_array_equal(ids,packet["candidate_ids"])
            for k,s in packet.items():
                if k.startswith("k1_") and k!="k1_truth":
                    matrices[k[3:]].append(row_standardize(s))
        ensemble=np.mean([np.mean(m,axis=0) for m in matrices.values()],axis=0)
        if task not in tests:
            tests[task]={}
            for width in (4,8):
                check,design,mass=official[task,width]
                np.testing.assert_array_equal(check,ids)
                tests[task][width]=eval_context(images["dreamsim"]["test"],labels,width,(design,mass))
        for (width, protocol), estimates in validation.items():
            accuracy, idx=max(estimates,key=lambda x:(x[0],-x[1]))
            window,rate,mix,student=prediction[idx]
            selections.append(dict(person=person,task=task,k=width,protocol=protocol,window=window,
                                   ridge=rate,inverse_weight=mix,validation_top1=accuracy))
            def score_test(s):
                if width==0:
                    return float((s.argmax(1)==labels).mean())
                rows,scheme=tests[task][width]
                return metric(s,rows,labels,width,scheme[protocol])
            variants={"Bidirectional":student,"Neural mean":ensemble,
                      "Residual fusion":.8*row_standardize(ensemble)+.2*row_standardize(student)}
            estimates={name:score_test(s) for name,s in variants.items()}
            estimates.update({name:float(np.mean([score_test(s) for s in values])) for name,values in matrices.items()})
            records.append(dict(person=person,task=task,k=width,protocol=protocol,top1=estimates))
        print(args.study,person,task,round(perf_counter()-start,1),flush=True)
    means=defaultdict(lambda:defaultdict(list))
    for row in records:
        for name,point in row["top1"].items():
            means[row["k"],row["protocol"],name][row["person"]].append(point)
    result=defaultdict(dict)
    for (width,p,name), people in means.items():
        result[f"{width}/{p}"][name]=fixed_interval([np.mean(x) for x in people.values()])
    write_json(args.out/"results.json",dict(study=args.study,selection=selections,rows=records,summary=result,
               elapsed=perf_counter()-start))


if __name__ == "__main__":
    main()
