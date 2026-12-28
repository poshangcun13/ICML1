"""Audit fixed EEG scores using identical-gallery, exact target-matched comparisons."""

import argparse
from collections import defaultdict
from itertools import combinations
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack
from scipy.stats import kendalltau
import torch

from gallery_protocols import GalleryDesign, SEED, build_design, describe, ranked_metrics, score_protocol
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import NEAR, alljoined, archive_scores, fixed_interval, orha, things


CLASSICAL = {"EEGNet":"eegnet", "ShallowConvNet":"shallowconvnet", "DeepConvNet":"deepconvnet"}
REQUESTED_PANEL = ("AlignVis (NICE + DreamSim)","ViEEG + RN50","UBP (RN50)",
                   "AVDE retrieval (LaBraM)","NeuroBridge",*CLASSICAL)
SHUFFLES = 32


def matched_target_design(target, balanced):
    """Use a common gallery distribution that also matches the target distribution exactly."""
    np.testing.assert_array_equal(target.groups, balanced.groups)
    n,k = target.groups.shape
    original = target.groups[target.target_weights]
    np.testing.assert_array_equal(original, np.arange(n))
    transition = np.zeros((n,n))
    transition[target.groups,np.arange(n)[:,None]] = 1/k
    identity = np.eye(n)
    equality = np.column_stack((np.vstack((transition-identity,np.ones((1,n)))),np.zeros((n+1,n))))
    bounds = np.block([[identity,-identity],[-identity,-identity]])
    solved = linprog(np.r_[np.zeros(n),np.ones(n)],A_ub=bounds,b_ub=np.r_[np.full(n,1/n),np.full(n,-1/n)],
                     A_eq=equality,b_eq=np.r_[np.zeros(n),1.],bounds=(0,None),method="highs")
    if not solved.success:
        raise ValueError(f"Could not find common image and gallery marginals: {solved.message}")
    weights = solved.x[:n]
    a = GalleryDesign(target.groups,weights,target.target_weights)
    b = GalleryDesign(balanced.groups,weights,balanced.target_weights)
    np.testing.assert_allclose(a.marginal(n),b.marginal(n),rtol=0,atol=1e-9)
    return a,b,dict(photos_with_weight=int(np.count_nonzero(weights>1e-10)),
                    effective_targets=float(1/(weights@weights)), total_photos=n,
                    target_marginal_tv=float(.5*np.abs(weights-1/n).sum()),
                    maximum_target_difference=float(np.max(np.abs(a.marginal(n)-b.marginal(n)))))


def standardize_target(design):
    """Keep all targets, using inverse marginal weights as a complementary sensitivity analysis."""
    count = len(design.groups)
    marginal = design.marginal(count)
    joint = design.probabilities[:,None]*design.target_weights / (count*marginal[design.groups])
    mass = joint.sum(axis=1)
    adjusted = GalleryDesign(design.groups,mass,joint/mass[:,None])
    np.testing.assert_allclose(adjusted.marginal(count),1/count,rtol=0,atol=1e-10)
    return adjusted


def full_target_match(similarity, symmetric, width):
    """Keep every target at 1/N in both arms while co-optimizing the shared hard galleries."""
    n=len(similarity)
    distinct=similarity.copy()
    np.fill_diagonal(distinct,-np.inf)
    nearest=np.argsort(-distinct,axis=1,kind="stable")[:,:min(n-1,8)]
    pool={(anchor,tuple(sorted((anchor,*others)))) for anchor,neighbors in enumerate(nearest)
          for others in combinations(neighbors,width-1)}
    for gallery in symmetric.groups:
        pool.update((int(anchor),tuple(gallery)) for anchor in gallery)
    context=sorted(pool)
    anchors=np.asarray([anchor for anchor,_ in context])
    groups=np.asarray([group for _,group in context])
    index=np.arange(len(groups))
    even_anchor=csr_matrix((np.ones(len(groups)),(anchors,index)),shape=(n,len(groups)))
    even_gallery=csr_matrix((np.ones(groups.size),(groups.ravel(),np.repeat(index,width))),shape=(n,len(groups)))
    target=groups==anchors[:,None]
    skills=(similarity[anchors[:,None],groups]*(~target)).sum(axis=1)/(width-1)
    equation=vstack((even_anchor,even_gallery),format="csr")
    required=np.r_[np.full(n,1/n),np.full(n,width/n)]
    optimum=linprog(-skills,A_eq=equation,b_eq=required,bounds=(0,None),method="highs")
    if not optimum.success:
        raise ValueError(f"Full target matching failed: {optimum.message}")
    used=optimum.x>1e-12
    first=GalleryDesign(groups[used],optimum.x[used],target[used])
    second=GalleryDesign(first.groups,first.probabilities,np.full(first.groups.shape,1/width))
    for design in (first,second):
        np.testing.assert_allclose(design.marginal(n),1/n,atol=1e-9,rtol=0)
    return first,second


def shuffled_scores(scores, rows, sim, design, draws):
    group_idx,target = np.nonzero(design.target_weights)
    candidate = design.groups[group_idx]
    mass = design.probabilities[group_idx] * design.target_weights[group_idx,target]
    photo = candidate[np.arange(len(target)),target]
    image = sim[candidate[:,:,None],candidate[:,None,:]].sum(axis=-1)-1
    mean = image.mean(axis=-1,keepdims=True)
    image = ((image-mean)/image.std(axis=-1,keepdims=True).clip(1e-9))[:,None,:]
    truth = target[:,None,None]
    outcomes = []
    for perm in draws:
        donor_rows = rows[perm[photo]]
        logits = scores[donor_rows[...,None],candidate[:,None,:]]
        centered = logits-logits.mean(axis=-1,keepdims=True)
        fused = centered/logits.std(axis=-1,keepdims=True).clip(1e-9)+image
        each = [ranked_metrics(a,np.take_along_axis(a,truth,axis=-1))[0] for a in (logits,fused)]
        outcomes.append([mass @ e.mean(axis=-1) for e in each])
    return np.asarray(outcomes)


def feature_spaces(root, study, official, task, dino, clip):
    if study == "orha":
        base = np.load(root/"orha_dino_base_features_v1/dino_base.npy",allow_pickle=False)
        clip_bank = np.load(clip,allow_pickle=False) if clip else None
    elif task == "official":
        base = dino
        clip_bank = official
    else:
        return {}
    return {name:v for name,v in (("DINO-base",base),("CLIP",clip_bank)) if v is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--study",choices=("things","alljoined","orha"),required=True)
    parser.add_argument("--classical",type=Path)
    parser.add_argument("--recent",type=Path,nargs="+",help="Compatible recent-model score archives")
    parser.add_argument("--orha-clip",type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    start=perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    root=args.results
    with np.load(root/"neurodisc_dreamsim_features_v1/dreamsim_base/gallery.npz",allow_pickle=False) as z:
        dino = z["test"]
    if args.study != "orha":
        from data import visuals
        clip = visuals()["test"]
    else:
        clip = None
    all_rows = []
    cache = {}
    receipts = {}
    split = {"things":things,"alljoined":alljoined,"orha":orha}[args.study]
    for person,seed,task,shot,truth,packet,visual,ids in split(root):
        if shot!="k1" or (task!="official" and not task.startswith("fold-")):
            continue
        if args.study=="things" and args.classical:
            for name,method in CLASSICAL.items():
                packet[name] = archive_scores(args.classical/f"within_{person}",f"{method}_{seed}_sub{person:02}","official_k1",truth)
        if args.study=="things":
            for source in args.recent or ():
                with np.load(source/f"sub-{person:02}_{seed}.npz",allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["truth"],truth)
                    additions={key:z[key] for key in z.files if key!="truth"}
                    if packet.keys() & additions.keys():
                        raise ValueError("Two score archives have the same model name")
                    packet.update(additions)
        features = {"DreamSim":visual}
        features.update({name:v[ids] for name,v in feature_spaces(root,args.study,clip,task,dino,args.orha_clip).items()})
        rows = np.stack([np.flatnonzero(truth==i) for i in range(len(ids))])
        for space,geometry in features.items():
            for width in (4,8):
                key=(task,space,width)
                if key not in cache:
                    sim,policies=build_design(geometry,width)
                    target,balanced=(policies[n] for n in ("Target-Hard","Balanced-Hard"))
                    match_a,match_b,evidence = matched_target_design(target,balanced)
                    audit={"Target-Hard":target,"Balanced-Hard":balanced,"Symmetric-Hard":policies["Symmetric-Hard"],
                           "matched_target":match_a,"matched_balanced":match_b}
                    standardized=standardize_target(balanced)
                    if space=="DreamSim":
                        audit["standardized_balanced"] = standardized
                        audit["fullmatch_target"],audit["fullmatch_balanced"]=full_target_match(sim,policies["Symmetric-Hard"],width)
                    cache[key]=sim,audit
                    gallery_path=args.out/f"{task}_{space}_{width}_galleries.npz"
                    recorded={name+"_"+field:getattr(policy,field) for name,policy in audit.items()
                              for field in ("groups","probabilities","target_weights")}
                    np.savez_compressed(gallery_path,candidate_ids=ids,**recorded)
                    receipts[f"{task}/{space}/{width}"]=dict(**evidence,protocols=describe(sim,audit),
                                                                gallery_file=gallery_path.name,sha256=sha256(gallery_path))
                sim,policies=cache[key]
                audit_models=packet if space=="DreamSim" else {NEAR:packet[NEAR]}
                for name,score in audit_models.items():
                    for policy,design in policies.items():
                        output=score_protocol(score,rows,sim,design,diagnostics=name==NEAR)
                        all_rows.append((person,seed,task,space,width,name,policy,output["EEG"]["top1"]))
                        for diagnose in ("Image-only","NEAR+Center") if name==NEAR else ():
                            all_rows.append((person,seed,task,space,width,diagnose,policy,output[diagnose]["top1"]))
                # Shuffle photo-level query bundles. The mapping is paired across the two protocols.
                # Run this once per person and visual space on the first frozen NEAR seed.
                if seed==20261123:
                    rng=np.random.default_rng(SEED+width)
                    draws=np.stack([rng.permutation(len(ids)) for _ in range(SHUFFLES)])
                    for policy in ("Target-Hard","Balanced-Hard"):
                        x=shuffled_scores(packet[NEAR],rows,sim,policies[policy],draws).mean(axis=0)
                        for name,value in zip(("Shuffled EEG","Shuffled EEG + Center"),x):
                            all_rows.append((person,seed,task,space,width,name,policy,float(value)))
    summary=summarize(all_rows)
    write_json(args.out/"rows.json",all_rows)
    panel=panel_comparison(all_rows)
    write_json(args.out/"results.json",dict(study=args.study, metrics=summary, requested_model_comparison=panel,
                                           target_matching=receipts, shuffles=SHUFFLES, seconds=perf_counter()-start))
    print(f"Completed {args.study}: {len(all_rows)} audit rows",flush=True)


def summarize(rows):
    values=defaultdict(lambda:defaultdict(list))
    for person,seed,task,space,width,model,policy,top in rows:
        values[space,width,model][policy,person].append(top)
    report={}
    for (space,width,model),cells in values.items():
        people=sorted({p for _,p in cells})
        policy={k:np.array([np.mean(cells[k,p]) for p in people]) for k in {k for k,_ in cells}}
        table={k:fixed_interval(v) for k,v in policy.items()}
        for a,b in (("Target-Hard","Balanced-Hard"),("matched_target","matched_balanced"),("fullmatch_target","fullmatch_balanced"),
                    ("Target-Hard","standardized_balanced")):
            if a in policy and b in policy:
                table[a+" minus "+b]=fixed_interval(policy[a]-policy[b])
        report.setdefault(space,{}).setdefault(str(width),{})[model]=table
    for space, widths in report.items():
        for width,models in widths.items():
            real={k:v for k,v in models.items() if k not in {"Image-only","NEAR+Center","Shuffled EEG","Shuffled EEG + Center"}}
            if len(real)>1:
                models["real_model_kendall_tau_b"]={a+" vs "+b:float(kendalltau([v[a]["mean"] for v in real.values()],
                                                                              [v[b]["mean"] for v in real.values()]).statistic)
                                                    for a,b in (("Target-Hard","Balanced-Hard"),("matched_target","matched_balanced"))}
    return report


def panel_comparison(rows):
    conditions=("Target-Hard","Balanced-Hard","matched_target","matched_balanced","standardized_balanced",
                "fullmatch_target","fullmatch_balanced")
    cells=defaultdict(lambda:defaultdict(list))
    for subject,seed,task,space,width,name,policy,value in rows:
        if space=="DreamSim" and name in REQUESTED_PANEL and policy in conditions:
            cells[width,name,policy][subject].append(value)
    output={}
    for width in sorted({w for w,_,_ in cells}):
        names=[n for n in REQUESTED_PANEL if (width,n,conditions[0]) in cells]
        data={}
        for name in names:
            data[name]={c:np.asarray([np.mean(v) for _,v in sorted(cells[width,name,c].items())]) for c in conditions}
        pairs={}
        for first,second in combinations(names,2):
            comparisons={c:fixed_interval(data[first][c]-data[second][c]) for c in conditions}
            pairs[f"{first} vs {second}"]=comparisons
        rankings={c:sorted(names,key=lambda n:-data[n][c].mean()) for c in conditions}
        taus={b:float(kendalltau([data[n][conditions[0]].mean() for n in names],
                                 [data[n][b].mean() for n in names]).statistic) for b in conditions[1:]} if len(names)>1 else {}
        output[str(width)]=dict(models=names, rankings=rankings, paired_top1_differences=pairs, tau_vs_target_hard=taus)
    return output


if __name__=="__main__":
    main()
