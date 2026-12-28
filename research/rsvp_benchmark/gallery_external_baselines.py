"""Run the same eight retrieval architectures on Alljoined and ORHA held EEG."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.stats import kendalltau
import torch

from data import visuals
from gallery_causal_audit import CLASSICAL, REQUESTED_PANEL, full_target_match
from gallery_neurobridge import VIEWS
from gallery_protocols import build_design, describe, evaluate_packet, ranked_metrics
from gallery_recent_baselines import NAMES, train
from neurodisc_benchmark import fit_standardizer, fit_visual_pca, repetition_views, sha256, standardize, train_network, write_json
from orha_photo import epoch_split
from run_gallery_protocols import SEEDS, fixed_interval, summarize


METHODS={**NAMES,"vieeg_rn50":"ViEEG + RN50",**{value:key for key,value in CLASSICAL.items()}}
PARTS=("fit","val","test")


def archive(path):
    with np.load(path,allow_pickle=False) as loaded:
        return {key:loaded[key] for key in loaded.files}


def select(bank, ids, keys):
    return {key:{part:bank[key][indices] for part,indices in ids.items()} for key in keys}


def feature_banks(args):
    views=archive(args.views)
    root=args.results
    if args.study=="orha":
        np.testing.assert_array_equal(views["photo_ids"],np.arange(64))
        views["dreamsim"]=np.load(root/"orha_photo_gallery_replay_v1/dreamsim.npy",allow_pickle=False)
        views["dino"]=np.load(root/"orha_dino_base_features_v1/dino_base.npy",allow_pickle=False)
        return views,None,None
    raw=archive(root/"alljoined_photo_data_v2/features.npz")
    np.testing.assert_array_equal(views["train_ids"],raw["train_ids"])
    indices=views["train_ids"]
    np.testing.assert_array_equal(views["test_ids"],np.arange(200))
    with np.load(root/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz",allow_pickle=False) as source:
        shared=source["test"]
    with np.load(root/"neurodisc_dreamsim_features_v1/dreamsim_base/gallery.npz",allow_pickle=False) as source:
        dino=source["test"]
    clip=visuals()
    train={k.removeprefix("train_"):v for k,v in views.items() if k.startswith("train_")}
    test={k.removeprefix("test_"):v for k,v in views.items() if k.startswith("test_")}
    train.update(dreamsim=raw["train"],clip_h14=clip["train"][indices])
    test.update(dreamsim=shared,dino=dino,clip_h14=clip["test"])
    return train,test,indices


def cohorts(args):
    train_bank,test_bank,image_ids=feature_banks(args)
    if args.study=="alljoined":
        data=args.results/"alljoined_photo_data_v2"
        keys=("dreamsim","clip_h14","vieeg","blur_0","blur_1","blur_2",*VIEWS)
        for person in range(1,11):
            if args.limit is not None and person>args.limit:
                break
            with np.load(data/f"sub-{person:02}_epochs.npz",allow_pickle=False) as z:
                ids={k:z[k+"_ids"] for k in ("fit","val")}
                indices={k:np.searchsorted(image_ids,v) for k,v in ids.items()}
                for k,i in indices.items():
                    np.testing.assert_array_equal(image_ids[i],ids[k])
                np.testing.assert_array_equal(z["official_ids"],test_bank["ids"])
                eeg={k:z[k] for k in ("fit","val")}
                eeg["test"]=z["official"]
            features=select(train_bank,indices,keys)
            for k in keys:
                features[k]["test"]=test_bank[k]
            geometry={"DreamSim":test_bank["dreamsim"],"DINO-base":test_bank["dino"],"CLIP":test_bank["clip_h14"]}
            yield person,"official",eeg,features,geometry,test_bank["ids"]
        return
    baseline=args.results/"orha_photo_gallery_replay_v1"
    design=json.loads((baseline/"design.json").read_text(encoding="utf-8"))
    prepared=args.results/"orha_photo_data_v4"
    provenance=json.loads((prepared/"prepared.json").read_text(encoding="utf-8"))["subjects"]
    people=design["subjects"] if args.limit is None else design["subjects"][:args.limit]
    for person in people:
        file=prepared/f"{person}.npz"
        if sha256(file)!=provenance[person]["sha256"]:
            raise ValueError(f"ORHA epoch digest mismatch for {person}")
        with np.load(file,allow_pickle=False) as participant:
            signal=participant["eeg"]
        for fold,record in enumerate(design["splits"],1):
            ids={k:np.asarray(record[k if k!="test" else "fine"]) for k in PARTS}
            if len(set(np.concatenate(list(ids.values()))))!=64:
                raise ValueError("ORHA target images must be disjoint from fit and validation")
            eeg={k:epoch_split(signal,ids[k],k if k!="test" else "fine") for k in PARTS}
            keys=("dreamsim","clip","vieeg","blur_0","blur_1","blur_2",*VIEWS)
            features=select(train_bank,ids,keys)
            geometry={"DreamSim":train_bank["dreamsim"][ids["test"]],"DINO-base":train_bank["dino"][ids["test"]],
                      "CLIP":train_bank["clip"][ids["test"]]}
            yield person,f"fold-{fold}",eeg,features,geometry,ids["test"]


def training_features(features,study):
    clip=features["clip_h14" if study=="alljoined" else "clip"]
    classic,*_=fit_visual_pca(clip,128 if study=="alljoined" else 24)
    family={"alignvis":features["dreamsim"],"avde":clip,"vieeg_rn50":features["vieeg"],
            "ubp":{**features["blur_1"],"variants":np.stack([features[f"blur_{k}"]["fit"] for k in range(3)],axis=1)},
            "neurobridge":{part:np.stack([features[v][part] for v in VIEWS]).mean(axis=0) for part in PARTS}}
    classic={part:torch.as_tensor(x,dtype=torch.float32,device="cuda") for part,x in classic.items()}
    return {**{k:{part:torch.as_tensor(x,dtype=torch.float32,device="cuda") for part,x in value.items()}
              for k,value in family.items()},**{k:classic for k in CLASSICAL.values()}}


def evaluate_model(args,method,seed,fit,val,views,features,trace):
    batch_size=16 if args.study=="orha" else (128 if method=="avde" else 256)
    if method in (*CLASSICAL.values(),"vieeg_rn50"):
        config=dict(epochs=args.epochs,batch_size=batch_size)
        predictor,info,_=train_network(method,fit,val,repetition_views(val),features,seed,config,
                                       lambda row: trace.write(json.dumps(row)+"\n"))
    else:
        options=SimpleNamespace(method=method,batch_size=batch_size,epochs=args.epochs)
        predictor,_,info=train(options,fit,val,features,seed,trace)
    result={shot:predictor(query,features["test"]) for shot,(query,_) in views.items()}
    return result,info


def summarize_ranks(rows):
    cells=defaultdict(lambda:defaultdict(list))
    for person,seed,task,shot,width,protocol,model,metrics in rows:
        if protocol in ("Target-Hard","Balanced-Hard"):
            cells[shot,width,protocol,model][person].append(metrics["top1"])
    report={}
    for shot,width in sorted({k[:2] for k in cells}):
        schemes=("Target-Hard","Balanced-Hard")
        data={scheme:{model:np.asarray([np.mean(v) for _,v in sorted(cells[shot,width,scheme,model].items())])
                      for model in REQUESTED_PANEL if (shot,width,scheme,model) in cells} for scheme in schemes}
        order={scheme:sorted(values,key=lambda k:-values[k].mean()) for scheme,values in data.items()}
        shared=sorted(set.intersection(*(set(v) for v in data.values())))
        if len(shared)<2:
            continue
        tau=float(kendalltau(*[[data[scheme][m].mean() for m in shared] for scheme in schemes]).statistic)
        deltas={m:fixed_interval(data["Target-Hard"][m]-data["Balanced-Hard"][m]) for m in shared}
        inversions=[]
        for i,a in enumerate(shared):
            for b in shared[i+1:]:
                pair={scheme:fixed_interval(data[scheme][a]-data[scheme][b]) for scheme in schemes}
                if pair[schemes[0]]["mean"]*pair[schemes[1]]["mean"]<0:
                    lo,hi=(pair[s]["ci95"] for s in schemes)
                    inversions.append(dict(model_a=a,model_b=b,differences=pair,
                                           supported=(lo[0]>0 and hi[1]<0) or (lo[1]<0 and hi[0]>0)))
        report.setdefault(shot,{})[str(width)]=dict(ranks=order,kendall_tau_b=tau,differences=deltas,inversions=inversions)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--study",choices=("alljoined","orha"),required=True)
    parser.add_argument("--views",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--methods",choices=METHODS,nargs="+",default=list(METHODS))
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    args.out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    registries={}
    fold_pictures={}
    results=defaultdict(list)
    with (args.out/"training.jsonl").open("x",encoding="utf-8") as trace, (args.out/"fits.jsonl").open("x",encoding="utf-8") as fits:
        for person,task,eeg,features,geometry,ids in cohorts(args):
            mu,scale=fit_standardizer(eeg["fit"])
            fit,val,test=(standardize(eeg[k],mu,scale) for k in PARTS)
            views=repetition_views(test)
            if args.study=="orha":
                if task not in fold_pictures:
                    fold_pictures[task]=training_features(features,args.study)
                pictures=fold_pictures[task]
            else:
                pictures=training_features(features,args.study)
            for space,visual in geometry.items():
                for width in (4,8):
                    key=task,space,width
                    if key not in registries:
                        sim,galleries=build_design(visual,width)
                        if space=="DreamSim":
                            galleries["matched Target-Hard"],galleries["matched Balanced-Hard"]=full_target_match(sim,galleries["Symmetric-Hard"],width)
                        registries[key]=ids.copy(),sim,galleries
                    np.testing.assert_array_equal(registries[key][0],ids)
            for seed in args.seeds:
                scores={shot:{} for shot in views}
                for method in args.methods:
                    before=perf_counter()
                    trace.write(json.dumps(dict(subject=person,task=task,seed=seed,method=method))+"\n")
                    estimates,info=evaluate_model(args,method,seed,fit,val,views,pictures[method],trace)
                    fits.write(json.dumps(dict(subject=person,task=task,seed=seed,method=method,
                                               seconds=perf_counter()-before,**info))+"\n")
                    for shot,matrix in estimates.items():
                        scores[shot][METHODS[method]]=matrix
                out={"candidate_ids":ids}
                for shot,(_,truth) in views.items():
                    out[shot+"_truth"]=truth
                    matrices=scores[shot]
                    out.update({f"{shot}_{m}":a for m,a in matrices.items()})
                    for space in geometry:
                        for width in (4,8):
                            _,sim,galleries=registries[task,space,width]
                            for name,values in evaluate_packet(matrices,truth,sim,galleries).items():
                                for protocol,metrics in values.items():
                                    results[space].append((person,seed,task,shot,width,protocol,name,metrics))
                    for name,matrix in matrices.items():
                        top,mrr=ranked_metrics(matrix,matrix[np.arange(len(truth)),truth,None])
                        results["DreamSim"].append((person,seed,task,shot,len(ids),"Full",name,
                                                     dict(top1=float(top.mean()),mrr=float(mrr.mean()))))
                np.savez_compressed(args.out/f"{person}_{task}_{seed}_scores.npz",**out)
            fits.flush()
            print(f"{args.study} {person} {task}: {len(args.methods)} configurations, {len(args.seeds)} seeds",flush=True)
    gallery={f"{task}/{space}/{width}":describe(sim,policies) for (task,space,width),(_,sim,policies) in registries.items()}
    write_json(args.out/"rows.json",results)
    write_json(args.out/"results.json",dict(study=args.study,epochs=args.epochs,seeds=list(args.seeds),methods=args.methods,
               seconds=perf_counter()-start,geometry=gallery,metrics={space:summarize(rows) for space,rows in results.items()},
               rankings={space:summarize_ranks(rows) for space,rows in results.items()}))


if __name__=="__main__":
    main()
