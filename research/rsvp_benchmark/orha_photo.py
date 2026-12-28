"""Held-photo ORHA retrieval and age-group comparison of the NeuroDisc branch."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from alljoined_photo import train_person
from neurodisc_benchmark import (evaluate_scores, fit_standardizer, fit_visual_pca, neural_predictor,
                                 repetition_views, sha256, standardize, write_json)
from neurodisc_benchmark_verify import cluster_intervals, verify_group
from neurodisc_dreamsim import load_cls_model
from neurodisc_evidence import ALPHAS, WINDOWS, Evidence, Plan, score_plans, score_views, validation_scores

SEED = 20261130
MODEL_SEEDS = (20261123, 20261124)
WIDTH = 24
EPOCHS = 24


def fold_design(seed=SEED):
    rng = np.random.default_rng(seed)
    table = np.arange(64).reshape(4,16)
    assigned = np.stack([rng.permutation(row).reshape(4,4) for row in table])
    return [{k: np.sort(assigned[:, offsets], axis=-1).reshape(-1)
             for k, offsets in (("fit", [(f+2)%4,(f+3)%4]), ("val", [(f+1)%4]), ("fine",[f]))}
            for f in range(4)]


@torch.inference_mode()
def image_features(source, assets, out):
    receipt = json.loads(source.with_name("manifest.json").read_text(encoding="utf-8"))
    if sha256(source)!=receipt["sha256"] or receipt["sha256"]!=receipt["osf_sha256"]:
        raise ValueError("Stimulus archive does not match the OSF checksum")
    adapter = assets/"dreamsim_official"/"dino_vitb16_single_lora"
    backbone = assets/"dino_vitbase16_pretrain.pth"
    model, prep = load_cls_model(backbone, adapter)
    with ZipFile(source) as z:
        names = {int(Path(name).stem): name for name in z.namelist() if name.endswith(".jpg")}
        if set(names)!=set(range(1,65)):
            raise ValueError("The official files do not map uniquely to S1–64")
        images = [z.read(names[i]) for i in range(1,65)]
    raw_checksums = [hashlib.sha256(x).hexdigest() for x in images]
    if len(set(raw_checksums))!=64:
        raise ValueError("Photo catalog contains exact duplicates")
    feature = []
    for batch in (images[:32],images[32:]):
        processed = []
        for image in batch:
            with Image.open(BytesIO(image)) as frame:
                processed.append(prep(frame))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vectors = model.embed(torch.cat(processed).cuda())
        feature.append(F.normalize(vectors.float(), dim=1).cpu().numpy())
    result = np.concatenate(feature)
    np.save(out/"dreamsim.npy", result)
    write_json(out/"vision.json",dict(stimulus_sha256=receipt["sha256"], image_sha256=raw_checksums,
              features_sha256=sha256(out/"dreamsim.npy"), weights_sha256={p.name:sha256(p) for p in
              (backbone,adapter/"adapter_config.json",adapter/"adapter_model.safetensors")}))
    return result


def epoch_split(raw, ids, part):
    if part=="fit":
        # One deterministic repetition per run, so both halves have independent runs.
        return raw[ids[:,None], np.arange(4)[None,:], (ids[:,None]+np.arange(4))%4]
    runs = slice(4,6) if part=="val" else slice(6,8)
    return raw[ids,runs,:2].reshape(len(ids),4,17,100)


def fold_plans():
    plain, full = score_plans(True)
    # Use the validated inverse branch, and a compact predeclared weight grid.
    pick = [p for p in full if p.pair_direction=="inverse" and p.pair_weight in (.0625,.25,.5)
            and p.ridge_weight in (0.,.5,1.) and p.encoding_weight in (0.,.25,.5)]
    return {"ensemble":plain,"neurodisc":pick}


def model_evidence(fit, pictures, seed, plans=None):
    windows = list(WINDOWS) if plans is None else sorted({x.window for x in plans.values()})
    alphas = ALPHAS if plans is None else sorted({x.alpha for x in plans.values()})
    count = len(fit)//8 * 28
    weights = {name: torch.ones(count,device="cuda") for name in windows}
    return Evidence(fit,pictures["fit"],windows,weights,alphas,seed,("inverse",),group_size=8)


def run_fold(args, prepared, people, seeds, split, picture, number, scorebook):
    grade = defaultdict(list)
    grid = fold_plans()
    stored = {}
    stage = args.out/f"fold-{number}"
    stage.mkdir()
    settings = SimpleNamespace(epochs=2 if args.smoke else EPOCHS,batch_size=16)
    for person in people:
        with np.load(args.data/f"{person}.npz",allow_pickle=False) as f:
            fit, val = (epoch_split(f["eeg"],split[k],k) for k in ("fit","val"))
        center,scale=fit_standardizer(fit)
        fit,val=standardize(fit,center,scale),standardize(val,center,scale)
        evidence = model_evidence(fit,picture,SEED+int(person[4:])+number)
        models=[]
        for seed in seeds:
            with (stage/f"{person}_{seed}_training.jsonl").open("x",encoding="utf-8") as log:
                predict,query,gallery,_,_=train_person(fit,val,picture,seed,settings,log,training_counts=(1,2,4))
            scores=validation_scores(evidence,val,picture["val"],predict,grid["ensemble"],grid["neurodisc"])
            for name,value in scores.items():
                grade[name].append(value)
            models.append((seed,query.cpu(),gallery.cpu()))
        stored[person]=(center,scale,models)
    choice, objective = {}, {}
    for name, candidates in grid.items():
        averages=np.mean(grade[name],axis=0)
        i=int(averages.argmax())
        choice[name]=candidates[i]
        objective[name]=dict(plan=asdict(candidates[i]),validation=float(averages[i]),
                             grid=[asdict(p) for p in candidates], values=averages.tolist())
    lock=stage/"validation.json"
    write_json(lock,objective)
    (stage/"validation_sha256.txt").write_text(sha256(lock),encoding="utf-8")
    print(f"ORHA fold {number}: trained and locked on all {len(people)} participants' validation images",flush=True)
    rows=[]
    for person, (center, scale, models) in stored.items():
        with np.load(args.data/f"{person}.npz",allow_pickle=False) as f:
            fit,fine=[standardize(epoch_split(f["eeg"],split[h],h),center,scale) for h in ("fit","fine")]
        evidence=model_evidence(fit,picture,SEED+int(person[4:])+number,choice)
        for seed,query,gallery in models:
            predict=neural_predictor(query.cuda(),gallery.cuda(),settings.batch_size,True)
            outputs={}
            full_scores={}
            for shots,(x,labels) in repetition_views(fine).items():
                near=torch.from_numpy(predict(x,picture["fine"])).cuda()
                branches=evidence.scores(x,picture["fine"])
                scores=score_views(near,branches,choice)
                for method,matrix in scores.items():
                    if method=="pair_equal":
                        continue
                    array=matrix.cpu().numpy()
                    if args.save_scores:
                        full_scores[f"{shots}_{method}"] = array
                    stats,ranks=evaluate_scores(array,labels,"fine")
                    ledger=f"fine_{shots}"
                    receipt={f"{ledger}_{key}":value for key,value in ranks.items()}
                    receipt[f"{ledger}_truth"]=labels
                    records=[dict(task=task,shots=shots,n=len(labels),**value) for task,value in stats.items()]
                    verify_group(receipt,{ledger:array},records)
                    for record in records:
                        task=record["task"]
                        rk=ranks["fine" if task=="fine" else "rank"]
                        wins=np.bincount(labels,weights=rk==1)/np.bincount(labels)
                        scorebook[task,shots,method][person].append((split["fine"],wins))
                        rows.append(dict(person=person,group=prepared["subjects"][person]["group"],
                                         fold=number,seed=seed,method=method,**record))
                        outputs[f"{task}_{shots}_{method}"]=rk.astype(np.uint8)
                outputs[f"{shots}_true_photo"]=split["fine"][labels]
                if args.save_scores:
                    full_scores[f"{shots}_truth"] = labels
            np.savez_compressed(stage/f"{person}_{seed}_ranks.npz",**outputs)
            if args.save_scores:
                np.savez_compressed(stage/f"{person}_{seed}_scores.npz",candidates=split["fine"],**full_scores)
            query.cpu()
            gallery.cpu()
    print(f"Verified held photograph predictions for ORHA fold {number}",flush=True)
    return rows


def age_effect(values, labels, rng):
    n = values.shape[1]
    first, second = (values[labels==group] for group in ("Y","O"))
    pic = rng.multinomial(n,np.full(n,1/n),size=20000)/n
    bootstrap = []
    for group in (first,second):
        size=len(group)
        p = rng.multinomial(size,np.full(size,1/size),size=len(pic))/size
        bootstrap.append(((p@group)*pic).sum(1))
    return dict(younger_minus_older=float(first.mean()-second.mean()),
                ci95=np.quantile(bootstrap[0]-bootstrap[1],[.025,.975]).tolist())


def summarize(scorebook, groups):
    rng=np.random.default_rng(SEED)
    aggregate={}
    people=list(groups)
    labels=np.asarray(list(groups.values()))
    for task,shots in sorted({k[:2] for k in scorebook}):
        data={}
        for (a,b,method),src in scorebook.items():
            if (a,b)!=(task,shots):
                continue
            values=[]
            for person in people:
                pairs=src[person]
                identities=np.concatenate([i for i,_ in pairs])
                counts=np.bincount(identities,minlength=64)
                if len({i for i in counts if i})!=1:
                    raise ValueError("Irregular repeated coverage of held stimulus IDs")
                total=np.bincount(identities,weights=np.concatenate([v for _,v in pairs]),minlength=64)
                values.append(total[counts>0]/counts[counts>0])
            data[method]=np.stack(values)
        for base in ("near","ensemble","no_pair","pair_shuffled"):
            data["neurodisc_minus_"+base]=data["neurodisc"]-data[base]
        summary = {"all": cluster_intervals(data,rng,20000)}
        if set(labels)=={"Y","O"}:
            for group,title in (("Y","younger"),("O","older")):
                summary[title]=cluster_intervals({k:x[labels==group] for k,x in data.items()},rng,20000)
            summary["age_interaction"]=age_effect(data["neurodisc_minus_ensemble"],labels,rng)
        aggregate[f"{task}/{shots}"]=summary
    return aggregate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("data","stimuli","assets","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--save-scores",action="store_true",help="Save verified per-query scores for gallery audits")
    args=parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    prepared=json.loads((args.data/"prepared.json").read_text(encoding="utf-8"))
    people=list(prepared["subjects"])
    for person in people:
        if sha256(args.data/f"{person}.npz")!=prepared["subjects"][person]["sha256"]:
            raise ValueError(f"EEG evidence checksum changed for {person}")
    seeds=MODEL_SEEDS
    design=fold_design()
    if args.smoke:
        people=people[:1]
        seeds=seeds[:1]
        design=design[:1]
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/"design.json",dict(image_seed=SEED,model_seeds=seeds,subjects=people,
              groups={p:prepared["subjects"][p]["group"] for p in people},excluded=prepared["excluded"],
              splits=[{h:v.tolist() for h,v in fold.items()} for fold in design], fit_runs=[1,2,3,4],
              validation_runs=[5,6], test_runs=[7,8], epochs=2 if args.smoke else EPOCHS,
              device=torch.cuda.get_device_name(), prepared_sha256=sha256(args.data/"prepared.json")))
    features=image_features(args.stimuli,args.assets,args.out)
    rows=[]
    paired=defaultdict(lambda:defaultdict(list))
    start=perf_counter()
    for fold, split in enumerate(design,1):
        proj,_,_=fit_visual_pca({k:features[ids] for k,ids in split.items()},WIDTH)
        pictures={k:torch.from_numpy(v).cuda() for k,v in proj.items()}
        rows.extend(run_fold(args,prepared,people,seeds,split,pictures,fold,paired))
    write_json(args.out/"test_rows.json",rows)
    final=summarize(paired,{person:prepared["subjects"][person]["group"] for person in people})
    write_json(args.out/"verified.json",dict(settings=final,verified_rows=len(rows),seconds=perf_counter()-start))
    print(f"Verified {len(rows)} ORHA metrics",flush=True)


if __name__=="__main__":
    main()
