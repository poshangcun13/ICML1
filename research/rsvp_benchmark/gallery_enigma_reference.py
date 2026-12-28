"""Replay the pinned ENIGMA image encoder branch on the matched gallery split."""

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from frontier_features import ASSETS
from gallery_decoupled_retrieval import coverage_designs, eval_context, scoring_rows, streams
from native_atm import Rearrange
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import SEEDS, fixed_interval


COMMIT = "460af4b6a0ca6eee11aeaf35c5431e8e3d55c11a"
SOURCE = ASSETS/"author_ENIGMA_460af4b/models.py"
DIGEST = "06776274c41a3ff39a91ca9ae9b07cc23ebe71d8cbbc40b1703b5d3339f1891e"


@lru_cache(maxsize=1)
def author_model():
    if sha256(SOURCE) != DIGEST:
        raise ValueError("Pinned ENIGMA source file was modified")
    allowed = {"Spatio_Temporal_CNN", "ResidualAdd", "MLP_Projector", "ENIGMA"}
    classes = [node for node in ast.parse(SOURCE.read_text(encoding="utf8")).body
               if isinstance(node, ast.ClassDef) and node.name in allowed]
    if {x.name for x in classes} != allowed:
        raise ValueError("Upstream encoder classes absent")
    env = dict(torch=torch, nn=nn, np=np, Rearrange=Rearrange)
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(SOURCE), "exec"), env)
    return env["ENIGMA"]


@torch.inference_mode()
def predict(model, eeg, picture):
    model.eval()
    images = F.normalize(picture)
    embedding = torch.cat([model(x, ["s"]*len(x)) for x in eeg.split(256)])
    return (F.normalize(embedding.float()) @ images.T).cpu().numpy()


def train(args, fit, val, pictures, seed, log, info):
    torch.manual_seed(seed)
    channels, samples = fit.shape[2:]
    encoded_time = (samples - 5 + 1 - 17)//5 + 1
    model = author_model()(channels, samples, ["s"], hidden_dim=encoded_time*4,
                           embed_dim=pictures["fit"].shape[1], retrieval_only=True).cuda()
    batches = [x for x in torch.arange(len(fit)).split(args.batch_size) if len(x)>1]
    if sum(map(len,batches)) != len(fit):
        raise ValueError("Adjust the paired benchmark batch size to avoid a singleton")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.0003, epochs=args.epochs,
        steps_per_epoch=len(batches), pct_start=.1, final_div_factor=1000.)
    take = np.linspace(0,len(val)-1,min(128,len(val)),dtype=int)
    valid = val[take].flatten(0,1)
    labels = np.repeat(np.arange(len(take)), val.shape[1])
    best, state = -1., None
    for epoch in range(1,args.epochs+1):
        model.train()
        for idx in torch.randperm(len(fit), device=fit.device).split(args.batch_size):
            trial = torch.randint(fit.shape[1], (len(idx),), device=fit.device)
            eeg, visual = fit[idx,trial], pictures["fit"][idx]
            embedding = model(eeg, ["s"]*len(idx))
            embedding = embedding.float()
            scores = model.logit_scale*(embedding @ F.normalize(visual).T)
            y = torch.arange(len(idx),device=fit.device)
            loss = F.mse_loss(embedding, visual) + .25*(F.cross_entropy(scores,y)+F.cross_entropy(scores.T,y))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
        scored = predict(model, valid, pictures["val"][take])
        truth = scored[np.arange(len(labels)), labels, None]
        metric = float(np.mean(1 / (1+(scored>truth).sum(1))))
        log.write(json.dumps(dict(**info, epoch=epoch, seed=seed, validation_mrr=metric),allow_nan=False)+"\n")
        if metric > best:
            best, state = metric, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--study",choices=("things","alljoined","orha"),required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--epochs",type=int,default=36)
    args=parser.parse_args()
    args.backbone="enigma-reference"
    args.batch_size=16 if args.study=="orha" else 256
    args.out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    rows=[]
    contexts={}
    design=coverage_designs(args.results,args.study)
    with (args.out/"training.jsonl").open("x",encoding="utf8",buffering=1) as log:
        for person,task,fit,val,(test,truth),picture,vision,ids in streams(args):
            pictures={k:torch.as_tensor(picture[k],device=fit.device,dtype=torch.float32) for k in ("fit","val","test")}
            if task not in contexts:
                contexts[task]={}
                for k in (4,8):
                    check,gallery,mass=design[task,k]
                    np.testing.assert_array_equal(ids,check)
                    contexts[task][k]=eval_context(vision["test"],truth,k,(gallery,mass))
            for seed in SEEDS:
                model,mrr=train(args,fit,val,pictures,seed,log,dict(person=person,task=task))
                torch.save(model.state_dict(), args.out/f"{person}_{task}_{seed}.pt")
                scores=predict(model,test,pictures["test"])
                rows.extend(dict(person=person,task=task,seed=seed,k=k,protocol=name,top1=value)
                            for (k,name),value in scoring_rows(scores,truth,contexts[task]).items())
            print(args.study,person,task,f"{perf_counter()-start:.1f}s",flush=True)
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        groups[f"{row['k']}/{row['protocol']}"][row['person']].append(row['top1'])
    write_json(args.out/"results.json",dict(study=args.study,revision=COMMIT,source_sha256=DIGEST,epochs=args.epochs,
          rows=rows,summary={k:fixed_interval([np.mean(v) for v in ps.values()]) for k,ps in groups.items()},
          budget="Matched 17-channel image-only adaptation; author EEG layers, MSE and image contrastive loss",
          seconds=perf_counter()-start))


if __name__=="__main__":
    main()
