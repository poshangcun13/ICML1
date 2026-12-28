"""Train a multi-view temporal decoder using paired EEG repeats and held-photo selection."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gallery_decoder_round1 import (coverage_designs, eval_context, held, metric,
                                    row_standardize, tensor)
from neurodisc_benchmark import fit_visual_pca, write_json
from replay_gallery_coverage import uniform_trial_top1
from run_gallery_protocols import fixed_interval


class TemporalDecoder(nn.Module):
    def __init__(self, channels, dimensions):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(channels, 64, 7, padding=3, bias=False),
                                  nn.BatchNorm1d(64), nn.GELU())
        self.blocks = nn.ModuleList(nn.Sequential(nn.Conv1d(64, 64, 5, padding=2*d, dilation=d,
                                                           groups=4, bias=False),
                                                  nn.BatchNorm1d(64), nn.GELU()) for d in (1, 3, 5))
        self.readout = nn.Sequential(nn.Linear(64*10+channels*10, 384), nn.LayerNorm(384),
                                     nn.GELU(), nn.Dropout(.25))
        self.heads = nn.ModuleList(nn.Linear(384, d) for d in dimensions)

    def forward(self, eeg):
        x = self.stem(eeg)
        for block in self.blocks:
            x = x+block(x)
        mixed = torch.cat((F.adaptive_avg_pool1d(x,10).flatten(1),
                           F.adaptive_avg_pool1d(eeg,10).flatten(1)), dim=1)
        features = self.readout(mixed)
        return [F.normalize(head(features)) for head in self.heads]


def alignment(a, b):
    score = 20*(a @ b.T)
    truth = torch.arange(len(a),device=a.device)
    return (F.cross_entropy(score,truth)+F.cross_entropy(score.T,truth))/2


@torch.inference_mode()
def predictions(model, eeg, images):
    model.eval()
    tensors = [model(batch) for batch in eeg.split(256)]
    return [row_standardize((torch.cat([z[i] for z in tensors]) @ picture.T).cpu().numpy())
            for i,picture in enumerate(images)]


def scoring_rows(scores, labels, compatible):
    result = {}
    for k,(rows, options) in compatible.items():
        uniform=uniform_trial_top1(scores,labels,k).mean()
        for name, option in options.items():
            result[k,name]=metric(scores,rows,labels,k,option,uniform)
    result[0,"Full"]=float((scores.argmax(1)==labels).mean())
    return result


def train(fit,val,test,images,contexts,labels,epochs,seed):
    torch.manual_seed(seed)
    rng=torch.Generator(device="cuda").manual_seed(seed)
    vectors = {part:[] for part in ("fit","val","test")}
    for space in images.values():
        projected,*_=fit_visual_pca(space, min(128,len(fit)-1))
        for key in vectors:
            vectors[key].append(F.normalize(tensor(projected[key])))
    model=TemporalDecoder(fit.shape[2],[z.shape[1] for z in vectors["fit"]]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0001)
    best={}
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(fit),device="cuda",generator=rng).split(128):
            if len(idx)<2:
                continue
            shots=torch.randint(fit.shape[1],(2,len(idx)),device="cuda",generator=rng)
            parts=fit[idx,shots].flatten(0,1)
            mask=(torch.rand(len(parts),parts.shape[1],1,device="cuda",generator=rng)>.07)
            outputs=model(parts*mask)
            terms=[]
            for pred,image in zip(outputs,vectors["fit"]):
                first,second=pred.chunk(2)
                terms.append((alignment(first,image[idx])+alignment(second,image[idx]))/2
                             +.15*(1-(first*second).sum(-1)).mean())
            loss=torch.stack(terms).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        scheduler.step()
        if (epoch+1)%3 and epoch+1!=epochs:
            continue
        pv=predictions(model,val,vectors["val"])
        test_pred=None
        for alpha in (.25,.50,.75):
            scores=(1-alpha)*pv[0]+alpha*pv[1]
            points=scoring_rows(scores,labels,contexts)
            for key,top in points.items():
                if key in best and top<=best[key][0]:
                    continue
                if test_pred is None:
                    test_pred=predictions(model,test,vectors["test"])
                best[key]=(top,epoch+1,alpha,(1-alpha)*test_pred[0]+alpha*test_pred[1])
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--study",choices=("things","alljoined"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=24)
    parser.add_argument("--seed",type=int,default=20261126)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    begin=perf_counter()
    official=coverage_designs(args.results,args.study)
    rows=[]
    test_context={}
    for person, task, fit, val, (test, truth), images, ids in held(args.results,args.study,None):
        keep=np.linspace(0,len(val)-1,min(64,len(val)),dtype=int)
        vd=images["dreamsim"]["val"][keep]
        labels=np.repeat(np.arange(len(keep)),val.shape[1])
        v=val[keep].flatten(0,1)
        contexts={k:eval_context(vd, labels,k) for k in (4,8)}
        images={key:{**space,"val":space["val"][keep]} for key,space in images.items()}
        trained=train(fit,v,test,images,contexts,labels,args.epochs,args.seed)
        for (k,protocol),(validation,epoch,alpha,prediction) in trained.items():
            if k:
                check,design,mass=official[task,k]
                np.testing.assert_array_equal(check,ids)
                if k not in test_context:
                    test_context[k]=eval_context(images["dreamsim"]["test"],truth,k,(design,mass))
                index, options=test_context[k]
                score=metric(prediction,index,truth,k,options[protocol])
            else:
                score=float((prediction.argmax(1)==truth).mean())
            rows.append(dict(person=person,k=k,protocol=protocol,validation=validation,
                             epoch=epoch,alpha=alpha,top1=score))
        print(args.study,person,round(perf_counter()-begin,1),flush=True)
    groups=defaultdict(list)
    for row in rows:
        groups[f"{row['k']}/{row['protocol']}"].append(row["top1"])
    write_json(args.out/"results.json",dict(study=args.study,seed=args.seed,rows=rows,
               summary={key:fixed_interval(vals) for key, vals in groups.items()},seconds=perf_counter()-begin))


if __name__=="__main__":
    main()
