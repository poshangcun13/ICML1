"""Select a neural/direct/inverse mixture from held-photo EEG instead of test ranks."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from gallery_decoder_round1 import (archive, bank_scores, coverage_designs, eval_context,
                                    held_things, metric, row_standardize)
from gallery_decoder_round2 import scoring_rows
from gallery_external_baselines import cohorts
from gallery_recent_baselines import image_scores, make_model, source_images, train
from neurodisc_benchmark import (fit_standardizer, repetition_views, standardize,
                                 train_network, write_json)
from run_gallery_protocols import SEEDS, fixed_interval


def things_predictors(root):
    design=archive(root/"neurodisc_benchmark_data_v1/design.npz")
    weights=(("neurobridge",root/"gallery_recent_neurobridge_v2"),
             ("alignvis",root/"gallery_recent_alignvis_v1"))
    pictures={m:source_images(SimpleNamespace(method=m,results=root,
                        views=root/"gallery_rn50_neurobridge_views_v1/views.npz"),design) for m,_ in weights}
    for person,task,fit,val,(test,truth),images,ids in held_things(root,None):
        keep=np.linspace(0,len(val)-1, min(128,len(val)),dtype=int)
        validation=val[keep].flatten(0,1)
        members=[]
        for method,folder in weights:
            picture=pictures[method]
            scores=[]
            for seed in SEEDS:
                model=make_model(method,*fit.shape[2:],picture["fit"].shape[-1]).cuda().eval()
                model.load_state_dict(torch.load(folder/f"sub-{int(person):02}_{seed}.pt",
                                                map_location="cpu",weights_only=True))
                scores.append((image_scores(model,method,validation,picture["val"][keep],256),
                               image_scores(model,method,test,picture["official"],256)))
            members.append(tuple(np.mean([row[i] for row in scores],axis=0) for i in (0,1)))
        yield person,task,fit,val,keep,test,truth,images,ids,members


def alljoined_predictors(root, trace):
    args=SimpleNamespace(results=root,study="alljoined",limit=None,
                         views=root/"gallery_external_views_alljoined_v2/views.npz")
    for person,task,eeg,image,_,ids in cohorts(args):
        mu,sd=fit_standardizer(eeg["fit"])
        fit,val,test=[standardize(eeg[k],mu,sd) for k in ("fit","val","test")]
        test,truth=repetition_views(test)["k1"]
        keep=np.linspace(0,len(val)-1,min(128,len(val)),dtype=int)
        validation=val[keep].flatten(0,1)
        experts=[]
        for method,key in (("vieeg_rn50","vieeg"),("alignvis","dreamsim")):
            features={k:torch.as_tensor(v,dtype=torch.float32,device="cuda") for k,v in image[key].items()}
            scores=[]
            for seed in SEEDS:
                if method=="vieeg_rn50":
                    pred,_,_=train_network(method,fit,val,repetition_views(val),features,seed,
                                          dict(epochs=12,batch_size=256),lambda _:None)
                else:
                    pred,_,_=train(SimpleNamespace(method=method,epochs=12,batch_size=256),
                                  fit,val,features,seed,trace)
                scores.append((pred(validation,features["val"][keep]),pred(test,features["test"])))
            experts.append(tuple(np.mean([row[i] for row in scores],axis=0) for i in (0,1)))
        yield str(person),task,fit,val,keep,test,truth,{"dreamsim":image["dreamsim"],"clip":image["clip_h14"]},ids,experts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--study",choices=("things","alljoined"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    begin=perf_counter()
    official=coverage_designs(args.results,args.study)
    contexts={}
    rows=[]
    with (args.out/"train.jsonl").open("x",encoding="utf-8") as trace:
        stream=things_predictors(args.results) if args.study=="things" else alljoined_predictors(args.results,trace)
        for person,task,fit,val,keep,test,truth,images,ids,experts in stream:
            val_labels=np.repeat(np.arange(len(keep)),val.shape[1])
            v=val[keep].flatten(0,1)
            val_context={k:eval_context(images["dreamsim"]["val"][keep],val_labels,k) for k in (4,8)}
            if not contexts:
                for k in (4,8):
                    check,gallery,mass=official[task,k]
                    np.testing.assert_array_equal(check,ids)
                    contexts[k]=eval_context(images["dreamsim"]["test"],truth,k,(gallery,mass))
            left,right=[tuple(row_standardize(z) for z in ex) for ex in experts]
            maps=[bank_scores(fit,{"val":v,"test":test},{**im,"val":im["val"][keep]},(7,23),.3)
                  for im in images.values()]
            residual=[np.mean([.5*(s[p][0]+s[p][1]) for s in maps],axis=0) for p in ("val","test")]
            winners={}
            for alpha in (1.,.75,.5,.25,0.):
                for beta in (0.,.125,.25):
                    combined=(1-beta)*(alpha*left[0]+(1-alpha)*right[0])+beta*residual[0]
                    for key, score in scoring_rows(combined,val_labels,val_context).items():
                        if key not in winners or score>winners[key][0]:
                            winners[key]=(score,alpha,beta)
            for (k,protocol),(validation,alpha,beta) in winners.items():
                test_score=(1-beta)*(alpha*left[1]+(1-alpha)*right[1])+beta*residual[1]
                if k:
                    index,options=contexts[k]
                    point=metric(test_score,index,truth,k,options[protocol])
                else:
                    point=float((test_score.argmax(1)==truth).mean())
                rows.append(dict(person=person,k=k,protocol=protocol,validation=validation,
                                 expert1_weight=alpha,bidirectional_weight=beta,top1=point))
            print(args.study,person,round(perf_counter()-begin,1),flush=True)
    by_cell=defaultdict(list)
    for row in rows:
        by_cell[f"{row['k']}/{row['protocol']}"].append(row["top1"])
    write_json(args.out/"results.json",dict(study=args.study,seeds=SEEDS,rows=rows,
               summary={k:fixed_interval(v) for k,v in by_cell.items()},seconds=perf_counter()-begin))


if __name__=="__main__":
    main()
