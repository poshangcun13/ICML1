"""Check candidate shortcuts in ORHA held-photo-to-category retrieval."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from gallery_causal_audit import SHUFFLES, shuffled_scores
from gallery_protocols import SEED, build_design, evaluate_packet
from neurodisc_benchmark import write_json
from run_gallery_protocols import NEAR, fixed_interval, orha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--orha-clip",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    clip=np.load(args.orha_clip,allow_pickle=False)
    dino=np.load(args.results/"orha_dino_base_features_v1/dino_base.npy",allow_pickle=False)
    rows=[]
    designs={}
    for person,seed,task,shot,truth,packet,visual,ids in orha(args.results):
        if shot!="k1":
            continue
        category=ids//16
        if not np.array_equal(np.bincount(category),[4,4,4,4]):
            raise ValueError("Each ORHA fold must have four unseen images per category")
        target=category[truth]
        score={name:np.stack([matrix[:,category==i].mean(axis=1) for i in range(4)],axis=1)
               for name,matrix in packet.items()}
        for space,embedding in (("DreamSim",visual),("DINO-base",dino[ids]),("CLIP RN50",clip[ids])):
            key=task,space
            if key not in designs:
                centroids=np.stack([embedding[category==i].mean(axis=0) for i in range(4)])
                designs[key]=build_design(centroids,3)
            sim,protocols=designs[key]
            for name,experiment in evaluate_packet(score,target,sim,protocols).items():
                rows.extend((person,seed,task,space,name,protocol,vals["top1"])
                            for protocol,vals in experiment.items())
            if seed==20261123:
                trials=np.stack([np.flatnonzero(target==i) for i in range(4)])
                draws=np.asarray([np.roll(np.arange(4),i) for i in range(4)])
                for protocol in ("Target-Hard","Balanced-Hard"):
                    # All cyclic offsets give each donor category to each target exactly once.
                    result=shuffled_scores(score[NEAR],trials,sim,protocols[protocol],draws).mean(axis=0)
                    rows.extend((person,seed,task,space,name,protocol,float(value))
                                for name,value in zip(("Shuffled EEG","Shuffled EEG + Center"),result))
    use=defaultdict(lambda:defaultdict(list))
    for person,seed,task,space,name,policy,value in rows:
        use[space,name,policy][person].append(value)
    summary={}
    for (space,name,protocol),people in use.items():
        summary.setdefault(space,{}).setdefault(name,{})[protocol]=fixed_interval([np.mean(x) for x in people.values()])
    write_json(args.out/"results.json",dict(candidates=3,categories=4,held_photos_per_category=4,metrics=summary))
    write_json(args.out/"rows.json",rows)
    print(f"Verified {len(rows)} held-photo-to-category observations",flush=True)


if __name__=="__main__":
    main()
