"""Replay the eight-model panel with four-trial averages and full-gallery reference scores."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from gallery_causal_audit import CLASSICAL, REQUESTED_PANEL
from gallery_protocols import build_design, evaluate_packet, ranked_metrics
from gallery_recent_baselines import NAMES, image_scores, make_model, source_images
from neurodisc_benchmark import build_targets, fit_standardizer, write_json
from run_gallery_protocols import SEEDS, archive_scores, summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--classical",type=Path,required=True)
    parser.add_argument("--recent",type=Path,nargs="+",required=True)
    parser.add_argument("--ubp-views",type=Path,required=True)
    parser.add_argument("--bridge-views",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    args.out.mkdir(parents=True,exist_ok=False)
    data=args.results/"neurodisc_benchmark_data_v1"
    with np.load(data/"design.npz",allow_pickle=False) as source:
        design={k:source[k] for k in source.files}
    with np.load(args.results/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz",allow_pickle=False) as z:
        design_gallery={width:build_design(z["test"],width) for width in (4,8)}
    view={"ubp":args.ubp_views,"neurobridge":args.bridge_views}
    training={}
    for folder in args.recent:
        run=json.loads((folder/"run.json").read_text(encoding="utf-8"))
        method=next(key for key,name in NAMES.items() if name==run["model"])
        pictures=source_images(SimpleNamespace(method=method,results=args.results,views=view.get(method)),design)
        training[method]=folder,run["batch_size"],pictures["official"]
    if set(training)!=set(NAMES):
        raise ValueError("The four recent checkpoint directories must be present exactly once")
    rows=[]
    max_replay_error=0.
    for subject in range(1,11):
        with np.load(data/f"sub-{subject:02}.npz",allow_pickle=False) as file:
            mu,scale=fit_standardizer(file["fit"])
        test=build_targets(data,subject,mu,scale)["official"]
        for seed in SEEDS:
            tag=f"sub-{subject:02}_{seed}"
            matrices={shot:{} for shot in test}
            archives={**{name:(args.classical,method) for name,method in CLASSICAL.items()},
                      "ViEEG + RN50":(args.results/"neurodisc_benchmark_vieeg_v1","vieeg_rn50")}
            for name,(directory,method) in archives.items():
                for shot,(_,truth) in test.items():
                    matrices[shot][name]=archive_scores(directory/f"within_{subject}",f"{method}_{seed}_sub{subject:02}",
                                                        f"official_{shot}",truth)
            for method,(path,batch_size,image) in training.items():
                model=make_model(method,*test["k1"][0].shape[1:],image.shape[1]).cuda().eval()
                model.load_state_dict(torch.load(path/f"{tag}.pt",map_location="cpu",weights_only=True))
                for shot,(query,truth) in test.items():
                    score=image_scores(model,method,query,image,batch_size)
                    if shot=="k1":
                        with np.load(path/f"{tag}.npz",allow_pickle=False) as archive:
                            np.testing.assert_array_equal(truth,archive["truth"])
                            prior=archive[NAMES[method]]
                            np.testing.assert_allclose(score,prior,atol=1e-6,rtol=1e-5)
                            max_replay_error=max(max_replay_error,float(np.max(np.abs(prior-score))))
                    matrices[shot][NAMES[method]]=score
            for shot,packet in matrices.items():
                if set(packet)!=set(REQUESTED_PANEL):
                    raise ValueError("Incomplete eight-model prediction packet")
                truth=test[shot][1]
                if shot=="k4":
                    for width,(sim,galleries) in design_gallery.items():
                        for name,values in evaluate_packet(packet,truth,sim,galleries).items():
                            rows.extend((subject,seed,"official",shot,width,protocol,name,metric)
                                        for protocol,metric in values.items())
                for name,score in packet.items():
                    top,mrr=ranked_metrics(score,score[np.arange(len(score)),truth,None])
                    rows.append((subject,seed,"official",shot,score.shape[1],"Full",name,
                                 {"top1":float(top.mean()),"mrr":float(mrr.mean())}))
        print(f"Verified subject {subject:02} single-trial replay and four-trial mean",flush=True)
    write_json(args.out/"rows.json",rows)
    write_json(args.out/"results.json",dict(metrics=summarize(rows),max_single_trial_replay_error=max_replay_error,
                                           model_names=REQUESTED_PANEL))


if __name__=="__main__":
    main()
