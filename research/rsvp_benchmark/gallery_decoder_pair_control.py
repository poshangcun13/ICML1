"""Re-evaluate a fixed two-encoder mean as a matched fusion control."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from gallery_decoder_round1 import coverage_designs, eval_context, metric, row_standardize
from neurodisc_benchmark import write_json
from replay_gallery_frontier import study_packets
from verify_gallery_panel import study_design
from run_gallery_protocols import fixed_interval


def run(root, study):
    left = "NeuroBridge" if study=="things" else "ViEEG + RN50"
    members = (left, "AlignVis (NICE + DreamSim)")
    _, pools, visual = study_design(root,study,None)
    archives = defaultdict(list)
    for person,task,seed,packet in study_packets(root,study):
        archives[str(person),task].append(packet)
    galleries = coverage_designs(root,study)
    contexts = {}
    scores = []
    for (person,task), packets in archives.items():
        assert len(packets)==2
        ids,labels=packets[0]["candidate_ids"],packets[0]["k1_truth"]
        np.testing.assert_array_equal(pools[task],ids)
        for packet in packets[1:]:
            np.testing.assert_array_equal(packet["k1_truth"],labels)
            np.testing.assert_array_equal(packet["candidate_ids"],ids)
        fused = np.mean([row_standardize(np.mean([p["k1_"+name] for p in packets],axis=0))
                         for name in members],axis=0)
        if task not in contexts:
            contexts[task]={}
            for width in (4,8):
                ordered,design,mass=galleries[task,width]
                np.testing.assert_array_equal(ordered,ids)
                contexts[task][width]=eval_context(visual["DreamSim"][ids],labels,width,(design,mass))
        for width,(rows,options) in contexts[task].items():
            for protocol,entry in options.items():
                scores.append(dict(person=person, k=width, protocol=protocol,
                                   top1=metric(fused,rows,labels,width,entry)))
        scores.append(dict(person=person,k=0,protocol="Full",top1=float((fused.argmax(1)==labels).mean())))
    groups=defaultdict(list)
    for row in scores:
        groups[f"{row['k']}/{row['protocol']}"].append(row["top1"])
    return dict(study=study,members=members,rows=scores,summary={k:fixed_interval(v) for k,v in groups.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    for study in ("things","alljoined"):
        write_json(args.out/f"{study}.json",run(args.results,study))


if __name__=="__main__":
    main()
