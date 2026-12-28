"""Render Tables 11 and 12 from the isolated cross-modal ETG experiment."""

import argparse
import json
from statistics import mean

from build_displays import RESULTS, tex_panel, write_panels


DATASETS = ("coco", "flickr30k", "flickr8k_audio")
NAMES = ("COCO 2017 val", "Flickr30k", "Flickr8k Audio")
SH = "Symmetric-Hard"
ROBUST = "Symmetric-Hard (multi-space)"
CM = "Coverage-maximin"
OLD = "Coverage-maximin (original)"
AT_OLD = "Coverage-maximin at original S"
SHARED_ROBUST = "Symmetric-Hard (multi-space) shared expanded support"
S, D, E = "robust_mean_similarity", "difficulty_gap", "easy_target_gap"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def delta(before, after, key, places, scale=1):
    return rf"${scale*before[key]:.{places}f}\to{scale*after[key]:.{places}f}$"


def geometry(before, after):
    return [delta(before,after,D,4),delta(before,after,"bee_pp",3),
            delta(before,after,"hard_coverage",2,100),delta(before,after,E,4)]


def times(parts):
    def cost(p):
        measured=p["geometry_stage_seconds"]
        v1=measured["crossmodal_coverage_etg_v1"]
        sixty=measured["crossmodal_coverage_etg_60s"]
        refinements=[t-v1 for name,t in measured.items() if name not in
                     ("crossmodal_coverage_etg_60s","crossmodal_coverage_etg_v1")]
        return (p["source_library_seconds"],p["source_solver"][SH]["seconds"],
                p["source_solver"][CM]["seconds"],sixty,v1+sixty+sum(refinements)+p.get("polish_seconds",0.))
    return [f"{mean(values):.2f}" for values in zip(*(cost(p) for p in parts),strict=True)]


def create(root):
    matched,original,robust,budget,cost=[],[],[],[],[]
    for dataset,name in zip(DATASETS,NAMES,strict=True):
        source=read(root/dataset/"results.json")
        assert source["query_budget"]==32 and source["galleries_per_budget_query"]==16
        for k in (4,8):
            row=[name,str(k)]
            result=source["summary"][str(k)]
            a,b=(result[f"{SH} matched / {method}"] for method in (SH,CM))
            c,d=(result[f"{ROBUST} matched / {method}"] for method in (ROBUST,CM))
            for before,after in ((a,b),(c,d)):
                assert abs(before[S]-after[S]) < 1e-7
                assert abs(after["hard_coverage"]-1.)<1e-12 and after["leakage"]<1e-7 and after["frequency_bias"]<1e-7
                assert before["fixed_candidate_logits"]==after["fixed_candidate_logits"]==32*16*k
            s,cm=result[SH],result[CM]
            d0,err,cov,etg=geometry(a,b)
            matched.append(row+["0",f"{b[S]:.4f}",d0,"0","0",err,cov,etg])
            original.append(row+[delta(s,cm,S,4),*geometry(s,cm),delta(result[OLD],result[AT_OLD],E,4)])
            d0,err,cov,etg=geometry(c,d)
            e,f=(result[f"{SHARED_ROBUST} matched / {method}"] for method in (SHARED_ROBUST,CM))
            robust.append(row+[f"{d[S]:.4f}",d0,err,delta(c,d,"fixed_budget_bee_pp",3),cov,etg,delta(e,f,E,4)])
            budget.append(row+[f"{32*16*k:,}",delta(a,b,"fixed_budget_gallery_error_pp",3),
                delta(a,b,"fixed_budget_bee_pp",3),delta(a,b,"fixed_work_seconds",2,1000)])
            cost.append(row+times([p[str(k)] for p in source["pools"]]))
    common=("Dataset","$K$")
    quality=(r"$D\downarrow$",r"BEE$\downarrow$",r"Coverage$\uparrow$",r"ETG$\downarrow$")
    a=tex_panel("(a) Original SH, Matched similarity",(*common,r"$L\downarrow$","Common $S$",quality[0],
        r"Frequency bias$\downarrow$",r"Gallery error$\downarrow$",*quality[1:]),matched,scale_to_fit=True)
    b=tex_panel("(b) Original comparison",(*common,r"$S\uparrow$",*quality,
        r"Previous at $S$   ETG"),original,scale_to_fit=True)
    c=tex_panel("(c) Multi-space SH, Matched similarity",(*common,"Common $S$",*quality[:2],
        r"Fixed budget BEE$\downarrow$",*quality[2:],r"Shared support ETG"),robust,scale_to_fit=True)
    write_panels("coverage_transfer_etg_metrics",(a,b,c), "Arrows point to the ETG-optimized configuration.")
    work=tex_panel(r"(a) Matched $S$ and scores per model",(*common,"Candidate scores","Gallery error (pp)",
        "Total BEE (pp)","Scoring time (ms)"),budget)
    compute=tex_panel("(b) Construction and search per pool",(*common,"Shared bank (s)","Original SH (s)","Previous (s)",
        "Capped (s)","Search (s)"),cost)
    write_panels("coverage_transfer_etg_budget",(work,compute), "Encoding time excluded from replay.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    from pathlib import Path
    parser.add_argument("--root",type=Path,default=RESULTS/"crossmodal_coverage_etg_final")
    create(parser.parse_args().root)
