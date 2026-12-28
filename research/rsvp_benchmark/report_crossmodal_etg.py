"""Freeze geometry-selected cross-modal ETG recipes and summarize their score replays."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from crossmodal_coverage import (COVERAGE, ROBUST, SEED, SYMMETRIC, UNIFORM, archive_design, evaluate_geometry,
                               fit_symmetric, greedy_partition, load_pools, same_similarity_pair)
from crossmodal_coverage_etg import (ARCHIVE, DATASETS, FEATURES, OLD, GeometryLP, exact_marginals,
    add_support, extend_portfolio, original_support, portfolio, read_design, smooth)
from gallery_coverage import hard_neighbors
from gallery_frontier import library, percentile_geometry
from gallery_protocols import GalleryDesign
from heldout_gallery_comparison import complete_support, mix
from neurodisc_benchmark import sha256, write_json


S, D, E = "robust_mean_similarity", "difficulty_gap", "easy_target_gap"
AT_OLD = "Coverage-maximin at original S"
SHARED = "Symmetric-Hard shared expanded support"
SHARED_ROBUST = "Symmetric-Hard (multi-space) shared expanded support"
SMOOTHED = "Coverage-maximin ETG-preserving smoothing"
REFERENCES = (SYMMETRIC,ROBUST)
SHARED_REFERENCES = (SHARED, SHARED_ROBUST)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_at(path, ids):
    record = read(path)
    datafile = path.parent/record["file"]
    if sha256(datafile) != record["sha256"]:
        raise ValueError(f"Frozen gallery hash differs: {datafile}")
    archived_ids, protocols = read_design(datafile)
    np.testing.assert_array_equal(archived_ids, ids)
    return protocols,record


def geometric_priority(metrics):
    old = metrics[OLD]
    new = metrics[COVERAGE]
    assert new[S] >= old[S]-1e-6 and new[D] <= old[D]+1e-6
    max_gap = max(metrics[f"{name} matched / {COVERAGE}"][E] - metrics[f"{name} matched / {name}"][E]
                  for name in REFERENCES)
    # A material win over both matched references takes precedence. Within that
    # feasible subset minimize ETG, then prefer more similarity and smaller D.
    won=max_gap < -1e-6
    return (0 if won else 1), (new[E] if won else max_gap), new[E], -new[S], new[D]


def assert_guarantees(metrics):
    for key,value in metrics.items():
        if value["frequency_bias"] >= 1e-7 or value["leakage"] >= 1e-7:
            raise ValueError(f"Uniformity or leakage constraint failed in {key}")
        if key.endswith(COVERAGE) or key in (OLD,AT_OLD,SMOOTHED):
            if value["hard_coverage"] != 1.:
                raise ValueError(f"Full hard-negative coverage failed in {key}")


def matched(scores, protocols, edges, required, references):
    for baseline in references:
        pair,shared = same_similarity_pair(protocols,scores,baseline)
        results = {name:evaluate_geometry(edges,required,g) for name,g in pair.items()}
        np.testing.assert_allclose([x[S] for x in results.values()],shared,rtol=0.,atol=1e-7)
        protocols.update(pair)
        scores.update(results)


def shared_comparators(edges, raw, support, width, seed, seconds):
    required = hard_neighbors(edges,width)
    n = len(edges[0])
    ids = np.arange(n)
    cosine=raw[0].copy()
    np.fill_diagonal(cosine,-np.inf)
    group=np.sort(np.column_stack((ids,np.argsort(-cosine,axis=1,kind="stable")[:,:width-1])),axis=1)
    anchor=GalleryDesign(group,np.full(n,1/n),group==ids[:,None])
    started=perf_counter()
    parts, needed=original_support(edges,raw,required,width,seed)
    common=library(edges,width,{"Target-Hard":anchor},per_photo=4)
    groups=complete_support(edges,np.unique(np.vstack([common,*parts,*support]),axis=0),needed,width)
    setup=perf_counter()-started
    rng=np.random.default_rng(seed)
    a,sa=fit_symmetric(groups,raw[:1],greedy_partition(raw[0],width,rng.permutation(n)),width,seconds,1)
    b,sb=fit_symmetric(groups,edges,greedy_partition(edges.mean(axis=0),width,rng.permutation(n)),width,seconds,1)
    return {SHARED:a, SHARED_ROBUST:b},dict(shared_seconds=setup,columns=len(groups),solvers={SHARED:sa,SHARED_ROBUST:sb})


def exposure_ablation(edges, raw, protocols, width, seed, seconds):
    required=hard_neighbors(edges,width)
    parts,_=original_support(edges,raw,required,width,seed)
    selected,repair=exact_marginals(protocols[COVERAGE],len(edges[0]))
    support=extend_portfolio(portfolio(edges,required,width,partitions=parts),edges,required,[selected])
    lp=GeometryLP(support)
    original=evaluate_geometry(edges,required,selected)
    x=np.zeros(lp.nvars)
    x[lp.w-2]=1.
    x[[lp.s,lp.d,lp.e]]=[original[f] for f in (S,D,E)]
    proposed,info=smooth(lp,x,seconds,dict(floor=original[S],cap=original[D],max_etg=original[E]+1e-5))
    candidate=support.decode(proposed[:lp.w])
    stat=evaluate_geometry(edges,required,candidate)
    if stat[E]>original[E]+1.1e-5 or stat[D]>original[D]+1e-6 or stat[S]<original[S]-1e-6:
        raise ValueError("ETG-preserving exposure objective violated its geometric bounds")
    return candidate,stat,dict(**info,geometry_before=original,geometry_after=stat,marginal_repair_mass=repair)


def freeze(args):
    for dataset in args.datasets:
        ids,geometry,pools=load_pools(args.features,dataset)
        output=args.out/dataset
        output.mkdir(parents=True,exist_ok=True)
        for index,pool in enumerate(pools):
            if args.pools is not None and index+1 not in args.pools:
                continue
            edges,raw=map(np.stack,zip(*(percentile_geometry(x[pool]) for x in geometry),strict=True))
            for width in (4,8):
                stem=f"pool-{index+1:02d}-k{width}"
                if (output/f"{stem}.json").exists():
                    continue
                candidates={}
                for root in args.stages:
                    path=root/dataset/f"{stem}.json"
                    if path.is_file():
                        candidates[root.name]=archive_at(path,ids[pool])
                if len(candidates)<args.minimum_stages:
                    raise FileNotFoundError(f"Missing required geometry for {dataset}/{stem}")
                options={name:geometric_priority(record["metrics"]) for name,(_,record) in candidates.items()}
                winner=min(options,key=options.__getitem__)
                protocols,record=candidates[winner]
                required=hard_neighbors(edges,width)
                metrics={name:evaluate_geometry(edges,required,g) for name,g in protocols.items()}
                old_s=metrics[OLD][S]
                start_s=metrics[COVERAGE][S]
                uniform_s=metrics[UNIFORM][S]
                fraction=1. if start_s<=old_s else (old_s-uniform_s)/(start_s-uniform_s)
                protocols[AT_OLD]=mix(*protocols[COVERAGE],fraction)
                metrics[AT_OLD]=evaluate_geometry(edges,required,protocols[AT_OLD])
                np.testing.assert_allclose(metrics[AT_OLD][S],old_s,rtol=0.,atol=1e-6)
                if args.shared_seconds>0:
                    variants=[p[COVERAGE][0].groups for p,_ in candidates.values()]
                    augmented,same_library=shared_comparators(edges,raw,variants,width,SEED+index,args.shared_seconds)
                    protocols.update(augmented)
                    metrics.update({k:evaluate_geometry(edges,required,g) for k,g in augmented.items()})
                    matched(metrics,protocols,edges,required,tuple(augmented))
                else:
                    same_library=None
                if args.smooth_seconds>0:
                    candidate,stat,smoothing=exposure_ablation(edges,raw,protocols,width,SEED+index,args.smooth_seconds)
                    protocols[SMOOTHED]=candidate
                    metrics[SMOOTHED]=stat
                else:
                    smoothing=None
                assert_guarantees(metrics)
                path=output/f"{stem}.npz"
                archive_design(path,ids[pool],protocols)
                elapsed={key:float(r["exploration_seconds"]+r.get("refinement_exploration_seconds",0.))
                         for key,(_,r) in candidates.items()}
                selected=record.get("refinement_selected",record["selected"])
                record={**record,"metrics":metrics,"geometry_selection":winner,"selected_recipe":selected,
                        "competing_stages":options,"same_library_controls":same_library,
                        "frozen_exposure_ablation":smoothing,
                        "geometry_stage_seconds":elapsed,"file":path.name,"sha256":sha256(path)}
                write_json(output/f"{stem}.json",record)
                print(f"{dataset} {stem}: {winner} / {selected}, ETG={metrics[COVERAGE][E]:.5f}",flush=True)


def shared_margin(metrics):
    return max(metrics[f"{ref} matched / {COVERAGE}"][E]-metrics[f"{ref} matched / {ref}"][E]
               for ref in SHARED_REFERENCES)


def polish_pool(args, record, protocols, edges, raw, width, seed, extra_groups):
    required=hard_neighbors(edges,width)
    incumbent=record["metrics"]
    old,new=incumbent[OLD],incumbent[COVERAGE]
    base,_=original_support(edges,raw,required,width,seed)
    parts=add_support(edges,required,base,protocols[COVERAGE],width,seed+1234,56,48)
    components=[exact_marginals(protocols[name],len(edges[0]))[0]
                for name in (COVERAGE,OLD,*REFERENCES,*SHARED_REFERENCES)]
    support=extend_portfolio(portfolio(edges,required,width,partitions=parts),edges,required,components)
    lp=GeometryLP(support)
    attempts={}
    choices=[]
    levels=sorted({old[S],(old[S]+new[S])/2,new[S]})
    targets=[(f"free-S-{i}",value,None) for i,value in enumerate(levels)]
    targets.extend((f"exact-S-{i}-space-{space}",value,space)
                   for i,value in enumerate(levels[1:],1) for space in range(len(edges)))
    for label,level,space in targets:
        x,info=lp.solve(lp.cost((lp.e,1)),seconds=8.,floor=level,cap=new[D],exact_space=space)
        attempts[label]=info
        if x is None:
            continue
        geometry=support.decode(x[:lp.w])
        test={**protocols,COVERAGE:geometry}
        scores={**incumbent,COVERAGE:evaluate_geometry(edges,required,geometry)}
        matched(scores,test,edges,required,(*REFERENCES,*SHARED_REFERENCES))
        assert_guarantees(scores)
        info.update(metrics=scores[COVERAGE],shared_etg_gap=shared_margin(scores))
        if geometric_priority(scores)[0]==0 and shared_margin(scores)<shared_margin(incumbent)-1e-6:
            choices.append((shared_margin(scores),scores[COVERAGE][E],label,test,scores))
    for _,_,label,test,scores in sorted(choices,key=lambda choice: choice[:3])[:2]:
        augmented,controls=shared_comparators(edges,raw,[*extra_groups,test[COVERAGE][0].groups],width,seed,args.shared_seconds)
        test.update(augmented)
        scores.update({name:evaluate_geometry(edges,required,g) for name,g in augmented.items()})
        matched(scores,test,edges,required,SHARED_REFERENCES)
        attempts[label]["refitted_shared_etg_gap"]=shared_margin(scores)
        if shared_margin(scores)>=shared_margin(incumbent)-1e-6:
            continue
        uniform=scores[UNIFORM][S]
        share=np.clip((old[S]-uniform)/(scores[COVERAGE][S]-uniform),0.,1.)
        test[AT_OLD]=mix(*test[COVERAGE],float(share))
        scores[AT_OLD]=evaluate_geometry(edges,required,test[AT_OLD])
        np.testing.assert_allclose(scores[AT_OLD][S],old[S],rtol=0.,atol=1e-6)
        g,stat,ablation=exposure_ablation(edges,raw,test,width,seed,args.smooth_seconds)
        test[SMOOTHED],scores[SMOOTHED]=g,stat
        assert_guarantees(scores)
        return test,dict(metrics=scores,same_library_controls=controls,frozen_exposure_ablation=ablation,
                         selected_recipe=f"shared-ETG/{label}"),attempts
    return None,{},attempts


def polish(args):
    for dataset in args.datasets:
        ids,features,pools=load_pools(args.features,dataset)
        for index,pool in enumerate(pools):
            if args.pools is not None and index+1 not in args.pools:
                continue
            for width in (4,8):
                meta=args.out/dataset/f"pool-{index+1:02d}-k{width}.json"
                protocols,record=archive_at(meta,ids[pool])
                if "polish_seconds" in record or shared_margin(record["metrics"]) < -1e-6:
                    continue
                started=perf_counter()
                edges,raw=map(np.stack,zip(*(percentile_geometry(x[pool]) for x in features),strict=True))
                groups=[]
                for stage in args.stages:
                    if (path:=stage/dataset/meta.name).is_file():
                        frozen,_=archive_at(path,ids[pool])
                        groups.append(frozen[COVERAGE][0].groups)
                upgraded,updates,attempts=polish_pool(args,record,protocols,edges,raw,width,SEED+index,groups)
                if upgraded is not None:
                    path=meta.with_name(f"{meta.stem}-polish.npz")
                    archive_design(path,ids[pool],upgraded)
                    record.update(pre_polish_file=record["file"],pre_polish_sha256=record["sha256"],
                                  pre_polish_metrics=record["metrics"],file=path.name,sha256=sha256(path),**updates)
                record.update(polish_attempts=attempts,polish_seconds=perf_counter()-started)
                write_json(meta,record)
                print(f"{dataset}/{meta.stem}: additional shared-support ETG search. "
                      f"Worst matched gap {shared_margin(record['metrics']):+.5f}",flush=True)


def study_rows(root, original, datasets):
    rows=[]
    for dataset in datasets:
        run=read(root/dataset/"results.json")
        publication=read(original/dataset/"results.json")
        for k in (4,8):
            new=run["summary"][str(k)]
            old=publication["summary"][str(k)]
            for baseline in (*REFERENCES,SHARED,SHARED_ROBUST):
                if baseline not in new:
                    continue
                before=new[f"{baseline} matched / {baseline}"]
                after=new[f"{baseline} matched / {COVERAGE}"]
                row=dict(dataset=dataset,k=k,baseline=baseline,
                    old_cm_etg=old[COVERAGE][E],old_cm_s=old[COVERAGE][S],old_cm_d=old[COVERAGE][D],
                    new_cm_raw_s=new[COVERAGE][S],new_cm_etg_at_old_s=new[AT_OLD][E],
                    baseline_raw_s=new[baseline][S], shared_S=after[S])
                np.testing.assert_allclose(before[S],after[S],rtol=0.,atol=1e-7)
                for short,metric in (("D",D),("ETG",E),("coverage","hard_coverage"),("L","leakage"),
                    ("fmb","frequency_bias"),("gallery","gallery_sampling_error_pp"),("BEE","bee_pp"),
                    ("fixed_BEE","fixed_budget_bee_pp"),("fixed_gallery","fixed_budget_gallery_error_pp"),
                    ("ms","fixed_work_seconds"),("score_count","fixed_candidate_logits")):
                    scale=1000. if short=="ms" else 1.
                    row[f"reference_{short}"]=before[metric]*scale
                    row[f"new_{short}"]=after[metric]*scale
                row["reference_vs_new_etg"]=after[E]-before[E]
                row["reference_vs_new_D"]=after[D]-before[D]
                assert abs(row["new_coverage"]-1.)<1e-12 and row["new_L"]<1e-7 and row["new_fmb"]<1e-7
                rows.append(row)
    return rows


def csv_out(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ablation_rows(stages):
    rows=[]
    for stage in stages:
        for path in stage.glob("*/pool*.json"):
            record=read(path)
            for phase in ("attempts","refinement_attempts","polish_attempts"):
                if phase=="attempts" and "refinement_attempts" in record:
                    continue
                if stage.name.endswith("_final") and phase!="polish_attempts":
                    continue
                for name,info in record.get(phase,{}).items():
                    metrics=info.get("metrics",{})
                    rows.append(dict(stage=stage.name,dataset=path.parent.name,pool=path.stem,variant=name,
                        status=info["status"],seconds=info["seconds"],objective_lower_bound=info.get("lower_bound"),
                        S=metrics.get(S),D=metrics.get(D),ETG=metrics.get(E),coverage=metrics.get("hard_coverage"),
                        L=metrics.get("leakage"),frequency_bias=metrics.get("frequency_bias"),
                        global_objective_bound=info.get("pricing",{}).get("globally_valid_objective_lower_bound")))
    return rows


def pareto_frontier(ablations):
    cases={}
    for row in ablations:
        if row["S"] is not None:
            cases.setdefault((row["dataset"],row["pool"]),[]).append(row)
    frontier=[]
    for rows in cases.values():
        array=np.array([[-x["S"],x["D"],x["ETG"]] for x in rows])
        for i,row in enumerate(rows):
            difference=array-array[i]
            dominated=((difference<=1e-7).all(axis=1)&(difference < -1e-7).any(axis=1)).any()
            if not dominated:
                frontier.append(row)
    return frontier


def diagnostic_rows(root, stages):
    timing=next(path for path in stages if path.name.endswith("_60s"))
    rows=[]
    for path in sorted(root.glob("*/pool*.json")):
        record=read(path)
        budget=read(timing/path.parent.name/path.name)
        smoothing=record["frozen_exposure_ablation"]
        output=dict(dataset=path.parent.name,pool=path.stem,selected_stage=record["geometry_selection"],
                    selected_recipe=record["selected_recipe"],time_cap_s=budget["solver_wall_budget"],
                    elapsed_s=budget["exploration_seconds"],limit_branch_ETG=budget["metrics"][COVERAGE][E],
                    smoothing_ETG_delta=smoothing["geometry_after"][E]-smoothing["geometry_before"][E],
                    smoothing_exposure_delta=smoothing["cost_after"]-smoothing["cost_before"])
        for label,reference in (("ordinary",SYMMETRIC),("multispace",ROBUST),
                                ("shared_ordinary",SHARED),("shared_multispace",SHARED_ROBUST)):
            metrics=record["metrics"]
            output[f"final_{label}_ETG_delta"]=metrics[f"{reference} matched / {COVERAGE}"][E]-metrics[f"{reference} matched / {reference}"][E]
            if reference in REFERENCES:
                metrics=budget["metrics"]
                output[f"limited_{label}_ETG_delta"]=metrics[f"{reference} matched / {COVERAGE}"][E]-metrics[f"{reference} matched / {reference}"][E]
            else:
                output[f"{label}_solver"]=record["same_library_controls"]["solvers"][reference]["status"]
        rows.append(output)
    return rows


def result_markdown(root, rows, ablations, summary, diagnostics):
    text = ["# Cross-modal ETG comparisons", "",
            "Geometry is frozen before score replay. Strict improvements by reference:", ""]
    text.extend(f"- {k}: {v}" for k,v in summary.items())
    text.extend(["", "[Comparisons](comparisons.csv) · [Diagnostics](diagnostics.csv) · "
                 "[Ablations](ablations.csv) · [Pareto frontier](pareto.csv)", ""])
    (root/"results.md").write_text("\n".join(text),encoding="utf-8")


def report(args):
    rows=study_rows(args.out,args.archived,args.datasets)
    csv_out(args.out/"comparisons.csv",rows)
    ablations=ablation_rows([*args.stages,args.out])
    csv_out(args.out/"ablations.csv",ablations)
    csv_out(args.out/"pareto.csv",pareto_frontier(ablations))
    diagnostics=diagnostic_rows(args.out,args.stages)
    csv_out(args.out/"diagnostics.csv",diagnostics)
    summary={}
    for baseline in dict.fromkeys(r["baseline"] for r in rows):
        found=[r for r in rows if r["baseline"]==baseline]
        summary[baseline]={key:sum(row[f"new_{key}"]<row[f"reference_{key}"]-1e-8 for row in found)
                           for key in ("ETG","D","BEE","fixed_BEE","fixed_gallery")}
    statuses={}
    for row in ablations:
        statuses.setdefault(row["stage"],Counter())[row["status"]]+=1
    write_json(args.out/"summary.json",{"improvements":summary,"ablation_status":statuses,"comparisons":rows})
    result_markdown(args.out,rows,ablations,summary,diagnostics)
    print(json.dumps({"improvements":summary,"ablation_status":statuses},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).parent/"results"
    parser.add_argument("mode",choices=("freeze","polish","report"))
    parser.add_argument("--features",type=Path,default=root/FEATURES)
    parser.add_argument("--archived",type=Path,default=root/ARCHIVE)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--stages",type=Path,nargs="+",required=True)
    parser.add_argument("--datasets",nargs="+",choices=DATASETS,default=DATASETS)
    parser.add_argument("--pools",nargs="+",type=int,help="Freeze only these one-indexed pools.")
    parser.add_argument("--minimum-stages",type=int,default=2)
    parser.add_argument("--shared-seconds",type=float,default=60.)
    parser.add_argument("--smooth-seconds",type=float,default=15.)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.mode=="freeze":
            freeze(args)
        elif args.mode=="polish":
            polish(args)
        else:
            report(args)


if __name__=="__main__":
    main()
