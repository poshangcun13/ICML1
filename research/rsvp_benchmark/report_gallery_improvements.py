"""Summarize held-protocol scores and query-attribution/component controls."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from neurodisc_benchmark import sha256, write_json
from report_gallery_decoupled import STUDIES, load, report
from run_gallery_protocols import fixed_interval


def export(path, rows):
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_cells(rows, field):
    scores = defaultdict(lambda: defaultdict(list))
    for x in rows:
        cell = x["cell"] if "cell" in x else f"{x['k']}/{x['protocol']}"
        scores[cell][x["person"]].append(x[field])
    return {cell: {p: float(np.mean(v)) for p, v in people.items()} for cell,people in scores.items()}


def differences(before, after):
    if before.keys() != after.keys():
        raise ValueError("The compared runs have different subject coverage")
    return {p: after[p]-before[p] for p in before}


def interval(values):
    return fixed_interval(list(values.values()))


def uncalibrated_rows(picked):
    model_folder = Path(picked["model"])
    if (model_folder/"results.json").is_file():
        return load(model_folder/"results.json")["rows"]
    return [r for r in load(model_folder.parent/"results.json")["rows"] if r["arm"]==model_folder.name]


def attribution(archive, study, access, previous, results, controls):
    raw, added = (mean_cells(rows,"top1") for rows in (previous,results))
    orig, norm, only = (mean_cells(controls,key) for key in ("original","normalized","reference_only"))
    rows=[]
    for cell in sorted(orig):
        aligned = differences(raw[cell],added[cell])
        independent = differences(orig[cell], norm[cell])
        actual_evidence = {p: aligned[p]-independent[p] for p in aligned}
        if cell.endswith("Balanced-Hard"):
            chance=1/int(cell.split("/")[0])
            np.testing.assert_allclose([*orig[cell].values(),*norm[cell].values(),*only[cell].values()],chance,
                                       rtol=0.,atol=1e-8)
        row=dict(run=str(archive),study=study,access=access,cell=cell,
                 intact_before=np.mean(list(raw[cell].values())),intact_after=np.mean(list(added[cell].values())),
                 independent_before=np.mean(list(orig[cell].values())),independent_after=np.mean(list(norm[cell].values())),
                 reference_only=np.mean(list(only[cell].values())))
        for label, delta in (("intact",aligned),("independent",independent),("query_gain",actual_evidence)):
            stat=interval(delta)
            row.update({f"{label}_delta":stat["mean"],f"{label}_ci_low":stat["ci95"][0],f"{label}_ci_high":stat["ci95"][1]})
        rows.append(row)
    return rows


def normalize_audit(archive):
    picked = load(archive/"selection.json")
    result = load(archive/"results.json")
    control = load(archive/"controls.json")
    fingerprint = sha256(archive/"selection.json")
    if result["selection_sha256"] != fingerprint or control["selection_sha256"] != fingerprint:
        raise ValueError("The audit must correspond to the locked score configuration")
    return attribution(archive,picked["study"],picked["access"],uncalibrated_rows(picked),result["rows"],control["rows"])


def selection(root, output, options):
    """Select the decoder family per protocol using only its locked validation score."""
    output.mkdir(parents=True, exist_ok=False)
    sources=[(folder,load(folder/"selection.json")) for folder in options]
    study=sources[0][1]["study"]
    if any(info["study"] != study or info.get("criterion") != "lift" or info["access"] != "shared"
           for _,info in sources):
        raise ValueError("Recipes must share the same validation criterion and subject access")
    folds=sources[0][1].get("selected_by_fold")
    tasks=tuple(folds) if folds is not None else ("official",)
    chosen={}
    for task in tasks:
        pool = [(str(folder),info["selected_by_fold"][task],info["validation_by_fold"][task])
                if folds is not None else (str(folder),info["selected"],info["validation"])
                for folder,info in sources]
        chosen[task]={cell:max(pool,key=lambda src:src[2][cell][str(tuple(src[1][cell]))])[0]
                      for cell in pool[0][1]}
    manifests={str(folder):sha256(folder/"selection.json") for folder,_ in sources}
    write_json(output/"selection.json",dict(study=study,judge="validation only",selected_by_fold=chosen,manifests=manifests))
    result={str(folder):load(folder/"results.json") for folder,_ in sources}
    for k, value in result.items():
        if value["selection_sha256"]!=manifests[k]:
            raise ValueError("Test scores do not match the selected validation manifest")
    rows=[row for key, value in result.items() for row in value["rows"] if chosen[row["task"]][row["cell"]]==key]
    summaries={cell:interval(values) for cell,values in mean_cells(rows,"top1").items()}
    write_json(output/"results.json",dict(config=dict(study=study,objective="corrected",subject_access="shared"),
                                         rows=rows,summary=summaries))
    reference = load(root/"gallery_enigma_fp32_v2"/study/"results.json")
    before, after = (mean_cells(records, "top1") for records in (reference["rows"], rows))
    quality = list(report(root,study,output/"results.json",None))
    for row in quality:
        cell=f"{row['width']}/{row['protocol']}"
        against=interval(differences(before[cell],after[cell]))
        row.update(enigma_top1=reference["summary"][cell]["mean"], enigma_delta=against["mean"],
                   enigma_ci_low=against["ci95"][0],enigma_ci_high=against["ci95"][1])
    baseline_rows, control_rows = [], []
    for folder, info in sources:
        key = str(folder)
        audit = load(folder/"controls.json")
        if audit["selection_sha256"] != manifests[key]:
            raise ValueError("Selected audit does not match the validation manifest")
        baseline_rows.extend(r for r in uncalibrated_rows(info)
                             if chosen[r["task"]][f"{r['k']}/{r['protocol']}"]==key)
        control_rows.extend(r for r in audit["rows"] if chosen[r["task"]][r["cell"]]==key)
    return quality, attribution(output,study,"shared",baseline_rows,rows,control_rows)


def adaptation_rows(root):
    routes = (("things", "gallery_evidence_joint_things_v2/corrected", "gallery_evidence_joint_things_v2/adapted"),
              ("things", "gallery_evidence_joint_things_v2/uniform", "gallery_evidence_joint_things_v2/uniform-adapted"),
              ("alljoined", "decoupled_joint_alljoined_v1/corrected", "decoupled_adapt_v1/alljoined"),
              ("orha", "decoupled_joint_orha_v1/corrected", "decoupled_adapt_v1/orha"))
    for study, base, adapted in routes:
        before, after = (mean_cells(load(root/directory/"results.json")["rows"], "top1")
                         for directory in (base,adapted))
        for cell in before:
            comparison=interval(differences(before[cell], after[cell]))
            yield dict(study=study, before=base, after=adapted, cell=cell,
                       parent_top1=np.mean(list(before[cell].values())), adapted_top1=np.mean(list(after[cell].values())),
                       delta=comparison["mean"], ci_low=comparison["ci95"][0], ci_high=comparison["ci95"][1])


def adaptation_repeat_rows(root):
    prefix=root/"gallery_evidence_joint_things_v2"
    for objective, recipe in (("corrected","adapted"),("uniform","uniform-adapted")):
        original=load(prefix/recipe/"results.json")
        changed=load(prefix/f"{objective}-no-repeats"/"results.json")
        omit={"out","repeat_mix","reserve_repeat_draws"}
        if {k:v for k,v in original["config"].items() if k not in omit} != {
                k:v for k,v in changed["config"].items() if k not in omit}:
            raise ValueError("THINGS joint repeat ablation uses inconsistent settings")
        before,after=(mean_cells(run["rows"],"top1") for run in (original,changed))
        for cell in before:
            star=interval(differences(before[cell],after[cell]))
            yield dict(objective=objective,cell=cell,before=np.mean(list(before[cell].values())),
                    after=np.mean(list(after[cell].values())),delta=star["mean"],
                    ci_low=star["ci95"][0],ci_high=star["ci95"][1])


def training_rows(root):
    for study in STUDIES:
        record=load(root/"gallery_intervention_v2"/study/"results.json")
        for pair, cells in record["paired"].items():
            candidate, control=pair.split(" vs ")
            for cell, stat in cells.items():
                yield dict(study=study, candidate=candidate, control=control, cell=cell,
                    before=record["summary"][f"{control}/{cell}"]["mean"],
                    after=record["summary"][f"{candidate}/{cell}"]["mean"],
                    delta=stat["mean"], ci_low=stat["ci95"][0], ci_high=stat["ci95"][1])
        extra=load(root/"gallery_repeat_control_v2"/study/"results.json")
        if extra["parent_sha256"] != record["parent_sha256"] or extra["config"] != record["config"]:
            raise ValueError("Repeat ablation must match the uniform parent's data and optimization budget")
        target=mean_cells([r for r in record["rows"] if r["arm"]=="uniform"],"top1")
        control=mean_cells(extra["rows"],"top1")
        for cell in target:
            paired=interval(differences(control[cell],target[cell]))
            yield dict(study=study,candidate="uniform",control="uniform-no-repeats",cell=cell,
                       before=np.mean(list(control[cell].values())),after=np.mean(list(target[cell].values())),
                       delta=paired["mean"],ci_low=paired["ci95"][0],ci_high=paired["ci95"][1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).parent/"results")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    root=args.root
    args.out.mkdir(parents=True,exist_ok=False)
    audits, calibration=[], []
    for label in ("evidence_calibration_v2","evidence_calibration_lift_v2","evidence_location_scale_v2",
                  "evidence_calibration_minimal_v2","evidence_fold_local_v2","evidence_fold_scale_v2",
                  "evidence_no_repeats_v2"):
        for entry in sorted((root/label).glob("*/controls.json")):
            audits.extend(normalize_audit(entry.parent))
            scored=load(entry.parent/"results.json")
            components={cell: {"without-normalization": stat, **scored.get("selected_component_ablations",{}).get(cell,{})}
                        for cell,stat in scored["paired_against_unnormalized"].items()}
            for cell, controls in components.items():
                calibration.extend(dict(run=str(entry.parent),study=scored["config"]["study"],cell=cell,component=name,
                     delta=stat["mean"], ci_low=stat["ci95"][0], ci_high=stat["ci95"][1]) for name,stat in controls.items())
    export(args.out/"attribution_controls.csv",audits)
    export(args.out/"calibration_ablations.csv",calibration)
    export(args.out/"adaptation_ablations.csv",list(adaptation_rows(root)))
    export(args.out/"training_ablations.csv",list(training_rows(root)))
    export(args.out/"joint_things_repeat_ablations.csv",list(adaptation_repeat_rows(root)))
    within=(root/"evidence_calibration_v2/within-things",root/"evidence_location_scale_v2/within-alljoined",
            root/"evidence_fold_local_v2/within")
    export(args.out/"within_comparison.csv",[row for study, src in zip(STUDIES,within,strict=True)
                                             for row in report(root,study,src/"results.json",None)])
    final, selected_controls = [], []
    for study in STUDIES:
        options = ([root/library/mode for library in ("evidence_fold_local_v2","evidence_fold_scale_v2")
                    for mode in ("corrected","uniform")] if study=="orha" else
                   [root/"evidence_calibration_lift_v2"/study,root/"evidence_calibration_minimal_v2"/study,
                    root/"evidence_location_scale_v2"/f"shared-{study}"])
        if study=="things":
            options.extend(root/"evidence_no_repeats_v2"/case for case in ("corrected","uniform"))
        elif study=="orha":
            options.append(root/"evidence_no_repeats_v2/orha")
        results, controls = selection(root,args.out/study,options)
        final.extend(results)
        selected_controls.extend(controls)
    export(args.out/"comparison.csv",final)
    export(args.out/"selected_attribution.csv",selected_controls)


if __name__=="__main__":
    main()
