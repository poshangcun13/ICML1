
"""Generate the manuscript displays from frozen local experiment records."""
from collections import defaultdict
from pathlib import Path
import csv
import json
from statistics import mean

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
RESULTS = PAPER.parent / "research" / "rsvp_benchmark" / "results"
STUDIES = ("things", "alljoined", "orha")
NAMES = ("THINGS-EEG2", "Alljoined-1.6M", "ORHA")
POOLS = ("official", "official", "held_folds")
RUNS = ("things_v1", "alljoined_v2", "orha_v2")
PROTOCOLS = ("Random", "Target-Hard", "Balanced-Hard", "Symmetric-Hard")
BLUE, ORANGE, GRAY = "#0072B2", "#B84B00", "#626872"

(PAPER / "tables").mkdir(parents=True, exist_ok=True)


def load(run, file="results.json"):
    return json.loads((RESULTS / run / file).read_text(encoding="utf-8"))


def verify_gallery_pairs():
    shared = {}
    for study, run in zip(STUDIES, RUNS):
        tasks = ("fold-1", "fold-2", "fold-3", "fold-4") if study == "orha" else ("official",)
        for task in tasks:
            for width in (4, 8):
                path = RESULTS / f"four_gallery_protocols_{run}" / f"{task}_k{width}_galleries.npz"
                with np.load(path, allow_pickle=False) as archive:
                    names = archive["protocol_names"].tolist()
                    anchor = names.index("Target-Hard")
                    balanced = names.index("Balanced-Hard")
                    for field in ("groups", "probabilities"):
                        np.testing.assert_array_equal(archive[f"{anchor}_{field}"],
                                                      archive[f"{balanced}_{field}"])
                    np.testing.assert_allclose(archive[f"{balanced}_target_weights"], 1/width)
                    if study != "orha":
                        fields = ("candidate_ids", f"{anchor}_groups", f"{anchor}_probabilities")
                        if study == "things":
                            shared[width] = [archive[field] for field in fields]
                        else:
                            for field, reference in zip(fields, shared[width]):
                                np.testing.assert_array_equal(archive[field], reference)


def table(name, rows):
    text = "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n\\bottomrule\n"
    (PAPER / "tables" / f"{name}.tex").write_text(text, encoding="utf-8")


def paired(values):
    values = np.asarray(values)
    rng = np.random.default_rng(20261124)
    draws = rng.multinomial(len(values), np.full(len(values), 1/len(values)), size=12000)
    return [100*values.mean(), *(100*np.quantile(draws@values/len(values), [.025, .975]))]


def reversal(run, pool, width):
    values = defaultdict(dict)
    for subject, seed, task, shot, k, policy, model, metrics in load(run, "rows.json"):
        family = "held_folds" if task.startswith("fold-") else task
        if (family, shot, k) == (pool, "k1", width) and model in ("NEAR + DreamSim", "NEAR+Center"):
            values[subject, seed, task, policy][model] = metrics["top1"]
    by_subject = defaultdict(list)
    for (subject, _, _, policy), models in values.items():
        by_subject[policy, subject].append(models["NEAR+Center"] - models["NEAR + DreamSim"])
    return {policy: paired([np.mean(by_subject[policy, s])
                           for s in sorted({i for _, i in by_subject})]) for policy in PROTOCOLS}


def reversal_and_baselines(runs):
    rows = []
    scores = []
    averaged_scores = []
    for i, (name, run, pool, data) in enumerate(zip(NAMES, runs, POOLS, DATA)):
        for width in (4, 8):
            variants = reversal(run, pool, width)
            a, b = (variants[p] for p in PROTOCOLS[1:3])
            rows.append([name, width, *[f"{m:+.2f} [{l:+.2f}, {u:+.2f}]" for m,l,u in (a,b)]])
            single = data["metrics"][pool]["k1"][str(width)]
            before = single["NEAR + DreamSim"]["top1"]
            after = single["NEAR+Center"]["top1"]
            pairs = []
            for policy in PROTOCOLS:
                value = rf"\({100*before[policy]['mean']:.2f}\to {100*after[policy]['mean']:.2f}\)"
                if policy == "Target-Hard":
                    value = value.replace(r"\(", r"\(\boldsymbol{").replace(r"\)", r"}\)")
                pairs.append(value)
            scores.append([name, width, *pairs])
            averaged = data["metrics"][pool]["k4"][str(width)]["NEAR + DreamSim"]["top1"]
            averaged_scores.append([name, width, *[f"{100*averaged[p]['mean']:.2f}" for p in PROTOCOLS]])
    table("reversal", rows)
    table("protocol_accuracy", scores)
    table("protocol_accuracy_averaged", averaged_scores)


def learned():
    key = "rotation_learned_directed_minus_calibrated_eeg_nll"
    experiments = [load(f"calibrate_gallery_shortcut_{part}")["datasets"]
                   for part in ("discovery", "reversal")]
    rows = []
    for i, name in enumerate(NAMES):
        findings = []
        for data in experiments:
            d = data[name]
            stats = d["metrics"]["nll"][key]
            findings.append(f"{stats['top1']:+.3f} [{stats['ci95'][0]:+.3f}, {stats['ci95'][1]:+.3f}]")
        rows.append([name, *findings])
    table("learned", rows)


def model_panel():
    models = ("NeuroBridge", "AlignVis (NICE + DreamSim)", "ViEEG + RN50",
              "UBP (RN50)", "DeepConvNet", "AVDE retrieval (LaBraM)", "EEGNet", "ShallowConvNet")
    all_rows = []
    groups = {}
    for study, name, pool in zip(STUDIES, NAMES, POOLS):
        if study == "things":
            data = load("gallery_causal_things_v2", "rows.json")
            raw = defaultdict(list)
            for subject, seed, task, space, width, model, policy, score in data:
                if task == pool and model in models and policy in PROTOCOLS:
                    raw[space, width, model, policy].append(score)
            for (space, width, model, policy), scores in raw.items():
                groups[name, space, width, "k1", model, policy] = np.mean(scores)
            random_scores = defaultdict(list)
            file = PAPER / "tables" / "things_random_replay.json"
            for row in json.loads(file.read_text(encoding="utf-8")):
                random_scores[row["width"], row["model"]].append(row["top1"])
            assert set(random_scores) == {(width, model) for width in (4, 8) for model in models}
            for (width, model), scores in random_scores.items():
                assert len(scores) == 20
                groups[name, "DreamSim", width, "k1", model, "Random"] = np.mean(scores)
            extra = load("gallery_panel_multishot_v1")["metrics"][pool]
            for shot, widths in extra.items():
                for k, configs in widths.items():
                    for model, result in configs.items():
                        if model in models:
                            for policy, stats in result["top1"].items():
                                if policy in (*PROTOCOLS, "Full"):
                                    groups[name, "DreamSim", int(k), shot, model, policy] = stats["mean"]
        else:
            data = load(f"gallery_external_{study}_v1")["metrics"]
            for space, tasks in data.items():
                for shot, widths in tasks[pool].items():
                    for k, configs in widths.items():
                        for model, result in configs.items():
                            if model not in models:
                                continue
                            for policy in (*PROTOCOLS, "Full"):
                                stats = result["top1"].get(policy)
                                if stats is not None:
                                    groups[name, space, int(k), shot, model, policy] = stats["mean"]
    for key, val in groups.items():
        all_rows.append([*key, val])
    with (PAPER / "tables" / "model_protocol_panel.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset","vision","K","shot","model","protocol","top1"])
        writer.writerows(all_rows)
    display, extended = [], []
    for name in NAMES:
        for model in models:
            values = []
            for width in (4, 8):
                for policy in PROTOCOLS:
                    value = groups[name, "DreamSim", width, "k1", model, policy]
                    values.append(f"{100*value:.2f}")
            display.append([name, model.split(" (")[0], *values])
            keys = [(8, "k4", policy) for policy in PROTOCOLS[1:]]
            keys.extend((16 if name == "ORHA" else 200, shot, "Full") for shot in ("k1", "k4"))
            points = [groups.get((name, "DreamSim", width, shot, model, policy))
                      for width, shot, policy in keys]
            extended.append([name, model.split(" (")[0],
                             *[f"{100*x:.2f}" if x is not None else "--" for x in points]])
    table("model_panel", display)
    table("model_multishot", extended)


def tex_panel(title, headers, rows, *, scale_to_fit=False):
    columns = "l" + "r" * (len(headers) - 1)
    if scale_to_fit:
        begin = rf"\adjustbox{{max width=\linewidth}}{{\begin{{tabular}}{{@{{}}{columns}@{{}}}}"
        end = r"\bottomrule\end{tabular}}"
    else:
        begin = rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}"
        end = r"\bottomrule\end{tabular*}"
    return "\n".join([
        begin,
        r"\toprule",
        rf"\multicolumn{{{len(headers)}}}{{@{{}}l}}{{\textbf{{{title}}}}} \\",
        " & ".join(headers) + r" \\ \midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        end,
    ])


def write_panels(name, panels, note, spacing=4):
    body = "\n\\par\\medskip\n".join(panels)
    content = "\n".join([rf"\setlength{{\tabcolsep}}{{{spacing}pt}}", body, r"\par\smallskip",
                        rf"\parbox{{\linewidth}}{{\footnotesize {note}}}", ""])
    (PAPER / "tables" / f"{name}.tex").write_text(content, encoding="utf-8")


def crossmodal_tables():
    """Combine the four cross-modal analyses into two manuscript tables."""
    run = "crossmodal_audit_20261126"
    studies = (("coco", "COCO 2017 val", 5000, 25014),
               ("flickr30k", "Flickr30k", 1000, 5000),
               ("flickr8k_audio", "Flickr8k Audio", 1000, 5000))
    models = ("clip_b32", "clip_b16", "siglip", "mobileclip2", "wav2clip")
    hard, balanced = "Target-Hard", "Balanced-Hard"
    matched_hard, matched_balanced = "Matched Target-Hard", "Matched Balanced-Hard"
    protocols = ("Random", hard, balanced, matched_hard, matched_balanced)
    gallery_rows, matched_rows, score_rows, rank_rows = [], [], [], []

    def top1(value):
        return f"{100 * value:.2f}"

    def transition(before, after):
        return rf"${before}\to{after}$"

    def score_gap(gap):
        return transition(f"{100 * gap['raw']:+.2f}", f"{100 * gap['fused']:+.2f}")

    for dataset, name, count, queries in studies:
        record = load(run, f"{dataset}.json")
        assert (record["total_images"], record["total_queries"]) == (count, queries)
        if dataset == "flickr8k_audio":
            assert record["audio_source"] == "MIT archive (official MD5 verified)"
        for width in (4, 8):
            result = record["widths"][str(width)]
            geometry = result["geometry"]
            scores = result["models"]
            row = [name, str(width)]
            gallery_rows.append(row + [top1(geometry[p]["centrality_top1"]) for p in protocols])
            matched = result["matched_panel_gap"]
            original_tv = geometry[hard]["target_frequency_tv_vs_balanced"]
            matched_tv = geometry[matched_hard]["target_frequency_tv_vs_balanced"]
            lo, hi = matched["gain_difference_ci"]
            matched_rows.append(row + [transition(f"{original_tv:.4f}", f"{matched_tv:.4f}"),
                f"{geometry['Random']['mean_gallery_similarity']:.4f} / "
                f"{geometry[matched_hard]['mean_gallery_similarity']:.4f}",
                score_gap(matched),
                f"{100 * matched['gain_difference']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"])
            raw_to_fused = [transition(*(top1(mean(s[p][rule] for s in scores.values()))
                                          for rule in ("raw", "fused"))) for p in (hard, balanced)]
            score_rows.append(row + raw_to_fused + [score_gap(result["original_panel_gap"])])
            model_pairs = [" / ".join(top1(scores[m][p]["raw"]) for p in (hard, balanced))
                           if m in scores else "--" for m in models]
            rank_rows.append(row + model_pairs + [f"{result['original_ranking']['kendall_tau']:.3f}"])

    common = ("Dataset", "$K$")
    gallery = tex_panel(r"(a) Gallery-only Top-1 (\%)",
                    (*common, "Random", "TH", "BH", "Matched TH", "Matched BH"), gallery_rows)
    matched = tex_panel(r"(b) Matched target frequencies",
                    (*common, "Target TV", "Similarity", "Protocol gap (pp)", r"Gap change [95\% CI] (pp)"),
                    matched_rows)
    scoring = tex_panel(r"(a) Mean model Top-1 (\%)",
                    (*common, "TH", "BH", "Protocol gap (pp)"), score_rows)
    ranking = tex_panel(r"(b) Frozen models Top-1 (\%, TH / BH)",
                    (*common, "CLIP B/32", "CLIP B/16", "SigLIP", "MobileCLIP2", "Wav2CLIP", r"Kendall $\tau$"),
                    rank_rows, scale_to_fit=True)

    notes = {
        "crossmodal_gallery": (gallery, matched, r"TV is total variation of the target marginals. The gap is TH minus BH."),
        "crossmodal_models": (scoring, ranking, r"Equal model weights. Dashes mark unavailable tasks."),
    }
    for name, (first, second, note) in notes.items():
        write_panels(name, (first, second), note)



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate numerical table bodies, without training.")
    parser.add_argument("section", choices=("protocols", "panel", "crossmodal", "calibrator"))
    args = parser.parse_args()
    if args.section == "protocols":
        DATA = [load(f"four_gallery_protocols_{run}") for run in RUNS]
        verify_gallery_pairs()
        reversal_and_baselines([f"four_gallery_protocols_{run}" for run in RUNS])
    elif args.section == "panel":
        model_panel()
    elif args.section == "crossmodal":
        crossmodal_tables()
    else:
        learned()
