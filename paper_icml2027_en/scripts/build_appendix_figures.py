"""Rebuild ICML Figures 7–11 and 13 from archived scores.

Run from the project root. Requires NumPy, Matplotlib, PyMuPDF, Times New
Roman and Ghostscript (including the TeX Live rungs wrapper).
Use --out for all six PDFs, or --only 8 --output tradeoff.pdf for one.
"""
import argparse
import csv
import json
import hashlib
from itertools import combinations
import shutil
import subprocess
import warnings
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pymupdf as pdf

WIDTH = 486
BLUE, ORANGE = "#1E76B3", "#D45E00"
DARK = "#191919"
TH, BH = "Target-Hard", "Balanced-Hard"
SH, MULTI = "Symmetric-Hard", "Symmetric-Hard (multi-space)"
CM = "Coverage-maximin"
COHORTS = ("THINGS", "Alljoined", "ORHA")
STUDIES = ("things", "alljoined", "orha")
TRANSFER = ("coco", "flickr30k", "flickr8k_audio")
POOLS = ("COCO", "Flickr30k", "Flickr8k")
EVIDENCE = "gallery_evidence_refined_v2"
MODELS = ("clip_b32", "clip_b16", "siglip", "mobileclip2", "wav2clip")
TEAL, GRAY, PURPLE = "#01876d", "#707070", "#8756a2"
STYLE = {"font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8.9,
         "axes.titleweight": "normal", "axes.titlepad": 3.2, "axes.labelpad": 2,
         "axes.linewidth": .56, "axes.axisbelow": True, "axes.facecolor": "white",
         "xtick.labelsize": 7.75, "ytick.labelsize": 7.75,
         "pdf.fonttype": 42, "axes.unicode_minus": True}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def interval(values):
    """Paired participant bootstrap after within-participant fold averaging."""
    n = len(values)
    weights = np.random.default_rng(20261124).multinomial(n, np.full(n, 1/n), size=12000) / n
    return values.mean(axis=0), np.quantile(weights @ values, [.025, .975], axis=0)


def axes_style(ax, title):
    ax.set_title(title)
    ax.tick_params(length=2.1, width=.53, pad=1.8)
    ax.grid(axis="y", ls=":", color="#c1c1c1", lw=.41)


def legend(fig, handles, labels, **kw):
    fig.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False,
               borderpad=0, borderaxespad=.27, handletextpad=.41, handlelength=1.5,
               columnspacing=1.55, fontsize=8.25, **kw)


def read(root, path):
    return json.loads((root / path).read_text(encoding="utf-8-sig"))


def paired(root, study):
    """Collect held-out subject scores for the original row-matched comparisons."""
    folder = root / EVIDENCE
    comparisons = {int(r["width"]): r for r in csv_rows(folder/"comparison.csv")
                   if r["study"] == study and r["protocol"] in (CM, "Full")}
    adapt, = [r for r in csv_rows(folder/"adaptation_ablations.csv")
              if r["study"] == study and r["cell"] == "0/Full" and r["before"].endswith("/corrected")]

    def participants(rows, k, reference=None):
        access = defaultdict(list)
        for r in rows:
            if r["k"] == k and r["protocol"] == (CM if k else "Full"):
                score = r["top1"] if reference is None else r["top1"][reference]
                access[str(r["person"])].append(score)
        return {p: np.mean(v) for p, v in access.items()}

    def compare(x, y, row, names):
        assert x.keys() == y.keys() and len(x) == (41 if study == "orha" else 10)
        delta = 100 * np.array([y[p]-x[p] for p in x])
        mean, ci = interval(delta)
        check = [100*float(row[q]) for q in ("delta", *names)]
        np.testing.assert_allclose([mean, *ci], check, atol=1e-9, rtol=0)
        return delta, mean, ci

    old = read(root, f"gallery_decoder_round1_{study}_v1/results.json")["rows"]
    new = read(folder, f"{study}/results.json")["rows"]
    results = []
    for k in (4, 8, 0):
        row = comparisons[k]
        results.append(compare(participants(old, k, row["reference"]), participants(new, k),
                               row, ("paired_ci_low", "paired_ci_high")))
    before, after = [participants(read(root, adapt[key]+"/results.json")["rows"], 0)
                     for key in ("before", "after")]
    results.append(compare(before, after, adapt, ("ci_low", "ci_high")))
    return results


def calibration(root):
    data = csv_rows(root/EVIDENCE/"selected_attribution.csv")
    lookup = {(r["study"], r["cell"]): r for r in data}
    result = []
    for k in (4, 8):
        rows = []
        for name in STUDIES:
            for arm in (TH, BH):
                record = lookup[name, f"{k}/{arm}"]
                scores = 100 * np.array([[float(record[f"{v}_{t}"]) for t in
                                          ("delta", "ci_low", "ci_high")] for v in
                                          ("intact", "independent", "query_gain")])
                np.testing.assert_allclose(scores[0,0]-scores[1,0], scores[2,0], atol=1e-9)
                assert np.all((scores[:,1] <= scores[:,0]+1e-10) & (scores[:,2] >= scores[:,0]-1e-10))
                if arm == BH:
                    np.testing.assert_allclose(scores[1], 0, atol=1e-9)
                rows.append(scores)
        result.append(rows)
    return np.array(result)


def reductions(root):
    """Pool-level ETG, per-model BEE and their published, matched means."""
    results = []
    for name in TRANSFER:
        record = read(root, f"crossmodal_coverage_etg_final/{name}/results.json")
        assert record["query_budget"] == 32 and record["galleries_per_budget_query"] == 16
        assert len(record["pools"]) == (5 if name == "coco" else 1)
        models = record["models"]
        assert models == list(MODELS[:len(models)])
        row = {}
        for k in (4, 8):
            for ref in (SH, MULTI):
                left, right = [f"{ref} matched / {m}" for m in (ref, CM)]
                pools = []
                for pool in record["pools"]:
                    metrics = pool[str(k)]["metrics"]
                    a, b = metrics[left], metrics[right]
                    assert abs(a["robust_mean_similarity"]-b["robust_mean_similarity"]) < 1e-7
                    pools.append(a["easy_target_gap"]-b["easy_target_gap"])
                table = record["summary"][str(k)]
                a, b = table[left], table[right]
                assert a["fixed_candidate_logits"] == b["fixed_candidate_logits"] == 32*16*k
                key = "fixed_budget_bee_pp"
                per_model = [a["per_model"][m][key]-b["per_model"][m][key] for m in models]
                mean_etg, mean_bee = a["easy_target_gap"]-b["easy_target_gap"], a[key]-b[key]
                np.testing.assert_allclose([np.mean(pools), np.mean(per_model)], [mean_etg, mean_bee],
                                           atol=1e-10, rtol=0)
                row[k, ref] = (np.array(pools), np.array(per_model))
        results.append(row)
    return results


def ranks_and_gaps(root):
    paths=['gallery_causal_things_v2/results.json']
    ranks=[read(root,paths[0])['requested_model_comparison']['8']['rankings']]
    examples=[]
    for study,caption in (('alljoined','Alljoined'),('orha','ORHA')):
        directory=f'gallery_external_{study}_v1/'
        paths.extend([directory+'results.json',directory+'rows.json'])
        record=read(root,paths[-2])['rankings']['DreamSim']['k1']['8']
        ranks.append(record['ranks'])
        grouped=defaultdict(dict)
        for person,fold,seed,shot,k,protocol,model,score in read(root,paths[-1])['DreamSim']:
            if shot=='k1' and k==8 and protocol in (TH,BH):
                cell=grouped[protocol,model,person]
                assert (fold,seed) not in cell
                cell[fold,seed]=score['top1']
        for pair in record['inversions']:
            if not pair['supported']: continue
            u,v=pair['model_a'],pair['model_b']
            people=sorted(p for arm,m,p in grouped if arm==TH and m==u)
            gaps,stats=[],[]
            for arm in (TH,BH):
                row=pair['differences'][arm]
                assert people==sorted(p for a,m,p in grouped if a==arm and m==v)
                d=[]
                for person in people:
                    lhs,rhs=grouped[arm,u,person],grouped[arm,v,person]
                    assert lhs.keys()==rhs.keys()==grouped[TH,u,person].keys()
                    d.append(100*np.mean([lhs[k]-rhs[k] for k in lhs]))
                np.testing.assert_allclose(np.mean(d),100*row['mean'],atol=1e-10)
                assert len(d)==row['participants']
                gaps.append(d)
                stats.append(100*np.array([row['mean'],*row['ci95']]))
            examples.append((caption,u.split()[0],v.split()[0],np.array(gaps),stats))
    assert len(examples)==3
    return ranks, examples


def orha_designs(root):
    paths=['gallery_tail_external_orha_4/design.json','gallery_four_fairness_orha_v1/design.json']
    ref,alt=[read(root,file) for file in paths]
    cert=read(root.resolve().parents[2]/"outputs",'orha4_boundary.json')
    assert cert['folds']==4 and cert['galleries_per_fold']==1820
    for name,digest in cert['inputs'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
        if name not in paths: paths.append(name)
    metrics=['robust_mean_similarity','difficulty_gap','easy_target_gap']
    rows=[]
    for r in (ref,alt):
        assert [case['task'] for case in r['cases']]==[f'fold-{k}' for k in (1,2,3,4)]
        for case in r['cases']:
            m=case['metrics']
            assert case['search_groups']==1820 and m['hard_coverage']==1.
            assert m['frequency_bias']<1e-10 and m['leakage']==0
        fold=np.array([[c['metrics'][k] for k in metrics] for c in r['cases']])
        np.testing.assert_allclose(fold.mean(0), [dict(r['achieved'])[k] for k in metrics],atol=1e-10)
        rows.append(fold)
    means=np.array(rows).mean(axis=1)
    goals=np.array([dict(ref['external_targets'])[k] for k in metrics])
    rho=ref['regret']
    short=(means-goals)*[-1,1,1]
    np.testing.assert_allclose(short[0],rho,atol=3e-6)
    np.testing.assert_allclose(short[1,1:],0,atol=1e-9)
    delta=(rows[1]-rows[0])*1000
    xs,ys=1000*np.array([[pt['tolerance'],pt['shortfall']] for pt in cert['points']]).T
    assert len(xs)==22 and abs(ys[0]*.001+alt['similarity_upper_bound']-goals[0])<2e-7
    return delta, means, goals, rho, xs, ys


def crossmodal(root):
    paths=[]
    top=[];gap=[];individual=[];intervals=[]
    modelnames=['clip_b32','clip_b16','siglip','mobileclip2','wav2clip']
    for name in ['coco','flickr30k','flickr8k_audio']:
        paths.append('crossmodal_audit_20261126/'+name+'.json')
        store=read(root,paths[-1])['widths']
        for k in (4,8):
            rec=store[str(k)]
            geo=rec['geometry']
            mt,mb='Matched '+TH,'Matched '+BH
            assert geo[mt]['target_frequency_tv_vs_balanced']<1e-10
            assert all(abs(geo[a]['centrality_top1']-1/k)<1e-10 for a in (BH,mb))
            top.append([100*geo[a]['centrality_top1'] for a in (BH,TH,mt)])
            stats=rec['matched_panel_gap']
            gap.append([stats['raw']*100,stats['fused']*100])
            fits=rec['models']
            assert set(fits)==set(modelnames[:5 if name=='flickr8k_audio' else 4])
            cmp=np.array([[100*(fits[m][mt][j]-fits[m][mb][j]) for j in ('raw','fused')]
                          for m in modelnames if m in fits])
            np.testing.assert_allclose(cmp.mean(axis=0),gap[-1],atol=1e-10)
            individual.append(cmp[:,1]-cmp[:,0])
            intervals.append(100*np.array([stats['gain_difference'],*stats['gain_difference_ci']]))
            np.testing.assert_allclose(np.mean(individual[-1]),intervals[-1][0],atol=1e-10)
    return np.array(top), np.array(gap), individual, np.array(intervals)


def symbol(c, marker, filled=True, size=4):
    return Line2D([], [], marker=marker, color=c, ls="", mew=.75,
                  ms=size, mfc=c if filled else "white")


def figure7(root):
    rankings, examples = ranks_and_gaps(root)
    fig = plt.figure(figsize=(WIDTH/72, 168/72))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.01, 1.94), left=.122, right=.990,
                            top=.787, bottom=.14, wspace=.137)
    left = grid[0].subgridspec(1, 3, wspace=.135)
    right = grid[1].subgridspec(1, 3, wspace=.095)
    models = rankings[0][TH]
    y = np.arange(len(models))
    for i, (cohort, ranks) in enumerate(zip(COHORTS, rankings)):
        ax = fig.add_subplot(left[i])
        a, b = np.array([[ranks[arm].index(m)+1 for m in models] for arm in (TH, BH)])
        # There are no tied ranks within either protocol.
        assert sorted(a) == sorted(b) == list(range(1, 9))
        inversions = sum((a[u]-a[v])*(b[u]-b[v]) < 0 for u, v in combinations(y, 2))
        tau = 1 - inversions/14
        assert inversions == (1,7,7)[i]
        axes_style(ax, cohort)
        ax.set_title(cohort, fontsize=8.1)
        ax.set(xlim=(.3,8.7), ylim=(7.55,-.55), xticks=(1, 4, 8), yticks=y)
        ax.set_yticklabels([m.split()[0] for m in models], fontsize=7.8)
        ax.set_xlabel(f"τ = {tau:.3f}", labelpad=1.8)
        ax.tick_params(axis="y", labelleft=not i, left=not i)
        stay = a == b
        ax.hlines(y, a, b, lw=.95, color="#848484")
        ax.plot(a[~stay], y[~stay], "s", ms=3.35, mew=.45, color=ORANGE)
        ax.plot(b[~stay], y[~stay], "o", ms=3.6, mew=.4, color=BLUE)
        ax.plot(a[stay], y[stay], "D", ms=3.3, mew=.7, mfc="white", color=DARK)
        if i == 1:
            ax.text(.5, 1.092, "(a) Model ranks", ha="center", va="bottom",
                    transform=ax.transAxes, fontsize=8.4)
    for j, (cohort, first, second, scores, stats) in enumerate(examples):
        ax = fig.add_subplot(right[j])
        axes_style(ax, f"({'bcd'[j]}) {cohort}")
        ax.set_title(f"({'bcd'[j]}) {cohort}\n{first} − {second}", fontsize=7.75)
        ax.set(xlim=(-.55,1.55), ylim=(-4.3,4.3), yticks=[-4,-2,0,2,4])
        ax.set_xticks([0,1], ["TH","BH"])
        if j == 0:
            ax.set_ylabel("Top-1 gap (pp)")
        else:
            ax.tick_params(labelleft=False)
        ax.axhline(0, color=GRAY, lw=.65, ls="--")
        ax.plot([0,1], scores, lw=.48, color="#85898f", alpha=.54 if j<2 else .36)
        for t, (color, marker, offset) in enumerate(((ORANGE,"s",-.30),(BLUE,"o",.30))):
            m, lo, hi = stats[t]
            ax.plot(np.full(scores.shape[1], t), scores[t], marker, ms=2.9,
                    color=color, alpha=.72, mew=.28, mec="white", zorder=3)
            ax.errorbar(t+offset, m, yerr=[[m-lo],[hi-m]], color=color, fmt=marker, ms=4.6,
                        lw=1, capsize=2.7, mew=.88, zorder=4)
            ax.text(t, -.13, f"{m:+.2f}".replace("-", "−"), va="top", ha="center",
                    fontsize=7.8, transform=ax.get_xaxis_transform())
    legend(fig, [symbol(ORANGE,"s"), symbol(BLUE,"o"), symbol(DARK,"D",False),
                 Line2D([],[],color="#888",lw=.65)],
           ["Target-Hard (TH)", "Balanced-Hard (BH)", "Same rank", "Participant"],
           bbox_to_anchor=(.5,1))
    return fig


def figure8(root):
    delta, means, goals, rho, x, y = orha_designs(root)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH/72, 154/72))
    fig.subplots_adjust(left=.029, right=.993, bottom=.22, top=.831, wspace=.203)
    labels = ("(a) Similarity ΔS", "(b) Disparity ΔD", "(c) Easy-target ΔETG")
    for j, (ax, name, ylims) in enumerate(zip(axes, labels, [(-10,6),(-34,27),(-17,3)])):
        axes_style(ax,name)
        col = delta[:, j]
        gain = col * (1 if not j else -1) > 0
        ax.axhline(0, color=DARK, lw=.63)
        ax.set(xlim=(.45,4.55), ylim=ylims, xticks=range(1,5), xlabel="Fold")
        ax.set_yticks([[-8,-4,0,4],[-30,-20,-10,0,10,20],[-15,-10,-5,0]][j])
        for idx, (v, better) in enumerate(zip(col, gain),1):
            c = BLUE if better else ORANGE
            ax.bar(idx, v, width=.64, lw=.68, ec=c, fc=mpl.colors.to_rgba(c,.70))
            ax.annotate(f"{v:+.1f}".replace("-","−"), (idx,v), ha="center",
                        va="bottom" if v > 0 else "top", fontsize=7.45,
                        xytext=(0,1.4 if v > 0 else -1.5), textcoords="offset points")
        avg = ax.axhline(col.mean(), ls="--", color=DARK, lw=.8)
    ax = axes[3]
    axes_style(ax,"(d) Similarity shortfall")
    ax.set(xlim=(-.65,20.65), ylim=(5.5,15.8), xticks=[0,5,10,15,20],
           yticks=range(6,16,2), xlabel="Tolerance t")
    diag, = ax.plot([5.5,15.8],[5.5,15.8], ls=":", lw=1, color=DARK)
    ax.plot(x, y, "-o", ms=2.7, color=BLUE, mfc="white", lw=1, mew=.7)
    i = np.argmin(abs(x-y))
    assert abs(x[i]-1000*rho)<1.e-6
    ax.plot(x[i],y[i],"D", ms=4.2, color=ORANGE, zorder=4)
    ax.annotate(f"{y[i]:.2f}", (x[i],y[i]), xytext=(-8,-5), textcoords="offset points",
                ha="right", va="top", fontsize=7.8)
    legend(fig, [Patch(color=BLUE,alpha=.75), Patch(color=ORANGE,alpha=.75), avg,
                 diag, symbol(ORANGE,"D")],
           ["Improvement", "Deterioration", "Four-fold mean", "y = t", "Minimax"])
    # Report unscaled S, D, ETG and similarity shortfall in the original order.
    for mid, label, vals in zip((1/6, .5, 5/6), ("Threshold", "Minimax", "D, ETG first"),
                                (goals, *means)):
        line = "   ".join([label, *(f"{v:.4f}" for v in vals), f"{goals[0]-vals[0]:.4f}"])
        fig.text(mid, .041, line, va="center", ha="center", fontsize=7.45)
    return fig


def groups(ax, ticks, names=POOLS):
    x = np.array([0,1,2.36,3.36,4.72,5.72])
    ax.set_xlim(-.6, 6.32)
    ax.set_xticks(x, ticks*3)
    for mid in (1.68,4.04):
        ax.axvline(mid, color="#c6c6c6", lw=.48, zorder=0)
    for pos, label in zip(x[::2]+.5, names):
        ax.annotate(label, (pos,0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0,-12.7), textcoords="offset points",
                    ha="center", va="top", fontsize=7.5)
    return x


def figure9(root):
    return plot9(*crossmodal(root))


def plot9(top, gap, individuals, summaries):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH/72, 172/72))
    fig.subplots_adjust(left=.029, right=.994, top=.769, bottom=.133, wspace=.194)
    for ax, name in zip(axes, ("(a) Gallery-only (%)", "(b) TH − BH (pp)",
                               "(c) Model shifts (pp)", "(d) Mean shift (pp)")):
        axes_style(ax, name)
        x = groups(ax, ["4", "8"])
    a,b,c,d = axes
    # Keep the bars lighter than the line and point symbols in the other panels.
    bars = (("#f4f5f6", "#666b70"), ("#99d4c5", TEAL), ("#5598c6", BLUE))
    for j, (fill, edge) in enumerate(bars):
        a.bar(x + (j-1)*.268, top[:,j], width=.24, fc=fill, ec=edge, lw=.48)
    a.set(ylim=(0,88), yticks=range(0,81,20))
    b.axhline(0, color=DARK, lw=.66)
    b.set(ylim=(-11,48), yticks=range(-10,41,10))
    b.vlines(x, gap[:,0], gap[:,1], color="#777777", lw=.94)
    b.plot(x,gap[:,0],"s",color=DARK, mfc="white",mew=.85, ms=4)
    b.plot(x,gap[:,1],"^",color=TEAL, ms=4.7)
    marks = [("o", BLUE),("s",ORANGE),("^",TEAL),("D",PURPLE),("X",DARK)]
    for j, (m, color) in enumerate(marks):
        for idx in range(0,6,2):
            if j >= len(individuals[idx]):
                continue
            ys = [individuals[idx][j],individuals[idx+1][j]]
            c.plot(x[idx:idx+2]+(-.22,-.135,.015,.18,.265)[j], ys, color=color, marker=m,
                   ms=3.55, lw=.72, mec="white", mew=.27)
    c.set(ylim=(31,54),yticks=[32,36,40,44,48,52])
    mu,lo,hi = summaries.T
    d.set(ylim=(37,52.8),yticks=[38,41,44,47,50])
    d.errorbar(x,mu, yerr=[mu-lo,hi-mu],fmt="o",color=BLUE,ms=3.7,lw=1,
               capsize=2.25,mew=.8)
    for j, (pos, value, land) in enumerate(zip(x,mu,hi)):
        d.annotate(f"{value:.2f}",(pos,land),textcoords="offset points",
                   xytext=(0,2),ha="center",va="bottom",fontsize=7.15)
    legend(fig,[Patch(fc=fill, ec=edge, lw=.55) for fill, edge in bars]+[
             symbol(DARK,"s",False),symbol(TEAL,"^")],
           ["Balanced-Hard (BH)", "Target-Hard (TH)", "Matched TH", "Raw", "+ Centrality"])
    legend(fig,[symbol(color, m) for m, color in marks],
           ["CLIP ViT-B/32","CLIP ViT-B/16","SigLIP","MobileCLIP2","Wav2CLIP"],
           bbox_to_anchor=(.5,.925))
    return fig


def figure10(root):
    return plot10(reductions(root))


def plot10(data):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH/72, 168/72))
    fig.subplots_adjust(left=.041, right=.997, bottom=.08, top=.843, wspace=.191)
    for j, ax in enumerate(axes):
        k = (4,8)[j%2]
        metric = "ETG drop" if j < 2 else "BEE drop (pp)"
        axes_style(ax, f"({'abcd'[j]}) {k}-way {metric}")
        ax.set(xlim=(-.54,2.54))
        ax.set_xticks([0,1,2], POOLS, fontsize=7.45)
        for mid in (.5,1.5):
            ax.axvline(mid,color="#ccc",lw=.43,zorder=0)
        if j < 2:
            ax.set(ylim=(0,.135),yticks=[0,.03,.06,.09,.12])
            ax.set_yticklabels(["0","0.03","0.06","0.09","0.12"])
        else:
            ax.set(ylim=(0,1.35),yticks=[0,.3,.6,.9,1.2])
        for r, study in enumerate(data):
            xx = np.array([r-.202,r+.202])
            for arm, (ref, color, marker) in enumerate(((SH,BLUE,"o"),(MULTI,ORANGE,"s"))):
                vals = study[k,ref][j//2]
                avg = vals.mean()
                if j < 2:
                    ax.bar(xx[arm], avg, width=.365, fc=mpl.colors.to_rgba(color,.7),
                           ec=color, lw=.65)
                    offset = np.linspace(-.12,.12,len(vals)) if len(vals)>1 else 0
                    ax.plot(xx[arm]+offset, vals,"o",mfc="white",mec=DARK,mew=.55,ms=2.6)
                else:
                    if arm == 0:
                        pairs = np.stack([vals,study[k,MULTI][1]])
                        ax.plot(xx,pairs,lw=.65,color="#939393",marker=".",ms=3.6)
                        if len(vals)==5:
                            ax.plot(xx,pairs[:,-1],ls="--",color=TEAL,marker="^",ms=3.9,lw=.88)
                        ax.plot(xx,pairs.mean(axis=1),lw=1.2,color=DARK)
                    ax.plot(xx[arm], avg, marker, color=color, mec="white", mew=.37,
                            ms=4.9,zorder=5)
                    higher = max(vals) if arm == 0 else min(avg, min(vals[:4]))
                    ax.annotate(f"{avg:.2f}", (xx[arm],higher), textcoords="offset points",
                                xytext=(0,3.1 if not arm else -4.4), ha="center",
                                va="bottom" if not arm else "top", fontsize=7.4)
    legend(fig, [symbol(BLUE,"o"),symbol(ORANGE,"s"),symbol(DARK,"o",False,3),
                 Line2D([],[],lw=.7,marker=".",color="#888"),
                 Line2D([],[],ls="--",lw=.8,marker="^",ms=3.6,color=TEAL)],
           ["Original SH","Multi-space SH","Image pool","Model","Wav2CLIP"])
    return fig


def figure11(root):
    return plot11(calibration(root))


def plot11(score):
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH/72, 181.42/72))
    fig.subplots_adjust(left=.041,right=.994,bottom=.121,top=.854,wspace=.195)
    for j, ax in enumerate(axes):
        k = (4,8)[j%2]
        label = "gain" if j < 2 else "QDG"
        axes_style(ax, f"({'abcd'[j]}) {k}-way {label} (pp)")
        x = groups(ax, ["TH", "BH"], COHORTS)
        ax.set_xlim(-.69,6.45)
        ax.axhline(0, color=DARK, lw=.58, zorder=1)
        if j < 2:
            ax.set(ylim=(-.52,2.28), yticks=[-.5,0,.5,1,1.5,2])
            for col, color in enumerate((BLUE, ORANGE)):
                point,lo,hi = score[j,:,col,:].T
                pos = x + (col-.5)*.42
                ax.bar(pos, point, width=.395, ec=color, fc=mpl.colors.to_rgba(color,.73), lw=.65)
                ci = ax.errorbar(pos, point, yerr=[point-lo,hi-point], fmt="none", ecolor=DARK,
                                 capsize=1.9, elinewidth=.74, capthick=.7)
        else:
            ax.set(ylim=(-.52,1.43), yticks=[-.5,0,.5,1])
            point,lo,hi = score[j-2,:,2,:].T
            for s in range(0,6,2):
                ax.plot(x[s:s+2],point[s:s+2],color="#969696",lw=.73)
            ax.errorbar(x, point, yerr=[point-lo,hi-point], fmt="D", ms=3.5,
                        lw=.97, color=TEAL, capsize=2.45, mew=.86)
            for pos, m, high in zip(x,point,hi):
                value = 0 if abs(m)<.005 else m
                ax.annotate(f"{value:.2f}".replace("-","−"),(pos,high), xytext=(0,2.7),
                            textcoords="offset points", va="bottom", ha="center", fontsize=7.2)
    legend(fig,[Patch(color=BLUE,alpha=.75), Patch(color=ORANGE,alpha=.75), symbol(TEAL,"D"), ci],
           ["Genuine queries","Independent queries","Query-dependent gain","Paired 95% CI"])
    return fig


def figure13(root):
    results = [paired(root,name) for name in STUDIES]
    fig, axes = plt.subplots(1,4,figsize=(WIDTH/72,146/72))
    fig.subplots_adjust(left=.049,right=.997,bottom=.091,top=.817,wspace=.153)
    for j, (ax, title) in enumerate(zip(axes, ["(a) 4-way", "(b) 8-way",
                                               "(c) Full gallery", "(d) Adaptation"])):
        axes_style(ax,title)
        color = BLUE if j < 3 else ORANGE
        ax.set(xlim=(-.5,2.5))
        ax.set_xticks([0,1,2],COHORTS,fontsize=7.45)
        if j < 2:
            ax.set(ylim=(-4.6,14.8), yticks=[-4,0,4,8,12])
        else:
            ax.set(ylim=(-4.55,8.8), yticks=range(-4,9,2))
        ax.axhline(0,color=GRAY,lw=.68,ls="--",zorder=1)
        if j==0:
            ax.set_ylabel("Top-1 gain (pp)")
        for i, study in enumerate(results):
            samples,mean,ci = study[j]
            ax.boxplot(samples,positions=[i-.13],widths=.39, manage_ticks=False,
                       showfliers=False,whis=(0,100),patch_artist=True,
                       boxprops=dict(facecolor=mpl.colors.to_rgba(color,.14),lw=.63,ec=color),
                       medianprops=dict(color=DARK,lw=.85),whiskerprops=dict(color=color,lw=.66),
                       capprops=dict(color=color,lw=.66))
            offsets = (np.arange(len(samples)) * .61803398875 % 1 - .5)*.34
            ax.scatter(i-.13+offsets,samples,color=color,s=6,linewidths=0,alpha=.68,zorder=3)
            err=ax.errorbar(i+.237,mean,yerr=np.abs(ci[:,None]-mean),fmt="D",ms=3.2, color=DARK,
                            lw=.85,capsize=2.15,mew=.8,zorder=5)
            ax.annotate(f"+{mean:.2f}",(i,max(samples.max(),ci[1])),
                        xytext=(0,2.4),textcoords="offset points",ha="center",va="bottom",fontsize=7.7)
    legend(fig,[Patch(facecolor=BLUE,alpha=.7),Patch(facecolor=ORANGE,alpha=.7),
                symbol(GRAY,"o",True,2.35),err],
           ["vs. strongest baseline","vs. shared parent","Participant","Mean and paired 95% CI"])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("research/rsvp_benchmark/results"))
    parser.add_argument("--out", type=Path, help="Output directory for vector PDFs.")
    parser.add_argument("--only", type=int, choices=(7,8,9,10,11,13))
    parser.add_argument("--output", type=Path, help="Single PDF filename when using --only.")
    parser.add_argument("--preview", type=Path, help="Optional directory for PNG previews.")
    parser.add_argument("--gs", default=shutil.which("gs") or shutil.which("gswin64c")
                        or shutil.which("rungs") or "gs")
    args = parser.parse_args()
    if args.output and args.only is None:
        parser.error("--output requires --only")
    if args.output:
        args.out = args.output.parent
    if args.out is None:
        parser.error("Supply --out or --output")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    font = font_manager.findfont("Times New Roman", fallback_to_default=False)
    panels = [(7, figure7, "paired_models"),
              (8, figure8, "tradeoff"),
              (9, figure9, "crossmodal_reversal"),
              (10, figure10, "coverage_transfer_gains"),
              (11, figure11, "decoder_query_attribution"),
              (13, figure13, "decoder_protocol_gains")]
    with TemporaryDirectory() as tmp, mpl.rc_context(STYLE), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing")
        for number, draw, name in panels:
            if args.only is not None and args.only != number:
                continue
            fig = draw(args.results)
            raw = Path(tmp) / f"figure{number}.pdf"
            out = args.output or args.out / f"{name}.pdf"
            # Measure at print resolution so 100 dpi glyph rounding does not
            # falsely flag the long rank label on some Matplotlib builds.
            fig.set_dpi(300)
            fig.canvas.draw()
            bounds = fig.get_tightbbox(fig.canvas.get_renderer()).extents
            assert min(bounds[:2]) >= 0 and np.all(bounds[2:] <= fig.get_size_inches())
            for label in fig.findobj(mpl.text.Text):
                if label.get_text():
                    assert font_manager.findfont(label.get_fontproperties(),
                                                 fallback_to_default=False) == font
            size = fig.get_size_inches() * 72
            fig.savefig(raw, metadata={"CreationDate": None, "ModDate": None})
            plt.close(fig)
            # Keep glyph outlines consistent with the other ICML figures.
            subprocess.run([args.gs, "-q", "-dBATCH", "-dNOPAUSE", "-dSAFER",
                            "-sDEVICE=pdfwrite", "-dNoOutputFonts", "-dCompatibilityLevel=1.5",
                            "-sOutputFile=" + str(out.resolve()), str(raw)], check=True)
            with pdf.open(out) as doc:
                assert len(doc) == 1 and not doc[0].get_images() and not doc[0].get_fonts()
                np.testing.assert_allclose(list(doc[0].rect)[2:], size, atol=.01)
                if args.preview:
                    doc[0].get_pixmap(matrix=pdf.Matrix(4, 4)).save(args.preview / f"figure{number}.png")


if __name__ == "__main__":
    main()
