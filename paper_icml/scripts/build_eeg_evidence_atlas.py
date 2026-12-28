"""Visualize the paper's EEG evidence from recorded stimuli, epochs, and frozen scores."""

import argparse
import math
from collections import defaultdict
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
from tempfile import TemporaryDirectory
import warnings
from zipfile import ZipFile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps
from pypdf import PdfReader

from build_icml_figures import (
    ANCHOR, BALANCED, BH, DOUBLE, GRAY, GRID, INK, MUTED, PAPER, PAPER_FONT_FAMILY, RESULTS,
    TH, finite, handles, roundstr, shared_legend,
)


ROOT = PAPER.parent
OUT = PAPER / "figures/eeg_evidence"
EEG_ROOT = "neurodisc_benchmark_data_v1"
SHARED_GALLERY = "gallery_causal_things_v2/panel_verification_v3"
ORHA_GALLERY = "gallery_external_orha_v1/panel_verification"
ORIGINAL_RUNS = ("gallery_causal_things_v2", "gallery_causal_alljoined_v3", "gallery_causal_orha_v3")
K_VALUES = (4, 8)
OZ = 1  # data.py: O1, Oz, O2, PO7, ...



def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def panels(rows, height, *, heights=None, wspace=.022):
    fig, axes = plt.subplots(rows, 4, figsize=(DOUBLE/25.4, height/25.4),
                            layout="constrained", squeeze=False,
                            gridspec_kw={"height_ratios": heights} if heights else {})
    fig.get_layout_engine().set(w_pad=.029, h_pad=.034, wspace=wspace, hspace=.035)
    return fig, axes


def head(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", color="black", fontweight="bold", fontsize=8.6, pad=4)


def zscores(value):
    return (value-value.mean(axis=-1, keepdims=True))/value.std(axis=-1, keepdims=True).clip(1e-9)


def open_stimulus(archive, candidate_ids):
    files = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        if len(path.parts) == 3 and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            index, name = path.parts[1].split("_", 1)
            image_id = int(index)-1
            if image_id in files:
                raise ValueError(f"Multiple official images for {image_id}")
            files[image_id] = member, name.replace("_", " ")
    assert set(files) == set(range(200))
    for idx in candidate_ids:
        member, name = files[int(idx)]
        with Image.open(BytesIO(archive.read(member))) as image:
            thumb = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (500, 500),
                                    method=Image.Resampling.LANCZOS)
        plate = Image.new("RGB", (500,500), "white")
        plate.paste(thumb, ((500-thumb.width)//2, (500-thumb.height)//2))
        yield np.asarray(plate), member, name


def sample_sources(root):
    gallery = root/SHARED_GALLERY/"official_DreamSim_4_galleries.npz"
    public = root/SHARED_GALLERY/"results.json"
    assert read_json(public)["galleries"]["official/DreamSim/4"]["sha256"]==digest(gallery)
    epochs = root/EEG_ROOT/"sub-01.npz"
    eeg_config = root/EEG_ROOT/"config.json"
    embeddings = root/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz"
    stem = root/"neurodisc_benchmark_anchor_perceptual_v1/within_1/near_dreamsim_20261123_sub01"
    score_file, rank_file = (Path(f"{stem}_{suffix}.npz") for suffix in ("scores","ranks"))
    stimulus = ROOT/"datasets/THINGS-EEG2_NEMAR_v1.1.1/stimuli/test_images.zip"
    assert digest(stimulus)==read_json(root/EEG_ROOT/"image_audit.json")["zip_sha256"]["test"]

    with np.load(gallery, allow_pickle=False) as f:
        ids = f["candidate_ids"]
        for key in ("groups","probabilities"):
            np.testing.assert_array_equal(f[f"{TH}_{key}"],f[f"{BH}_{key}"])
        groups = f[f"{TH}_groups"]
        _, ct = np.unique(groups, axis=0, return_counts=True)
        singletons = set(map(tuple,np.unique(groups, axis=0)[ct==1]))
        # Registered order alone determines the example. No scores or EEG are used for selection.
        example = next(i for i, item in enumerate(groups) if tuple(item) in singletons)
        chosen = groups[example]
        factors = np.vstack([f[f"{arm}_target_weights"][example] for arm in (TH,BH)]).astype(float)
        np.testing.assert_allclose(factors[1], .25, rtol=0,atol=0)
        anchor = int(factors[0].argmax())
    images = ids[chosen]
    with ZipFile(stimulus) as archive:
        images_to_show = list(open_stimulus(archive, images))
    with np.load(epochs, allow_pickle=False) as cache:
        oz = cache["official1"][:,:,OZ,:]
    timing = read_json(eeg_config)
    times = np.linspace(timing["sample_start_ms"],timing["sample_stop_ms"],oz.shape[-1],endpoint=False)
    before = oz[...,times<0]
    traces = (oz[:,images,:]-before.mean())/before.std()
    with np.load(embeddings, allow_pickle=False) as bank:
        np.testing.assert_array_equal(ids,bank["test_ids"])
        feat = bank["test"][chosen].astype(np.float64)
    unit = feat/np.linalg.norm(feat,axis=1,keepdims=True)
    similarity = unit @ unit.T
    center = (similarity.sum(axis=1)-np.diag(similarity))/3
    with np.load(rank_file,allow_pickle=False) as f:
        truth = f["official_k1_truth"]
    np.testing.assert_array_equal(truth,np.tile(ids,len(oz)))
    with np.load(score_file,allow_pickle=False) as f:
        query = zscores(f["official_k1"][chosen[:,None],chosen])
    after = query+zscores(center)
    info = dict(gallery_row=example, gallery_ids=images.tolist(), anchor_column="ABCD"[anchor],
                stimulus_members=[x[1] for x in images_to_show], subject="sub-01", seed=20261123,
                score_draw=0, channel="Oz", tracing_draws=len(oz), scale="S01 official pool pre-onset mean and SD",
                weights=factors.tolist(), cosine=similarity.tolist(), center=center.tolist(),
                raw_scores=query.tolist(), fused_scores=after.tolist(),
                wins_raw=query.argmax(axis=1).tolist(), wins_fused=after.argmax(axis=1).tolist())
    return images_to_show, anchor, traces, times, factors, similarity, query, after, info, [
        gallery, public, epochs, eeg_config, embeddings, score_file, rank_file, stimulus]


# Layout in print points. Crops are display limits; all features use the complete stimuli.
GALLERY_NAMES = "ABCD"
CROP_TOP = (77, 68, 80, 42)
BLEND = LinearSegmentedColormap.from_list("bias", ["#0C6097", "#FFFFFF", "#D76C25"])


def matrix(ax, data, norm, cmap, *, marked=False, hide_diagonal=False):
    display = np.ma.array(data.copy(), mask=np.eye(4,dtype=bool) if hide_diagonal else False)
    ax.pcolormesh(np.arange(5)-.5, np.arange(5)-.5, display, cmap=cmap,norm=norm,
                  edgecolors="#E5E5E5", linewidth=.54)
    ax.set(xlim=(-.5,3.5),ylim=(3.5,-.5),xticks=range(4),xticklabels=list("ABCD"),
           yticks=range(4),yticklabels=list("ABCD"),aspect="auto")
    ax.tick_params(length=0,pad=2.0,labelsize=7.55)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(4):
        for j in range(4):
            value = data[i,j]
            c = cmap(norm(value))[:3]
            brightness = np.dot(c,[.2126,.7152,.0722])
            label = "—" if hide_diagonal and i==j else roundstr(value,2)
            ax.text(j,i,label,ha="center",va="center",fontsize=6.8,
                    color=INK if brightness>.50 or label=="—" else "white")
        if marked:
            ax.add_patch(Rectangle((data[i].argmax()-.45,i-.45),.90,.90,fill=False,
                                   lw=1.12,edgecolor="#141414",zorder=4))


def real_gallery(root):
    photos, anchor, sig, time, weights, sim, raw, after, info, source = sample_sources(root)
    width,height=DOUBLE*72/25.4,299.8
    fig=plt.figure(figsize=(width/72,height/72),layout=None)
    fig.set_layout_engine(None)
    # Aligned columns, independent of label text widths. Keep the four experimental
    # photographs untouched; the view limits clip sky and water at presentation only.
    def region(left,top,w,h):
        return fig.add_axes([left/width,(height-top-h)/height,w/width,h/height])
    crop_top=CROP_TOP
    image_w=102.3
    image_h=image_w*390/500
    left=[19.4+k*119.15 for k in range(4)]
    for k,(photo,_,name) in enumerate(photos):
        ax=region(left[k],12,image_w,image_h)
        ax.imshow(photo,interpolation="none",origin="upper")
        # Keep the same side of the source-pixel boundary when the canvas height changes.
        start=crop_top[k]-.5-1e-7
        ax.set(xlim=(-.5,499.5),ylim=(start+390,start),xticks=[],yticks=[],aspect="equal")
        head(ax,"abcd"[k],f"{GALLERY_NAMES[k]} · {name}")
        for spine in ax.spines.values():
            spine.set(visible=True,linewidth=1.16 if k==anchor else .55,
                      edgecolor=ANCHOR if k==anchor else GRID)
    limit=float(np.max(np.abs(sig[0])))*1.11
    for k in range(4):
        ax=region(left[k],108,image_w,56.5)
        ax.axvspan(-200,0,color="#F4F4F4",alpha=.9)
        ax.axvline(0,color=GRAY,linewidth=.78,linestyle=":")
        ax.axhline(0,color=GRID,linewidth=.59)
        ax.plot(time,sig[0,k],color="#858585",lw=.59)
        ax.plot(time,sig[:,k].mean(axis=0),color=BALANCED,lw=1.15)
        ax.set(xlim=(-200,790),ylim=(-limit,limit),xticks=(-200,0,400,790),
               xticklabels=("−200","0","400","790"))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4,symmetric=True,prune="both"))
        if k:
            ax.tick_params(axis="y",left=False,labelleft=False)
            ax.spines["left"].set_visible(False)
        ax.tick_params(length=2,pad=2,labelsize=7.45)
        ax.set_xlabel("Time (ms)",labelpad=2)
        channel_title="Oz" if k else "Oz (z-score)"
        head(ax,"efgh"[k],f"{GALLERY_NAMES[k]} · {channel_title}")
    # Preserve the original matrix layout in print points below the cropped photos.
    xs = GALLERY_NAMES
    a,b,c,d = [region(19.572375+k*119.046875,199.5,101.620875,76.82733)
               for k in range(4)]
    head(a,"i","Target assignment")
    y = np.arange(4)
    a.barh(y-.15,100*weights[0],height=.24,color=ANCHOR,label="Target-Hard")
    a.barh(y+.15,100*weights[1],height=.24,color=BALANCED,label="Balanced-Hard")
    a.set(xlim=(0,108),ylim=(3.52,-.54),yticks=y,yticklabels=list(xs),xticks=(0,25,50,100))
    a.tick_params(length=2,pad=2,labelsize=7.35)
    a.set_xlabel("Target probability (%)",labelpad=2)
    a.legend(loc="lower right",fontsize=7.1,handlelength=.9,frameon=False)
    head(b,"j","Cosine similarity")
    matrix(b,sim,Normalize(vmin=min(0,float(sim.min())),vmax=1),
           LinearSegmentedColormap.from_list("cosine",["white","#0E76B2"]),hide_diagonal=True)
    head(c,"k","EEG-only scores")
    head(d,"l","EEG + centrality")
    maximum = max(float(np.max(np.abs(raw))),float(np.max(np.abs(after))))
    normal = TwoSlopeNorm(vcenter=0,vmin=-maximum,vmax=maximum)
    matrix(c,raw,normal,BLEND,marked=True)
    matrix(d,after,normal,BLEND,marked=True)
    for ax in (b,c,d):
        ax.set_xlabel("Gallery candidate",labelpad=2)
    return fig, info, source


def axis_scale(ax, j, row, lim, ticks, labels):
    ax.set(ylim=lim,yticks=ticks,xticks=(0,1),xticklabels=labels,xlim=(-.29,1.29))
    ax.tick_params(length=2.2,pad=3,labelsize=7.8,colors="black")
    ax.grid(axis="y",color=GRID,linewidth=.54)
    ax.set_axisbelow(True)
    if j:
        ax.tick_params(axis="y",left=False,labelleft=False)
        ax.spines["left"].set_visible(False)
    if not j:
        ax.set_ylabel(row,labelpad=2)


def annotated_points(ax, data, max_top):
    positions=np.arange(2)
    ax.vlines(positions,data[1],data[0],lw=.91,color=GRAY)
    for k,(row,col,m) in enumerate(zip(data,(ANCHOR,BALANCED),("s","o"),strict=True)):
        ax.plot(positions,row,marker=m,linestyle="none",color=col,ms=4.15,lw=.85,
                mfc=col if k==0 else "white",mew=.88)
        if k==0:
            for x,v in zip(positions,row,strict=True):
                above = v<92
                ax.annotate(roundstr(v,1),(x,v),(4.2 if not above else 0,5.6 if above else -5.2),
                            textcoords="offset points",ha="center",va="bottom" if above else "top",
                            fontweight="bold",fontsize=7.35,color="#AA4B00")
    assert np.max(data)<max_top


def geometry(root):
    source_geo=[root/r/"results.json" for r in (ORIGINAL_RUNS[0],ORIGINAL_RUNS[2])]
    source_bayes=[root/r/"results.json" for r in (SHARED_GALLERY,ORHA_GALLERY)]
    observed=[read_json(p)["metrics"] for p in source_geo]
    exact=[read_json(p)["galleries"] for p in source_bayes]
    fig,axes=panels(2,83)
    shared_legend(fig,handles((("Target-Hard",ANCHOR,"s",True),("Balanced-Hard",BALANCED,"o",False))))
    values={}
    for i,K in enumerate(K_VALUES):
        for j,name in enumerate(("DreamSim","DINO-base","CLIP","Bayes · DreamSim")):
            ax=axes[i,j]
            axis_scale(ax,j,f"{K}-way · Top-1 (%)",(0,110),(0,25,50,75,100),("Shared pool","ORHA"))
            if j<3:
                a=finite([[p[name][str(K)]["Image-only"][k]["mean"] for p in observed] for k in (TH,BH)])
            else:
                a=[]
                for arm in (TH,BH):
                    a.append([np.mean([v["known_gallery_prior_top1"][arm] for key,v in pool.items()
                                      if key.endswith(f"/DreamSim/{K}")]) for pool in exact])
                a=finite(a)
            np.testing.assert_allclose(a[1],1/K,atol=1e-9)
            annotated_points(ax,100*a,110)
            head(ax,"abcdefgh"[4*i+j],name)
            values[f"{K}/{name}"]=a.tolist()
    return fig, values, source_geo+source_bayes


FIGS={"real_fixed_gallery":real_gallery,"leakage_across_spaces":geometry}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=RESULTS)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--gallery-only",action="store_true",help="Publish only Figure 2, using the verified gallery archive.")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    report={}
    with TemporaryDirectory(prefix="eeg-evidence-render-") as temporary, warnings.catch_warnings():
        warnings.filterwarnings("error",message="Glyph .* missing")
        warnings.filterwarnings("error",message="constrained_layout not applied")
        from figure_export import export_figure, verify
        with mpl.rc_context({
            "font.family":PAPER_FONT_FAMILY,"font.size":8.15,"text.color":INK,
            "axes.labelsize":8.0,"axes.spines.top":False,"axes.spines.right":False,
            "axes.linewidth":.61,"xtick.color":"black","ytick.color":"black",
            "pdf.fonttype":42,"figure.facecolor":"white"
        }):
            for name, draw in FIGS.items():
                if args.gallery_only and name != "real_fixed_gallery":
                    continue
                fig,values,files=draw(args.results)
                target=args.out/name
                export_figure(fig,target,formats=("pdf","png"),dpi=300,write_manifest=True,
                              provenance={"sources_sha256":{str(p.relative_to(ROOT)):digest(p) for p in files},
                                          "illustrative":name=="real_fixed_gallery"})
                page=PdfReader(target.with_suffix(".pdf")).pages[0]
                assert abs(float(page.mediabox.width)*25.4/72-DOUBLE)<1e-6
                assert len(page.images)==(4 if name=="real_fixed_gallery" else 0)
                report[name]=values
                plt.close(fig)
                print(f"{name}: {target}")
    record = args.out / "plotted_values.json"
    if args.gallery_only and record.exists():
        report = {**read_json(record), **report}
    with record.open("w",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
