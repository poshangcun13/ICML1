"""Build paper tables from the frozen second-round retrieval and ablation archives."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


PAPER = Path(__file__).resolve().parent.parent
(PAPER / "tables").mkdir(parents=True, exist_ok=True)
RUNS = PAPER.parent / "research/rsvp_benchmark/results"
RELEASE = RUNS / "gallery_evidence_refined_v2"
STUDIES = {"things": "THINGS-EEG2", "alljoined": "Alljoined-1.6M", "orha": "ORHA"}
PROTOCOLS = {"Random": "Random", "Target-Hard": "TH", "Balanced-Hard": "BH", "Symmetric-Hard": "SH",
             "Coverage-maximin": "CM", "Uniform N-way": "Uniform"}
CELLS = [f"{k}/{p}" for k in (4, 8) for p in PROTOCOLS] + ["0/Full"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def csv_rows(folder, name):
    with (folder / f"{name}.csv").open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def score(value):
    return f"{100 * float(value):.2f}"


def signed(value):
    scaled = 100 * float(value)
    return "0.00" if abs(scaled) < .005 else f"{scaled:+.2f}"


def estimate(point, low, high):
    def endpoint(value):
        return "0.00" if abs(float(value)) < .00005 else score(value)

    return f"${signed(point)}$ $[{endpoint(low)}, {endpoint(high)}]$"


def change(a, b):
    return rf"${score(a)}\to {score(b)}$"


def mark(cell):
    width, protocol = cell.split("/", 1)
    return "Full" if protocol == "Full" else f"{width}/{PROTOCOLS[protocol]}"


def index(rows, *keys):
    result = {tuple(row[k] for k in keys): row for row in rows}
    assert len(result) == len(rows), ("Duplicate result key", keys)
    return result


def panel(headers, rows, spacing=5, *, full_width=False):
    layout = "l" + "r" * (len(headers)-1)
    if full_width:
        output = [rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{layout}@{{}}}}"]
    else:
        output = [rf"\setlength{{\tabcolsep}}{{{spacing}pt}}",
                  rf"\adjustbox{{max width=\linewidth}}{{\begin{{tabular}}{{@{{}}{layout}@{{}}}}"]
    output.extend((r"\toprule", " & ".join(headers) + r" \\ \midrule"))
    output.extend(" & ".join(row) + r" \\" for row in rows)
    output.extend((r"\bottomrule", r"\end{tabular*}" if full_width else r"\end{tabular}}"))
    return "\n".join(output) + "\n"


def put(name, text):
    (PAPER / "tables" / f"decoder_{name}.tex").write_text(text, encoding="utf8")


def ladder(rows, within):
    assert len(rows) == len(within) == 3*len(CELLS)
    for row in (*rows, *within):
        row["cell"] = f"{row['width']}/{row['protocol']}"
    shared, separate = (index(pop, "study", "cell") for pop in (rows, within))
    required = [r for r in rows if r["protocol"] != "Uniform N-way"]
    assert len(required) == 33
    assert sum(float(r["delta"]) > 0 for r in required) == 32
    assert sum(float(r["paired_ci_low"]) > 0 for r in required) == 31
    assert sum(float(r["enigma_delta"]) > 0 for r in required) == 33
    assert sum(float(r["prior_corrected_top1"]) > float(r["earlier_ensemble_top1"]) for r in required) == 26
    expected = (("62.24", "48.07", "9.58"), ("33.70", "19.38", "1.41"), ("29.01", "18.19", "9.79"))
    for (dataset, name), core in zip(STUDIES.items(), expected, strict=True):
        release = read(RELEASE / dataset / "results.json")
        manifest = read(RELEASE / dataset / "selection.json")
        assert len(manifest["selected_by_fold"]) == (4 if dataset == "orha" else 1)
        for source, digest in manifest["manifests"].items():
            path = PAPER.parent / Path(source.replace("\\", "/")) / "selection.json"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            if dataset == "orha":
                assert set(read(path)["selected_by_fold"]) == set(manifest["selected_by_fold"])
        assert sum(float(separate[dataset, c]["delta"]) > 0 for c in CELLS if "Uniform" not in c) == (11 if dataset=="things" else 9)
        summary = release["summary"]
        for c in CELLS:
            assert abs(float(shared[dataset, c]["prior_corrected_top1"]) - summary[c]["mean"]) < 1e-12
        assert tuple(score(summary[c]["mean"]) for c in ("4/Coverage-maximin", "8/Coverage-maximin", "0/Full")) == core
        appendix=[]
        for c in CELLS:
            a, b = shared[dataset, c], separate[dataset, c]
            appendix.append((mark(c), a["reference"], score(a["reference_top1"]), score(b["prior_corrected_top1"]),
                score(a["prior_corrected_top1"]), estimate(a["delta"], a["paired_ci_low"], a["paired_ci_high"]),
                score(a["enigma_top1"]), score(a["earlier_ensemble_top1"])))
        put(f"full_{dataset}", panel(("Setting", "Best single", "Baseline", "Within", "Shared adapted",
              "Shared $-$ Baseline (pp)", "ENIGMA", "Fusion"), appendix, spacing=4))
    core = [(label,*(change(shared[d,c]["reference_top1"],shared[d,c]["prior_corrected_top1"])
                for c in ("4/Coverage-maximin", "8/Coverage-maximin", "0/Full"))) for d,label in STUDIES.items()]
    put("core", panel(("Dataset", r"\cm\ 4-way", r"\cm\ 8-way", "Full gallery"),core,spacing=11))


def attribution(rows):
    lookup=index(rows,"study","cell")
    assert len(lookup)==12

    def values(d,c):
        row=lookup[d,c]
        actual=float(row["intact_delta"])-float(row["independent_delta"])
        assert abs(actual-float(row["query_gain_delta"]))<1e-12
        if c.endswith("Balanced-Hard"):
            for key in ("independent_before","independent_after"):
                assert abs(float(row[key])-1/int(c[0]))<1e-8
        return (change(row["independent_before"],row["independent_after"]),
            f"${signed(row['intact_delta'])}$", f"${signed(row['independent_delta'])}$",
            estimate(row["query_gain_delta"],row["query_gain_ci_low"],row["query_gain_ci_high"]))

    assert signed(lookup["things","4/Balanced-Hard"]["query_gain_delta"]) == "+0.88"
    assert signed(lookup["things","4/Target-Hard"]["query_gain_delta"]) == "+0.99"
    assert signed(lookup["orha","4/Target-Hard"]["query_gain_delta"]) == "+0.07"
    title=("Dataset", "Protocol", "Independent Top-1 (\\%)", r"$\Delta_{\rm real}$", r"$\Delta_{\rm ind}$", "QDG [95\\% CI]")
    for width, tag in (("4", "qdg"), ("8", "qdg_eight")):
        data=[(label, p, *values(d, f"{width}/{p}")) for d,label in STUDIES.items() for p in ("Balanced-Hard","Target-Hard")]
        put(tag,panel(title,data,spacing=6))


def training():
    rows=csv_rows(RELEASE, "training_ablations")
    comparisons=(("rotation","uniform"),("weighted-rotation","rotation"),
                 ("weighted-rotation","weighted-ipw"),("weighted-rotation","uniform"),("uniform","uniform-no-repeats"))
    a=index(rows,"study","candidate","control","cell")
    b=index(csv_rows(RUNS / "decoupled_full_v1", "comparison"),"study","width","protocol")
    assert len(rows)==195
    costs=[]
    for d,label in STUDIES.items():
        values=[]
        for c in CELLS:
            matched=[a[d,*pair,c] for pair in comparisons]
            width, protocol=c.split("/",1)
            original=b[d,width,protocol]
            values.append((mark(c),estimate(original["correction_delta"],original["correction_ci_low"],original["correction_ci_high"]),
                 *(estimate(x["delta"],x["ci_low"],x["ci_high"]) for x in matched)))
        put(f"ablation_{d}",panel(("Setting","Exact bias",r"R$-$U",r"W$-$R",r"W$-$I",r"W$-$U","Averaging"),values,spacing=3))
        log=read(RUNS/"gallery_intervention_v2"/d/"results.json")["selections"]
        costs.append((label,*(f"{mean(r['seconds'] for r in log if r['arm']==arm):.2f}"
               for arm in ("uniform","rotation","weighted-rotation","weighted-ipw"))))
    put("cost",panel(("Dataset","Uniform contrast (U)", "True rotation (R)", "Weighted rotation (W)", "IPW (I)"),costs,full_width=True))


def supporting():
    adapt=csv_rows(RELEASE,"adaptation_ablations")
    reps=csv_rows(RELEASE,"joint_things_repeat_ablations")
    assert len(adapt)==52 and len(reps)==26
    a=index(adapt,"before","cell")
    b=index(reps,"objective","cell")
    sources=("gallery_evidence_joint_things_v2/corrected","gallery_evidence_joint_things_v2/uniform",
             "decoupled_joint_alljoined_v1/corrected","decoupled_joint_orha_v1/corrected")
    output=[]
    for c in CELLS:
        rows=[a[x,c] for x in sources]+[b[d,c] for d in ("corrected","uniform")]
        output.append((mark(c),*(estimate(x["delta"],x["ci_low"],x["ci_high"]) for x in rows)))
    put("adapt",panel(("Setting","THINGS Condition","THINGS Uniform","Alljoined","ORHA","No repeats (Condition)","No repeats (Uniform)"),output,spacing=3))

    def source(path):
        leaf=Path(path.replace("\\", "/")).name
        return leaf.replace("within-", "Within ").replace("shared-", "Shared ")

    scales=[]
    for d in csv_rows(RELEASE,"calibration_ablations"):
        if d["component"] == "without-normalization":
            continue
        name = "Scale" if d["component"] == "without-scale" else "Location"
        point, interval = estimate(d["delta"],d["ci_low"],d["ci_high"]).split(" ",1)
        scales.append((source(d["run"]).replace("alljoined","Alljoined-1.6M"),mark(d["cell"]),name,point,interval))
    put("scale", panel(("Training", "Retrieval", "Removed", "Top-1 Difference (pp)", r"Paired 95\% CI"),scales,full_width=True))


if __name__ == "__main__":
    ladder(csv_rows(RELEASE,"comparison"), csv_rows(RELEASE,"within_comparison"))
    attribution(csv_rows(RELEASE,"selected_attribution"))
    training()
    supporting()
