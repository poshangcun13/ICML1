"""Read aggregate evidence for Tables 1, 2, 6 and 8. Never substitute a model or reverse a sign."""
import argparse
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "research/rsvp_benchmark/results"
SPACES = ("DreamSim", "DINO-base", "CLIP")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometry(root, out):
    table = []
    for pool, folder in (("Shared", "gallery_causal_things_v2"), ("ORHA", "gallery_causal_orha_v3")):
        metrics = load(root / folder / "results.json")["metrics"]
        for space in SPACES:
            arms = metrics[space]["8"]["Image-only"]
            table.append(dict(pool=pool, space=space, target_pct=100*arms["Target-Hard"]["mean"],
                              balanced_pct=100*arms["Balanced-Hard"]["mean"]))
    write(out / "table01.csv", table)
    rows = []
    for cohort, path in (
        ("things", "gallery_causal_things_v2/panel_verification_v3/things_all_feature_spaces.json"),
        ("alljoined", "gallery_external_alljoined_v1/results.json"),
        ("orha", "gallery_external_orha_v1/results.json"),
    ):
        ranks = load(root / path)["rankings"]
        for space in SPACES:
            for width in (4, 8):
                record = ranks[space]["k1"][str(width)]
                assert all(len(record["ranks"][arm]) == 8 for arm in ("Target-Hard", "Balanced-Hard"))
                rows.append(dict(cohort=cohort, space=space, K=width, tau_b=record["kendall_tau_b"]))
    write(out / "table06.csv", rows)


def external(root, out):
    fit = load(root / "evd_nice_multisubject_20261126/summary/cohort.json")
    fields = ("model", "subjects", "seeds", "n_fits", "concept_split_seed", "gallery_only",
              "participant_ci", "metrics", "contrast")
    (out / "table02_nice.json").write_text(
        json.dumps({key: fit[key] for key in fields}, indent=2) + "\n", encoding="utf8")
    path = root / "external_retrieval_audit_20261126/results.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        audit = list(csv.DictReader(stream))
    records = [r for r in audit if r["benchmark"].startswith("GeneCIS")]
    assert len(records) == 4
    write(out / "table02_genecis_local.csv", records)
    output = []
    for item in audit:
        record = {key: item[key] for key in ("benchmark", "candidates", "chance_percent",
                                            "gallery_only_percent", "bayes_percent")}
        if item["benchmark"].startswith("EVD-Bench "):
            arm = item["benchmark"].split()[-1]
            m = fit["metrics"][arm]
            assert abs(100 * fit["gallery_only"][arm] - float(item["gallery_only_percent"])) < 1e-6
            low, high = m["effect"]["participant_ci95"]
            record.update(model="NICE-BASE", original_percent=100 * m["original"],
                          with_prior_percent=100 * m["with_prior"], delta_pp=100 * m["effect"]["mean"],
                          delta_ci95_low_pp=100 * low, delta_ci95_high_pp=100 * high)
        else:
            record["model"] = "Combiner"
            for field in ("original_percent", "with_prior_percent", "delta_pp",
                          "delta_ci95_low_pp", "delta_ci95_high_pp"):
                record[field] = item[field]
        assert abs(float(record["with_prior_percent"]) - float(record["original_percent"])
                   - float(record["delta_pp"])) < 1e-5
        output.append(record)
    assert len(output) == 6
    write(out / "table02_local.csv", output)


def heldout(path, out):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        items = list(csv.DictReader(stream))
    rows = {(r["dataset"], int(r["width"]), r["protocol"]): r for r in items}
    assert len(rows) == len(items)
    summary = []
    for suffix in ("", " matched"):
        for k in (4, 8):
            for cohort in ("THINGS-EEG2", "Alljoined-1.6M"):
                left, right = [rows[cohort, k, method + suffix]
                               for method in ("Symmetric-Hard", "Coverage-maximin")]
                if suffix:
                    assert abs(float(left["robust_mean_similarity"]) -
                               float(right["robust_mean_similarity"])) <= 1e-7
                entry = dict(setting="Matched" if suffix else "Native", dataset=cohort, K=k)
                for name, field, scale in (("S", "robust_mean_similarity", 1),
                                           ("coverage_pct", "hard_coverage", 100),
                                           ("D", "difficulty_gap", 1),
                                           ("ETG", "easy_target_gap", 1),
                                           ("BEE_pp", "bee_32", 100)):
                    for arm, obs in (("SH", left), ("CM", right)):
                        entry[f"{name}_{arm}"] = scale * float(obs[field])
                summary.append(entry)
    write(out / "table08.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=Path("outputs/core"))
    parser.add_argument("--section", choices=("all", "geometry", "external", "heldout"), default="all")
    parser.add_argument("--heldout", type=Path, help="Optional replacement for the held-out summary CSV.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.section in ("all", "geometry"):
        geometry(args.results, args.out)
    if args.section in ("all", "external"):
        external(args.results, args.out)
    if args.section in ("all", "heldout"):
        heldout(args.heldout or args.results / "gallery_heldout_summary_v1.csv", args.out)
