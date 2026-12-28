"""Offline CPU checks. Synthetic batches are never used for paper estimates."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/rsvp_benchmark"))
from classic_eeg_models import classic_encoder
from gallery_decoupled_retrieval import sample_gallery, intervention_loss
from validate_decoupled_kernel import simulation


def read(path):
    with (ROOT / "reference" / path).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def check_scores():
    torch.manual_seed(43)
    torch.set_num_threads(1)
    pictures = F.normalize(torch.randn(16, 24), dim=-1)
    for name in ("eegnet", "shallowconvnet", "deepconvnet"):
        model = classic_encoder(name, 17, 100, 24)
        embedding = model(torch.randn(16, 17, 100))
        assert embedding.shape == (16, 24)
        scores = F.normalize(embedding, dim=-1) @ pictures.T
        losses = []
        for count in (1, 2):
            g, prior = sample_gallery(pictures, 4, partners=count)
            assert torch.isfinite(prior).all() and g.shape == (16, 4)
            assert all(len(set(row)) == 4 for row in g.tolist())
            losses.extend(intervention_loss(scores, g, prior, mode)
                          for mode in ("rotation", "weighted-rotation", "weighted-ipw"))
        total = torch.stack(losses).mean()
        assert total.isfinite()
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
    for count in (1, 2):
        simulation(count)
    print("Three EEG encoders, gradients, three interventions and both kernel checks passed.")


def check_aggregates():
    rows = read("table7/table7.csv")
    errors = read("table7/model_errors.csv")
    assert (len(rows), len(errors), len(read("table7/folds.csv"))) == (18, 144, 36)
    for row in rows:
        values = [float(d["BEE_pp"]) for d in errors if
                  (d["cohort"], d["K"], d["protocol"].replace("$", "")) ==
                  (row["cohort"], row["K"], row["protocol"])]
        assert len(values) == 8
        np.testing.assert_allclose([np.mean(values), max(values)], [float(row["BEE_pp"]),
                                   float(row["Bmax_pp"])], rtol=0, atol=1e-10)
        if row["protocol"] == "Coverage-maximin":
            np.testing.assert_allclose([float(row[k]) for k in ("L_pp", "bias_pct", "coverage_pct")],
                                       [0, 0, 100], rtol=0, atol=1e-6)
    scores = [x for x in read("decoder/comparison.csv") if x["protocol"] != "Uniform N-way"]
    assert len(scores) == 33
    for s in scores:
        np.testing.assert_allclose(float(s["prior_corrected_top1"]) - float(s["reference_top1"]),
                                   float(s["delta"]), atol=1e-10)
    controls = read("decoder/selected_attribution.csv")
    assert len(controls) == 12
    for s in controls:
        np.testing.assert_allclose(float(s["intact_delta"]) - float(s["independent_delta"]),
                                   float(s["query_gain_delta"]), atol=1e-10)
    transfer = read("transfer.csv")
    assert len({(q["dataset"], q["k"]) for q in transfer}) == 6
    for s in transfer:
        np.testing.assert_allclose([float(s[k]) for k in ("new_L", "new_fmb", "new_coverage")],
                                   [0, 0, 1], rtol=0, atol=1e-6)
    print("Checked the numerical references for Table 7, 33 comparisons, 12 QDG rows and six transfer settings.")


if __name__ == "__main__":
    check_scores()
    check_aggregates()
