"""Audit EVD-Bench Hard-10 and the four unmodified GeneCIS test splits."""

import argparse
from collections import Counter
import csv
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, Dinov2Model

from check_eeg_gallery_prior import standardize_scores
from gallery_protocols import GalleryDesign, ranked_metrics, score_protocol
from neurodisc_benchmark import sha256, write_json
from run_gallery_protocols import archive_scores, fixed_interval
from strong_gallery_replay import SEEDS
from verify_gallery_panel import known_gallery_prior_top1


SEED = 20261126
TASKS = ("focus_attribute", "change_attribute", "focus_object", "change_object")
LABELS = ("Focus Attribute", "Change Attribute", "Focus Object", "Change Object")
METRICS = ("chance", "gallery_only", "bayes", "original", "with_prior", "delta")
DINO_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
DINO_SHA = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"
GENECIS_REV = "0c5c968c01b8ccffcc0990af2b430d21d7a12f49"
CLIP_REV = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"


def exact(value):
    return {"mean": float(value), "ci95": None}


def best_hit(scores, slots):
    return ranked_metrics(scores, np.take_along_axis(scores, slots[:, None], axis=-1))[0]


def centrality(image_features):
    similarity = image_features @ image_features.transpose(0, 2, 1)
    return (similarity.sum(axis=-1) - np.diagonal(similarity, axis1=1, axis2=2)) / (similarity.shape[-1] - 1)


class DINO:
    def __init__(self, assets):
        path = assets / "DINOv2"
        if sha256(path / "model.safetensors") != DINO_SHA:
            raise ValueError("DINOv2 checkpoint does not match the pinned official revision")
        self.processor = AutoImageProcessor.from_pretrained(path, use_fast=False, local_files_only=True)
        self.model = Dinov2Model.from_pretrained(path, local_files_only=True).cuda().eval()

    @torch.inference_mode()
    def encode(self, images):
        inputs = self.processor(images=images, return_tensors="pt").pixel_values.cuda()
        outputs = self.model(pixel_values=inputs).last_hidden_state[:, 0]
        return F.normalize(outputs.float(), dim=1).cpu().numpy()


def hard_and_balanced(sim, width):
    """Implement the public exhaustive anchor rule with position-neutral ordering."""
    n = len(sim)
    refs = np.arange(n)
    ranked = sim.copy()
    np.fill_diagonal(ranked, -np.inf)
    sorted_neighbors = np.argsort(-ranked, axis=1, kind="stable")
    groups = np.sort(np.column_stack((refs, sorted_neighbors[:, :width - 1])), axis=1)
    weights = np.full(n, 1 / n)
    hard = GalleryDesign(groups, weights, refs[:, None] == groups)
    balanced = GalleryDesign(groups, weights, np.full(groups.shape, 1 / width))
    np.testing.assert_array_equal(hard.groups, balanced.groups)
    np.testing.assert_array_equal(hard.probabilities, balanced.probabilities)
    boundary_ties = int(np.count_nonzero(np.take_along_axis(ranked, sorted_neighbors, axis=1)[:, width-2] ==
                                        np.take_along_axis(ranked, sorted_neighbors, axis=1)[:, width-1]))
    return hard, balanced, boundary_ties


def evd(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stimuli = args.things / "stimuli"
    design_path = args.results / "neurodisc_benchmark_data_v1" / "design.npz"
    with np.load(design_path, allow_pickle=False) as design:
        photo_ids = design["official"]
    np.testing.assert_array_equal(photo_ids, np.arange(200))
    # The project has already validated the original THINGS image archive and metadata.
    metadata = np.load(stimuli / "image_metadata.npy", allow_pickle=True).item()
    keys = [f"{metadata['test_img_concepts'][i]}/{metadata['test_img_files'][i]}" for i in photo_ids]
    assert len(set(keys)) == 200
    images = []
    with ZipFile(stimuli / "test_images.zip") as archive:
        paths = {"/".join(path.split("/")[-2:]): path for path in archive.namelist() if path.lower().endswith(".jpg")}
        for key in keys:
            with Image.open(BytesIO(archive.read(paths[key]))) as photo:
                images.append(photo.convert("RGB"))
    dino = DINO(args.assets)
    features = np.concatenate([dino.encode(images[i:i+48]) for i in range(0, len(images), 48)]).astype(np.float64)
    similarity = features @ features.T
    hard, balanced, boundary_ties = hard_and_balanced(similarity, 10)
    n = len(hard.groups)
    bayes = known_gallery_prior_top1(hard)
    unique_galleries = len(np.unique(hard.groups, axis=0))
    np.testing.assert_allclose(bayes, unique_galleries / n, atol=1e-12)
    np.testing.assert_allclose(known_gallery_prior_top1(balanced), .1, atol=1e-12)
    target_tv = float(.5 * np.abs(hard.marginal(n) - balanced.marginal(n)).sum())
    root = args.results / "neurodisc_benchmark_anchor_perceptual_v1"
    people = {"EVD-Bench Hard-10": [], "EVD-Bench Balanced-10": []}
    pack_hash = {}
    for person in range(1, 11):
        folder = root / f"within_{person}"
        by_arm = {key: [] for key in people}
        for seed in SEEDS:
            stem = f"near_dreamsim_{seed}_sub{person:02d}"
            with np.load(folder / f"{stem}_ranks.npz", allow_pickle=False) as z:
                labels = z["official_k1_truth"]
            scores = archive_scores(folder, stem, "official_k1", labels)
            qrows = np.stack([np.flatnonzero(labels == i) for i in photo_ids])
            assert scores.shape == (4800, 200) and qrows.shape == (200, 24)
            assert np.isfinite(scores).all()
            pack_hash[f"{person}:{seed}"] = sha256(folder / f"{stem}_scores.npz")
            for name, protocol in zip(people, (hard, balanced), strict=True):
                stat = score_protocol(scores, qrows, similarity, protocol, diagnostics=True)
                by_arm[name].append([stat[k]["top1"] for k in ("Image-only", "EEG", "NEAR+Center")])
        for name, values in by_arm.items():
            people[name].append(np.mean(values, axis=0))
    observations = {}
    rows = []
    for (name, cells), estimate in zip(people.items(), (bayes, .1), strict=True):
        gallery, original, fused = np.asarray(cells).T
        np.testing.assert_allclose(gallery, gallery[0], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(labels[qrows[:, 0]], photo_ids)
        observations[name] = {"original": original.tolist(), "with_prior": fused.tolist()}
        rows.append(dict(benchmark=name, n_queries=48000, n_clusters=10, candidates=10,
            chance=exact(.1), gallery_only=exact(gallery[0]), bayes=exact(estimate), original=fixed_interval(original),
            with_prior=fixed_interval(fused), delta=fixed_interval(fused-original),
            target_frequency_tv=0. if name.endswith("Hard-10") else target_tv, cluster_unit="participant"))
    h = np.asarray(people["EVD-Bench Hard-10"])
    b = np.asarray(people["EVD-Bench Balanced-10"])
    matched_gain = fixed_interval((h[:, 2]-h[:, 1]) - (b[:, 2]-b[:, 1]))
    np.savez_compressed(out / "evd_candidates.npz", photo_ids=photo_ids, photo_names=keys, features=features,
                        groups=hard.groups, weights=hard.probabilities, anchor=hard.target_weights,
                        balanced=balanced.target_weights)
    write_json(out / "evd.json", dict(rows=rows, observations=observations, unique_galleries=unique_galleries,
        gallery_count=n, gallery_source="published rule, reconstructed without an official gallery archive",
        public_protocol="https://arxiv.org/html/2611.30061v1#A5.SS4", boundary_ties=boundary_ties,
        source_model="project NEAR + DreamSim, frozen within-subject scores", seeds=SEEDS,
        query_bundles_per_target=24, contrast=matched_gain, dino_revision=DINO_REVISION,
        stimulus_zip_sha256=sha256(stimuli / "test_images.zip"), score_sha256=pack_hash,
        candidate_sha256=sha256(out / "evd_candidates.npz")))
    for row in rows:
        print(row["benchmark"], {key: row[key]["mean"] for key in METRICS}, row["delta"]["ci95"], flush=True)


def official_clip(assets):
    """Load the author's GeneCIS ViT-B/16 + learned Combiner without DDP."""
    repository = assets / "genecis"
    sys.path.insert(0, str((assets / "openai-clip").resolve()))
    sys.path.insert(0, str(repository.resolve()))
    import clip
    from clip.clip import _transform
    from clip.model import build_model
    from models.combiner_model import Combiner

    backbone_path = assets / "vitb16_backbone.pt"
    head_path = assets / "vitb16_combiner_head.pt"
    state = torch.load(backbone_path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model = build_model(dict(state)).float()
    # OpenAI's factory casts to half. The GeneCIS evaluator reloads into float32.
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()
    head = Combiner(clip_feature_dim=model.visual.output_dim, projection_dim=2560, hidden_dim=5120)
    state = torch.load(head_path, map_location="cpu", weights_only=True)
    head.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    weights = {path.name: sha256(path) for path in (backbone_path, head_path)}
    return model, head.cuda().eval(), _transform(model.visual.input_resolution), clip.tokenize, weights


def gene_key(entry, attribute):
    if attribute:
        return int(entry["image_id"]), tuple(map(float, entry["instance_bbox"]))
    return int(entry["val_image_id"]), ()


def geneset(assets, task):
    path = assets / "genecis" / "genecis" / f"{task}.json"
    attribute = task.endswith("attribute")
    samples = json.loads(path.read_text(encoding="utf-8"))
    galleries, refs, slots = [], [], []
    for sample in samples:
        # The official loaders prepend the labelled item. Retain every item but
        # choose order solely from the image identity and the official crop box.
        keys = [gene_key(item, attribute) for item in (sample["target"], *sample["gallery"])]
        order = sorted(range(len(keys)), key=keys.__getitem__)
        refs.append(gene_key(sample["reference"], attribute))
        galleries.append([keys[i] for i in order])
        slots.append(order.index(0))
    return dict(galleries=galleries, refs=refs, slots=slots, counts=[len(group) for group in galleries],
                captions=[sample["condition"] for sample in samples], annotation_sha256=sha256(path),
                duplicate_image_or_crop_rows=sum(len(set(group)) < len(group) for group in galleries))


def attribute_loader(assets):
    path = assets / "genecis" / "datasets" / "vaw_dataset.py"
    spec = importlib.util.spec_from_file_location("official_genecis_vaw", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.VAWDataset(image_dir=str(assets / "visual_genome"))
    return lambda key: dataset.load_cropped_image({"image_id": key[0], "instance_bbox": key[1]}).convert("RGB")


@torch.inference_mode()
def encode_bank(keys, loader, encoder, clip_model, clip_processor, batch_size):
    dino_values, clip_values = [], []
    for start in range(0, len(keys), batch_size):
        images = [loader(key) for key in keys[start:start + batch_size]]
        dino_values.append(encoder.encode(images))
        pixels = torch.stack([clip_processor(im) for im in images]).cuda()
        clip_values.append(clip_model.encode_image(pixels).float().cpu().numpy())
        for im in images:
            im.close()
        if start == 0 or (start//batch_size + 1) % 30 == 0 or start + batch_size >= len(keys):
            print(f"Image feature pairs: {min(start + batch_size, len(keys))}/{len(keys)}", flush=True)
    return np.concatenate(dino_values), np.concatenate(clip_values)


@torch.inference_mode()
def gene_scores(task, lookup, dino_features, clip_features, clip_model, head, tokenize):
    ids = np.asarray([[lookup[key] for key in group] for group in task["galleries"]])
    refs = np.asarray([lookup[key] for key in task["refs"]])
    slots = np.asarray(task["slots"])
    clip_scores, dino_scores = [], []
    for lo in range(0, len(refs), 128):
        hi = lo + 128
        tokens = tokenize(task["captions"][lo:hi], truncate=True).cuda()
        texts = clip_model.encode_text(tokens).float()
        r = torch.from_numpy(clip_features[refs[lo:hi]]).cuda()
        pictures = F.normalize(torch.from_numpy(clip_features[ids[lo:hi]]).cuda(), dim=-1)
        clip_scores.append((head(r, texts)[:, None, :] * pictures).sum(dim=-1).cpu().numpy())
        dino_scores.append(centrality(dino_features[ids[lo:hi]].astype(np.float64)))
    raw, prior = np.concatenate(clip_scores), np.concatenate(dino_scores)
    corrected = standardize_scores(raw) + standardize_scores(prior)
    if not (np.isfinite(raw).all() and np.isfinite(prior).all() and np.isfinite(corrected).all()):
        raise ValueError("Non-finite official scores")
    return raw, prior, corrected, slots


def query_cluster_intervals(values, reference_ids):
    """Report the official query-macro estimand, with paired reference-image bootstrap."""
    _, reference = np.unique(reference_ids, return_inverse=True)
    n = len(set(reference))
    counts = np.bincount(reference)
    totals = np.column_stack([np.bincount(reference, weights=metric) for metric in values.T])
    rng = np.random.default_rng(SEED)
    sampled = []
    for i in range(0, 12000, 200):
        draw = rng.integers(n, size=(min(12000 - i, 200), n))
        sampled.append(totals[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None])
    ranges = np.quantile(np.concatenate(sampled), [.025, .975], axis=0).T
    return [dict(mean=float(values[:, k].mean()), ci95=interval.tolist(), participants=n)
            for k, interval in enumerate(ranges)]


def genecis(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    subset = tuple(args.tasks) if args.tasks else TASKS
    tasks = {name: geneset(args.assets, name) for name in subset}
    encoder = DINO(args.assets)
    model, head, processor, tokenize, weights = official_clip(args.assets)
    rows = []
    for suffix in ("object", "attribute"):
        by_task = {name: task for name, task in tasks.items() if name.endswith(suffix)}
        if not by_task:
            continue
        keys = sorted({key for task in by_task.values() for key in task["refs"]} |
                      {key for task in by_task.values() for group in task["galleries"] for key in group})
        lookup = {key: i for i, key in enumerate(keys)}
        if suffix == "object":
            with ZipFile(args.coco) as archive:
                def from_coco(key):
                    with Image.open(BytesIO(archive.read(f"val2017/{key[0]:012d}.jpg"))) as img:
                        return img.convert("RGB")
                dino_features, clip_features = encode_bank(keys, from_coco, encoder, model, processor, args.batch_size)
        else:
            # Fail loudly before evaluating any attribute template if its official image is missing.
            missing = {key[0] for key in keys if not (args.assets / "visual_genome" / f"{key[0]}.jpg").is_file()}
            if missing:
                raise FileNotFoundError(f"{len(missing)} original Visual Genome test JPEGs are missing")
            dino_features, clip_features = encode_bank(keys, attribute_loader(args.assets), encoder, model,
                                                     processor, args.batch_size)
        for name, task in by_task.items():
            raw, center, fused, slots = gene_scores(task, lookup, dino_features, clip_features, model, head, tokenize)
            images = np.asarray([ref[0] for ref in task["refs"]])
            original_hit, gallery_hit, fused_hit = (best_hit(value, slots) for value in (raw, center, fused))
            estimates = query_cluster_intervals(np.stack((gallery_hit, original_hit, fused_hit,
                                                         fused_hit-original_hit, gallery_hit-1/raw.shape[1]), axis=1), images)
            gallery, original, with_prior, delta, gallery_minus_chance = estimates
            row = dict(benchmark=f"GeneCIS {LABELS[TASKS.index(name)]}", n_queries=len(raw),
                       n_clusters=len(set(images)), candidates=raw.shape[1], chance=exact(1/raw.shape[1]),
                       gallery_only=gallery, bayes=None, original=original, with_prior=with_prior, delta=delta,
                       gallery_minus_chance=gallery_minus_chance, target_frequency_tv=None,
                       cluster_unit="reference image", neutral_target_position_counts=dict(sorted(Counter(slots.tolist()).items())),
                       official_target_slot=0, official_target_slot_frequency=1., annotation_sha256=task["annotation_sha256"],
                       duplicate_image_or_crop_rows=task["duplicate_image_or_crop_rows"])
            rows.append(row)
            np.savez_compressed(out / f"genecis_{name}.npz", original=raw, centrality=center, with_prior=fused,
                                target_slot=slots, reference_image_id=images, condition=task["captions"])
            print(row["benchmark"], {k: row[k]["mean"] if row[k] else None for k in METRICS},
                  delta["ci95"], flush=True)
        write_json(out / f"genecis_{suffix}.json", dict(rows=[row for row in rows if row["benchmark"].endswith(suffix.title())],
            repo_revision=GENECIS_REV, checkpoint="authors' CC3M ViT-B/16 + learned Combiner (Appendix Table 6)",
            weights_sha256=weights, dino_revision=DINO_REVISION, feature_bank_unique=len(keys),
            candidate_order="canonical sort by image ID and official instance bounding box"))


def report(args):
    folder = args.out
    evd_data = json.loads((folder / "evd.json").read_text(encoding="utf-8"))
    gene_data = [json.loads((folder / f"genecis_{suffix}.json").read_text(encoding="utf-8"))
                 for suffix in ("attribute", "object")]
    if gene_data[0]["weights_sha256"] != gene_data[1]["weights_sha256"]:
        raise ValueError("The GeneCIS tasks must use the same frozen checkpoint")
    rows = evd_data["rows"] + [row for data in gene_data for row in data["rows"]]
    by_name = {row["benchmark"]: row for row in rows}
    order = ("EVD-Bench Hard-10", "EVD-Bench Balanced-10", *(f"GeneCIS {label}" for label in LABELS))
    if set(by_name) != set(order) or len(rows) != len(order):
        raise ValueError("All six requested benchmark conditions must be present exactly once")
    rows = [by_name[key] for key in order]
    assert [r["n_queries"] for r in rows[2:]] == [2000, 2112, 1960, 1960]
    assert [r["candidates"] for r in rows] == [10, 10, 10, 15, 15, 15]

    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        metadata = ("benchmark", "n_queries", "n_clusters", "cluster_unit", "candidates", "target_frequency_tv")
        csv_fields = (*METRICS, "gallery_minus_chance")
        columns = []
        for name in csv_fields:
            unit = "pp" if name in ("delta", "gallery_minus_chance") else "percent"
            columns.extend([f"{name}_{unit}", f"{name}_ci95_low_{unit}", f"{name}_ci95_high_{unit}"])
        writer.writerow([*metadata, *columns])
        for row in rows:
            values = []
            for name in csv_fields:
                item = row.get(name)
                if item is None:
                    values.extend(["N/A", "", ""])
                    continue
                interval = item["ci95"]
                values.extend([f"{100 * item['mean']:.8f}",
                               *(f"{100 * endpoint:.8f}" for endpoint in interval)] if interval else
                              [f"{100 * item['mean']:.8f}", "", ""])
            writer.writerow([*(row.get(name) for name in metadata), *values])

    tex = [r"\begin{table*}[t]", r"\centering\small",
           r"\caption{Existing retrieval benchmarks. Top-1 in percent. Delta is the paired change in percentage points with a 95\% interval. The reconstructed EVD-Bench protocol uses frozen NEAR + DreamSim scores.}",
           r"\label{tab:existing-retrieval-audit}", r"\adjustbox{max width=\textwidth}{\begin{tabular}{lrrrrrr}",
           r"\toprule", r"Benchmark & Chance & Gallery-only & Bayes & Original & +Prior & Delta \\ \midrule"]
    for row in rows:
        delta = row["delta"]
        lo, hi = delta["ci95"]
        values = [f"{100 * row[m]['mean']:.2f}" if row[m] is not None else "N/A" for m in METRICS[:-1]]
        delta_cell = rf"${100*delta['mean']:+.2f}$ {{\scriptsize $[{100*lo:+.2f}, {100*hi:+.2f}]$}}"
        tex.append(" & ".join([row["benchmark"], *values, delta_cell]) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])
    (folder / "table.tex").write_text("\n".join(tex), encoding="utf-8")

    hard, balanced, *gene = rows
    significant_gallery = sum(row["gallery_minus_chance"]["ci95"][0] > 0 for row in gene)
    significant_benefit = sum(row["delta"]["ci95"][0] > 0 for row in gene)
    significant_penalty = sum(row["delta"]["ci95"][1] < 0 for row in gene)
    low_gain = min(row["delta"]["mean"] for row in gene) * 100
    high_gain = max(row["delta"]["mean"] for row in gene) * 100
    paragraph = (
        "We audit EVD-Bench (preprint) and GeneCIS (CVPR 2023) with position-neutral candidates. "
        f"Reconstructing the published EVD-Bench Hard-10 rule yields {100 * hard['gallery_only']['mean']:.2f}% gallery-only "
        f"Top-1 and a {100 * hard['bayes']['mean']:.2f}% rule-derived Bayes score. "
        f"Adding centrality to frozen NEAR + DreamSim changes accuracy by {100 * hard['delta']['mean']:+.2f} "
        f"points on Hard-10 and {100 * balanced['delta']['mean']:+.2f} on Balanced-10. "
        f"The rotation holds galleries and weights fixed, with target-frequency TV {balanced['target_frequency_tv']:.3f}. "
        f"On unmodified GeneCIS templates, gallery-only centrality exceeds chance with paired 95% intervals "
        f"above zero in {significant_gallery}/4 tasks. With the released ViT-B/16 Combiner, fusion changes "
        f"Top-1 by {low_gain:+.2f} to {high_gain:+.2f} points, with {significant_benefit} positive and "
        f"{significant_penalty} negative intervals excluding zero. This intervention measures sensitivity "
        "to explicit gallery information. Attribution to the original model requires separate evidence."
    )
    assert 100 <= len(paragraph.split()) <= 150
    (folder / "paragraph_en.md").write_text("## Auditing Existing Retrieval Benchmarks\n\n" + paragraph + "\n",
                                              encoding="utf-8")
    append = f"""# Reproduction notes

## EVD-Bench Hard-10

Use the 200 THINGS-EEG2 test photos and [the v1 preprint’s Appendix E.4](https://arxiv.org/html/2611.30061v1). No official candidate archive was located. For the reconstruction, encode the photos with `facebook/dinov2-base` revision `{DINO_REVISION}`, using the released resize-short-edge-256 and center-crop-224 input transform and normalized CLS embedding. Choose the nine nearest other photos by cosine and order each set by photo identity. There were {evd_data['boundary_ties']} exact ties across the ninth-neighbor boundary. The rule-derived Bayes score enumerates the possible 200 uniformly weighted anchors before scoring EEG, merges identical candidate sets and sums the maximum joint probability for each set. The reconstruction produced {evd_data['unique_galleries']} distinct sets from {evd_data['gallery_count']} anchors.

Replay identical archived within-subject NEAR + DreamSim scores across arms. There are ten participants and 24 stored single-trial query entries per target per participant, with two training seeds averaged within participant. Balanced-10 uses the same sets, order and gallery weights, with equal mass on the corresponding real EEG for each candidate. The two target marginals differ by TV {balanced['target_frequency_tv']:.4f}. The same 12,000 participant bootstrap draws provide paired intervals. These are project-model scores under an external protocol.

## GeneCIS

Use [the authors' CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/html/Vaze_GeneCIS_A_Benchmark_for_General_Conditional_Image_Similarity_CVPR_2023_paper.html), [official code and templates](https://github.com/facebookresearch/genecis/tree/{GENECIS_REV}), and [ViT-B/16 + learned CC3M Combiner release](https://github.com/facebookresearch/genecis/blob/{GENECIS_REV}/DOWNLOAD.md). The loader prepends every target at index zero. Keep all official gallery members and choose their order by photo ID and original instance box, without using position in scoring. Only the gallery members contribute to the DINOv2 centrality baseline. Instance cropping and padding use the authors' VAW loader. Retrieve the original JPEGs selectively from [Stanford's Visual Genome archive](https://cs.stanford.edu/people/rak248/VG_100K_2/images.zip), and use local COCO 2017 validation JPEGs for object tasks. The author's checkpoint and combiner are evaluated with the original OpenAI CLIP image transform, tokenizer, image and text encoders, and the original normalized-gallery score. The audit yields a mean unfused Top-1 of {np.mean([row['original']['mean'] for row in gene])*100:.2f}% across tasks. The generator kernel is unavailable, so the GeneCIS Bayes column is N/A. GeneCIS intervals resample reference-image clusters with 12,000 shared draws and preserve query weighting.

## Shared scoring and commands

Centrality is the mean DINOv2 cosine to the other candidates. Within-gallery z-scores of raw retrieval and centrality are added with coefficient one. Ties receive fractional Top-1 credit. The unchanged GeneCIS templates have {sum(row['duplicate_image_or_crop_rows'] for row in gene)} queries containing a repeated image or crop. Identical crops share an embedding and receive equal scores regardless of their stored positions. `results.csv` includes unadjusted, condition-wise 95% intervals. Results given by an exact candidate-set enumeration or uniform guessing have no sampling interval. The NPZ and JSON artifacts preserve the positions, scores and hashes used in these calculations. All checkpoints are frozen.

Place the pinned GeneCIS checkout at `datasets/ExternalRetrievalAudit/genecis` and [the OpenAI CLIP checkout](https://github.com/openai/CLIP/tree/{CLIP_REV}) at `datasets/ExternalRetrievalAudit/openai-clip`. Save the author's `vitb16_backbone.pt` and `vitb16_combiner_head.pt` in `datasets/ExternalRetrievalAudit`. Place `config.json`, `preprocessor_config.json`, and `model.safetensors` from [the pinned DINOv2 snapshot](https://huggingface.co/facebook/dinov2-base/tree/{DINO_REVISION}) in the `DINOv2` subdirectory. The commands below use the existing THINGS stimulus ZIP and NEAR + DreamSim score archive, and COCO `val2017.zip` at the default `--things`, `--results` and `--coco` paths documented by `--help`.

```powershell
$py = 'python'
$base = 'datasets/ExternalRetrievalAudit'
$out = 'research/rsvp_benchmark/results/external_retrieval_audit_repro'
& $py download_tools/fetch_genecis_visual_genome.py --repo "$base/genecis" --out "$base/visual_genome"
& $py research/rsvp_benchmark/audit_existing_retrieval.py evd --assets $base --out $out
& $py research/rsvp_benchmark/audit_existing_retrieval.py genecis --assets $base --out $out --tasks focus_object change_object
& $py research/rsvp_benchmark/audit_existing_retrieval.py genecis --assets $base --out $out --tasks focus_attribute change_attribute --batch-size 56
& $py research/rsvp_benchmark/audit_existing_retrieval.py report --assets $base --out $out
```
"""
    (folder / "reproduction.md").write_text(append, encoding="utf-8")
    print(f"Wrote six audited rows and a {len(paragraph.split())}-word standalone paragraph", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evd", "genecis", "report"))
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--things", type=Path, default=Path("datasets/THINGS-EEG2_NEMAR_v1.1.1"))
    parser.add_argument("--coco", type=Path, default=Path("datasets/CrossModalAudit/COCO2017/val2017.zip"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    if args.mode == "evd":
        evd(args)
    elif args.mode == "genecis":
        genecis(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
