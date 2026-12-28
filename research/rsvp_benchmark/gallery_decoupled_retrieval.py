"""Single-model query likelihood learning under an explicit gallery sampling kernel."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gallery_decoder_round1 import coverage_designs, eval_context, held_things
from gallery_decoder_round2 import scoring_rows
from gallery_external_baselines import cohorts
from gallery_neurobridge import bridge_images, fit_time_prior
from gallery_recent_baselines import make_model
from neurodisc_benchmark import fit_standardizer, repetition_views, standardize, write_json
from neurodisc_vieeg import ViEEGEncoder
from run_gallery_protocols import SEEDS, fixed_interval


def partner_kernel(features, mixture, temperature):
    """P(hard partner | anchor) with a uniform base and full off-diagonal support."""
    n = len(features)
    unit = F.normalize(features.float())
    cosine = unit @ unit.T
    off_diagonal = ~torch.eye(n, dtype=torch.bool, device=features.device)
    logits = (cosine / temperature).masked_fill(~off_diagonal, -torch.inf)
    return (1 - mixture) * off_diagonal / (n - 1) + mixture * logits.softmax(dim=-1)


def gallery_offset(kernel, galleries, partners=1):
    """Log P(G|candidate), up to the common uniform completion constant."""
    weights = kernel[galleries[:, :, None], galleries[:, None, :]]
    probability = weights.sum(dim=-1)
    if partners == 2:
        mass = (kernel * (kernel.sum(dim=-1, keepdim=True) - kernel)).sum(dim=-1)[galleries]
        pair_mass = 2 * (weights[..., 1:] * weights.cumsum(dim=-1)[..., :-1]).sum(dim=-1)
        probability = pair_mass / mass
    return probability.log()


@torch.no_grad()
def sample_gallery(features, width, random_generator=None, mixture=.85, temperature=.08, partners=1):
    """Sample hard partners then fill the gallery uniformly without replacement."""
    n = len(features)
    width = min(width, n)
    positions = torch.arange(n, device=features.device)
    r = partner_kernel(features, mixture, temperature)
    partners = min(partners, width-1)
    if partners == 2:
        first = torch.multinomial(r * (r.sum(dim=-1, keepdim=True) - r), 1, generator=random_generator)
        second = torch.multinomial(r.scatter(1, first, 0.), 1, generator=random_generator)
        partner = torch.cat((first, second), dim=1)
    else:
        partner = torch.multinomial(r, 1, generator=random_generator)
    order = torch.rand(r.shape, device=r.device, generator=random_generator)
    order.fill_diagonal_(-1.)
    order.scatter_(1, partner, -1.)
    other = order.topk(width - 1 - partners, dim=-1, sorted=False).indices
    groups = torch.cat((positions[:, None], partner, other), dim=1)
    return groups, gallery_offset(r, groups, partners)


class EvidenceModel(nn.Module):
    def __init__(self, backbone, shape, image_dim, density):
        super().__init__()
        self.backbone = backbone
        channels, times = shape
        self.encoder = (ViEEGEncoder(channels) if backbone == "vieeg" else
                        make_model(backbone, channels, times, image_dim))
        self.radial = nn.Linear(image_dim, 1) if density == "gaussian" else None
        if self.radial is not None:
            nn.init.zeros_(self.radial.weight)
            nn.init.zeros_(self.radial.bias)

    def evidence(self, eeg):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vector = self.encoder(eeg)
        return F.normalize(vector.float())

    def image(self, features):
        radius = 1. if self.radial is None else 1. + .5 * self.radial(F.normalize(features)).tanh()
        if self.backbone == "neurobridge":
            features = self.encoder.project_image(features)
        return radius * F.normalize(features.float())

    def scores(self, queries, prototypes):
        similarity = queries @ prototypes.T
        if self.radial is not None:
            similarity = similarity - .5 * prototypes.square().sum(-1)
        return similarity


@torch.inference_mode()
def predict(model, eeg, pictures):
    model.eval()
    images = model.image(pictures)
    return torch.cat([model.scores(model.evidence(batch), images) for batch in eeg.split(256)]).cpu().numpy()


def validation_galleries(images, trials):
    unit = F.normalize(images.float())
    affinity = (unit @ unit.T).detach().cpu().numpy()
    np.fill_diagonal(affinity, -np.inf)
    neighbors = np.argsort(-affinity, axis=1, kind="stable")
    photo_rows = np.arange(len(images)*trials).reshape(len(images), trials)
    groups = [np.column_stack((np.arange(len(images)), neighbors[:, :k-1])) for k in (4, 8) if k <= len(images)]
    return [(group, photo_rows[group]) for group in groups]


def streams(args):
    if args.study == "things":
        with np.load(args.results / "neurodisc_benchmark_data_v1/design.npz", allow_pickle=False) as bank:
            split = {key: bank[key] for key in bank.files}
        options = SimpleNamespace(views=args.results / "gallery_rn50_neurobridge_views_v1/views.npz")
        bridge = bridge_images(options, split) if args.backbone == "neurobridge" else None
        for person, task, fit, val, test, images, ids in held_things(args.results, args.limit):
            image_key = "clip" if args.backbone == "enigma-reference" else "dreamsim"
            picture = images[image_key] if bridge is None else {**bridge, "test": bridge["official"]}
            yield person, task, fit, val, test, picture, images["dreamsim"], ids
        return
    options = SimpleNamespace(study=args.study, results=args.results, limit=args.limit,
                              views=args.results / f"gallery_external_views_{args.study}_v2/views.npz")
    for person, task, eeg, images, _, ids in cohorts(options):
        center, scale = fit_standardizer(eeg["fit"])
        fit, val, test = [standardize(eeg[key], center, scale) for key in ("fit", "val", "test")]
        if args.backbone == "enigma-reference":
            picture = images["clip_h14" if args.study == "alljoined" else "clip"]
        else:
            picture = images["dreamsim"] if args.backbone == "alignvis" else images["vieeg"]
        yield str(person), task, fit, val, repetition_views(test)["k1"], picture, images["dreamsim"], ids


def train(args, fit, val, picture, vision, seed, person, task, journal):
    torch.manual_seed(seed)
    batches = torch.Generator(device=fit.device).manual_seed(seed + 1)
    galleries = torch.Generator(device=fit.device).manual_seed(seed + 2)
    model = EvidenceModel(args.backbone, fit.shape[2:], picture["fit"].shape[-1], args.density).cuda()
    initializer = getattr(args, "initialize_joint", None)
    if initializer is not None:
        model.load_state_dict(torch.load(initializer / f"{task}_{seed}.pt", weights_only=True, map_location="cpu"))
    initial_state = getattr(args, "initial_state", None)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    lr = args.lr if args.lr is not None else (3e-4 if args.backbone == "neurobridge" else 1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=lr / 5)
    if args.backbone == "neurobridge":
        fit = fit_time_prior(fit, seed)
    take = np.linspace(0, len(val)-1, min(args.validation_photos, len(val)), dtype=int)
    query = val[take].flatten(0, 1)
    truth = np.repeat(np.arange(len(take)), val.shape[1])
    rows = np.arange(len(truth))
    validation_groups = (validation_galleries(vision["val"][take], val.shape[1])
                         if getattr(args, "selection", "full") == "balanced" else [])
    selected = None
    best_state = None

    def validation(epoch, loss):
        prediction = predict(model, query, picture["val"][take])
        score = prediction[rows, truth, None]
        full_mrr = float(np.mean(1 / (1 + (prediction > score).sum(axis=1))))
        val_top1 = float((prediction.argmax(1) == truth).mean())
        balanced_mrr = []
        for group, grouped_rows in validation_groups:
            local = prediction[grouped_rows[:, :, :, None], group[:, None, None, :]]
            correct = np.take_along_axis(local, np.arange(group.shape[1])[None, :, None, None], axis=-1)
            balanced_mrr.append(float(np.mean(1 / (1 + (local > correct).sum(-1)))))
        selection = (full_mrr + np.mean(balanced_mrr))/2 if balanced_mrr else full_mrr
        return dict(person=person, task=task, seed=seed, epoch=epoch, full_mrr=full_mrr,
                    val_top1=val_top1, val_balanced_mrr=balanced_mrr, selection=float(selection), loss=loss)

    if initializer is not None or initial_state is not None:
        selected = validation(0, None)
        journal.write(json.dumps(selected, allow_nan=False) + "\n")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = []
        for idx in torch.randperm(len(fit), device=fit.device, generator=batches).split(args.batch_size):
            if len(idx) < 2:
                continue
            if isinstance(fit, torch.Tensor):
                repeat = torch.randint(fit.shape[1], (len(idx),), device=fit.device, generator=batches)
                query_batch = fit[idx, repeat]
            else:
                query_batch = fit.draw(idx, batches)
            if (args.repeat_mix > 0 or getattr(args, "reserve_repeat_draws", False)) and fit.shape[1] > 1:
                other = (repeat + torch.randint(1, fit.shape[1], (len(idx),), device=fit.device,
                                               generator=batches)) % fit.shape[1]
                mix_repeats = torch.rand((len(idx), 1, 1), device=fit.device, generator=batches) < args.repeat_mix
                query_batch = torch.where(mix_repeats, (query_batch + fit[idx, other]) / 2, query_batch)
            images = picture["fit"][idx]
            theta = model.evidence(query_batch)
            logits = args.scale * model.scores(theta, model.image(images))
            label = torch.arange(len(idx), device=fit.device)
            loss = .5 * (F.cross_entropy(logits, label) + F.cross_entropy(logits.T, label))
            risk = getattr(args, "gallery_risk", "original")
            if risk != "original":
                group, prior = sample_gallery(vision["fit"][idx], args.width, galleries,
                                              temperature=args.partner_temperature, partners=args.partners)
                loss = (1 - args.hard_weight) * loss + args.hard_weight * intervention_loss(logits, group, prior, risk)
            elif args.objective != "uniform":
                group, prior = sample_gallery(vision["fit"][idx], args.width, galleries,
                                              temperature=getattr(args, "partner_temperature", .08),
                                              partners=getattr(args, "partners", 1))
                scores = logits.gather(1, group)
                if args.objective == "corrected":
                    scores = scores + prior
                conditional = F.cross_entropy(scores, torch.zeros_like(label))
                if args.rotation_weight:
                    # Each possible target contributes its own real query in the same gallery.
                    # The target role is uniform after intervention, so its offset cancels.
                    rotated = logits[group[:, :, None], group[:, None, :]]
                    rotation = F.cross_entropy(rotated.flatten(0, 1),
                                               torch.arange(group.shape[1], device=fit.device).repeat(len(group)))
                    conditional = (1 - args.rotation_weight) * conditional + args.rotation_weight * rotation
                loss = (1 - args.hard_weight) * loss + args.hard_weight * conditional
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            running.append(loss.detach())
        scheduler.step()
        if epoch % getattr(args, "validation_period", 1) and epoch != args.epochs:
            continue
        record = validation(epoch, float(torch.stack(running).mean()))
        journal.write(json.dumps(record, allow_nan=False) + "\n")
        if selected is None or record["selection"] > selected["selection"]:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            selected = record
    model.load_state_dict(best_state)
    return model, selected, best_state


def intervention_loss(logits, group, prior, mode):
    """Estimate uniform-target conditional risk on an explicit hard gallery law."""
    width = group.shape[1]
    per_role = logits[group[:, :, None], group[:, None, :]]
    targets = torch.arange(width, device=logits.device).repeat(len(group))
    losses = F.cross_entropy(per_role.flatten(0, 1), targets, reduction="none").reshape(-1, width)
    if mode == "rotation":
        return losses.mean()
    # Raw group risk can be estimated from the observed anchor via its conditional
    # probability, or by integrating losses over all counterfactual target roles.
    propensity = prior.softmax(dim=1)
    prior_information = (propensity * (propensity.clamp_min(1e-12).log() + np.log(width))).sum(dim=1)
    weight = 1 + 2 * prior_information
    if mode == "weighted-rotation":
        return (weight * losses.mean(dim=1)).sum() / weight.sum()
    if mode != "weighted-ipw":
        raise ValueError(f"Unknown intervention estimator {mode}")
    risk = losses[:, 0] / (width * propensity[:, 0])
    return (weight * risk).sum() / weight.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent / "results"
    parser.add_argument("--results", type=Path, default=root)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", choices=("things", "alljoined", "orha"), required=True)
    parser.add_argument("--backbone", choices=("neurobridge", "alignvis", "vieeg"))
    parser.add_argument("--objective", choices=("uniform", "uncorrected", "corrected"), default="corrected")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--validation-photos", type=int, default=128)
    parser.add_argument("--hard-weight", type=float, default=.5)
    parser.add_argument("--rotation-weight", type=float, default=0.)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--partners", type=int, choices=(1, 2), default=1)
    parser.add_argument("--partner-temperature", type=float, default=.08)
    parser.add_argument("--scale", type=float, default=1/.07)
    parser.add_argument("--density", choices=("cosine", "gaussian"), default="cosine")
    parser.add_argument("--repeat-mix", type=float, default=0.)
    parser.add_argument("--reserve-repeat-draws", action="store_true",
                        help="Preserve the data RNG stream when repeat averaging is disabled in an ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--initialize-joint", type=Path)
    parser.add_argument("--selection", choices=("full", "balanced"), default="full")
    args = parser.parse_args()
    args.backbone = args.backbone or ("neurobridge" if args.study == "things" else "vieeg")
    args.batch_size = args.batch_size or (16 if args.study == "orha" else 256)
    if (args.study == "things" and args.backbone == "vieeg") or (args.study != "things" and args.backbone == "neurobridge"):
        parser.error("Selected backbone does not have the necessary photo features for this cohort")
    if args.initialize_joint is not None:
        ancestor = json.loads((args.initialize_joint / "results.json").read_text(encoding="utf8"))
        provenance = ancestor["config"]
        if ancestor.get("subject_access") != "joint known subjects" or any(
            provenance[k] != getattr(args, k) for k in ("study", "backbone", "density", "objective")
        ):
            parser.error("Joint initializer must use the same cohort, backbone, density and objective")
    if (args.width < 2 or args.epochs < 1 or args.batch_size < 2 or args.partner_temperature <= 0 or
            not 0 <= args.hard_weight <= 1 or not 0 <= args.repeat_mix <= 1 or not 0 <= args.rotation_weight <= 1):
        parser.error("Invalid gallery objective or training budget")
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    write_json(args.out / "config.json", config)
    torch.backends.cudnn.benchmark = False
    start = perf_counter()
    designs = {} if args.validation_only else coverage_designs(args.results, args.study)
    contexts, rows, selections = {}, [], []
    with (args.out / "training.jsonl").open("x", encoding="utf8", buffering=1) as journal:
        for person, task, fit, val, (test, truth), picture, vision, ids in streams(args):
            picture = {k: torch.as_tensor(picture[k], device=fit.device, dtype=torch.float32)
                       for k in ("fit", "val", "test")}
            geometry = {k: torch.as_tensor(vision[k], device=fit.device, dtype=torch.float32) for k in ("fit", "val")}
            if not args.validation_only and task not in contexts:
                contexts[task] = {}
                for k in (4, 8):
                    check, gallery, mass = designs[task, k]
                    np.testing.assert_array_equal(check, ids)
                    contexts[task][k] = eval_context(vision["test"], truth, k, (gallery, mass))
            for seed in args.seeds:
                before = perf_counter()
                model, record, state = train(args, fit, val, picture, geometry, seed, person, task, journal)
                stem = f"{person}_{task}_{seed}"
                path = args.out / f"{stem}.pt"
                torch.save(state, path)
                selections.append({**record, "fit_seconds": perf_counter() - before,
                                   "parameters": sum(x.numel() for x in model.parameters())})
                if not args.validation_only:
                    scores = predict(model, test, picture["test"])
                    np.savez_compressed(args.out / f"{stem}.npz", scores=scores, labels=truth, ids=ids)
                    for (k, protocol), top1 in scoring_rows(scores, truth, contexts[task]).items():
                        rows.append(dict(person=person, task=task, seed=seed, k=k, protocol=protocol, top1=top1))
                print(args.study, person, task, seed, f"validation MRR={record['full_mrr']:.4f}",
                      f"{perf_counter()-before:.1f} s", flush=True)
    by_cell = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_cell[f"{row['k']}/{row['protocol']}"][row["person"]].append(row["top1"])
    summary = {key: fixed_interval([np.mean(x) for x in people.values()]) for key, people in by_cell.items()}
    write_json(args.out / "results.json", dict(config=config, selections=selections, rows=rows, summary=summary,
                                              seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
