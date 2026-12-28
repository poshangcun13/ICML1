"""Run published NICE layers, image features, centers, objective and optimizer."""

import argparse
import ast
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F, init

from data import raw_splits, visuals
from fetch_nice import ASSETS, REVISION, fetch_nice
from model import metrics
from native_atm import Rearrange
from run import neighbor_diagnostics


def author_layers():
    text = (ASSETS / "nice_stand.py").read_text(encoding="utf-8")
    names = {"weights_init_normal", "PatchEmbedding", "ResidualAdd", "FlattenHead",
             "Enc_eeg", "Proj_eeg", "Proj_img"}
    blocks = [item for item in ast.parse(text).body
              if isinstance(item, (ast.ClassDef, ast.FunctionDef)) and item.name in names]
    if {item.name for item in blocks} != names:
        raise ValueError("NICE encoder source does not have the expected definitions")
    environment = dict(torch=torch, nn=nn, np=np, init=init, Tensor=Tensor, Rearrange=Rearrange)
    exec(compile(ast.Module(body=blocks, type_ignores=[]), "nice_stand.py", "exec"), environment)
    eeg = nn.Sequential(environment["Enc_eeg"](), environment["Proj_eeg"]())
    vision = environment["Proj_img"]()
    for model in (eeg, vision):
        model.apply(environment["weights_init_normal"])
    return eeg.cuda(), vision.cuda()


def image_arrays():
    names = ("clip_feature_maps_training", "clip_feature_maps_test", "center_clip")
    values = [np.load(ASSETS / "dnn_feature" / (name + ".npy"), allow_pickle=False).squeeze().astype(np.float32)
              for name in names]
    if [value.shape for value in values] != [(16540, 768), (200, 768), (200, 768)]:
        raise ValueError("Unexpected NICE feature dimensions")
    return values


def embedding(encoder, x):
    if x.ndim == 3:
        x = x[:, None]
    return F.normalize(encoder(x).float(), dim=-1)


def train_native(eeg, vision, x, y, vx, vy, config, log):
    random = np.random.default_rng(config["seeds"][0])
    optimizer = torch.optim.Adam(list(eeg.parameters()) + list(vision.parameters()),
                                 lr=config["learning_rate"], betas=tuple(config["adam_betas"]))
    best = None
    for epoch in range(1, config["epochs"] + 1):
        start = time.perf_counter()
        eeg.train()
        vision.train()
        losses = []
        for indices in torch.from_numpy(random.permutation(len(x))).cuda().split(config["batch_size"]):
            if len(indices) == 1:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                left = embedding(eeg, x[indices])
                right = embedding(vision, y[indices])
            logits = left @ right.T / config["temperature"]
            labels = torch.arange(len(indices), device=x.device)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))/2
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        eeg.eval()
        vision.eval()
        with torch.inference_mode():
            vleft = torch.cat([embedding(eeg, batch) for batch in vx.split(128)])
            logits = vleft @ embedding(vision, vy).T / config["temperature"]
            labels = torch.arange(len(vx), device=x.device)
            loss_val = float((F.cross_entropy(logits, labels)+F.cross_entropy(logits.T, labels))/2)
        loss_train = float(torch.stack(losses).mean())
        if not np.isfinite(loss_val) or not np.isfinite(loss_train):
            raise ValueError("Non-finite NICE loss")
        log(dict(epoch=epoch, seconds=time.perf_counter()-start, train_loss=loss_train,
                 validation_loss=loss_val))
        if best is None or loss_val < best[0]:
            best = (loss_val, epoch, [{key: value.detach().cpu().clone() for key, value in layer.state_dict().items()}
                                      for layer in (eeg, vision)])
    loss, epoch, weights = best
    for layer, state in zip((eeg, vision), weights):
        layer.load_state_dict(state)
    return loss, epoch


def evaluate(subject, config, args, visual, images, output):
    seed = config["seeds"][0]
    torch.manual_seed(seed)
    started = time.perf_counter()
    eeg, vision = author_layers()
    fit, val, test = raw_splits(subject, config, visual, native_atm=True)
    cutoff = args.latency // 4
    mean = fit.eeg[..., :cutoff].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(fit.eeg[..., :cutoff].std(axis=0, dtype=np.float64).astype(np.float32), 1e-8)
    x, vx, queries = (
        torch.from_numpy(np.pad((split.eeg[..., :cutoff] - mean)/scale,
                                ((0, 0), (0, 0), (0, 250-cutoff)))).cuda()
        for split in (fit, val, test)
    )
    train_img, test_img, centers = (torch.from_numpy(value).cuda() for value in images)
    output.mkdir()
    (output / "split.json").write_text(json.dumps(test.metadata, indent=2), encoding="utf-8")
    np.savez_compressed(output / "indices.npz", training_ids=fit.ids, validation_ids=val.ids,
                        test_ids=test.ids, previous=test.previous, following=test.following,
                        foil_previous=test.foil_previous, foil_following=test.foil_following)
    with (output / "training.jsonl").open("w", encoding="utf-8") as trace:
        def log(row):
            trace.write(json.dumps(row)+"\n")
            trace.flush()
            if row["epoch"] == 1 or row["epoch"] % 20 == 0 or row["epoch"] == config["epochs"]:
                print(f"subject {subject:02d} epoch {row['epoch']}: val {row['validation_loss']:.4f}", flush=True)

        loss, epoch = train_native(eeg, vision, x, train_img[fit.ids], vx, train_img[val.ids], config, log)
    with torch.inference_mode():
        query = torch.cat([embedding(eeg, batch) for batch in queries.split(128)])
        predictions = {"nice_author_center": (query @ centers.T).cpu().numpy(),
                       "nice_author_image": (query @ embedding(vision, test_img).T).cpu().numpy()}
    rows = []
    for method, scores in predictions.items():
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite NICE scores: {method}")
        np.save(output / f"long_{method}_{seed}_scores.npy", scores)
        rows.append(dict(subject=subject, method=method, seed=seed, window="long", seconds=time.perf_counter()-started,
                         n=len(test.ids), best_epoch=epoch, validation_loss=loss,
                         **metrics(scores, test.ids), neighbors=neighbor_diagnostics(scores, test, visual["test"])))
    print(json.dumps(rows), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--latency", type=int, choices=(600, 1000), default=1000)
    args = parser.parse_args()
    base = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    config = dict(subjects=args.subjects, train_runs=[1, 2, 3, 4, 5], test_session=base["test_session"],
                  split_seed=base["split_seed"], epochs=args.epochs, batch_size=args.batch_size,
                  seeds=[2023], learning_rate=.0002, temperature=.07, adam_betas=[.5, .999],
                  device="cuda", neural_methods=["nice_author_image", "nice_author_center"])
    digest = fetch_nice()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(source="native_author_nice", architecture_revision=REVISION, source_sha256=digest,
               latency=args.latency, precision="bfloat16-autocast-training", config=config,
               torch=torch.__version__, validation="training-only blocked concepts and sequences")
    (args.out / "run.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    visual, images = visuals(), image_arrays()
    rows = [row for subject in args.subjects
            for row in evaluate(subject, config, args, visual, images, args.out / f"sub-{subject:02d}")]
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
