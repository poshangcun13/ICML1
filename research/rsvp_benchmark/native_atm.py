"""Retrain the pinned ATMS author encoder on continuous THINGS-EEG2."""

import argparse
import ast
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import requests
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from data import raw_splits, visuals
from model import contrastive, metrics
from run import neighbor_diagnostics

REVISION = "49cb3a20a0c1fd35fd2955f78d0e4d0f2939c70d"
LAYERS = {
    "models/subject_layers/Embed.py": (
        "c570804bb4817ba6902830cbe6855981bee601816f3191c832b26919d9e724fe",
        ("PositionalEmbedding", "TimeFeatureEmbedding", "SubjectEmbedding", "DataEmbedding")),
    "models/subject_layers/SelfAttention_Family.py": (
        "57d260ba4e0f1f474f6735929598112554fcddff16a6d81160d6eaf89a5dc7b1",
        ("FullAttention", "AttentionLayer")),
    "models/subject_layers/Transformer_EncDec.py": (
        "7b26f4459735c341f161011f6bc24b9deb8ecc3bcf61e4f15431998272a44fb4",
        ("EncoderLayer", "Encoder")),
    "models/loss.py": ("df55b80c98fb24ec2f940d26f73df84a0f9518db17537ccaa4df955179212118", ("ClipLoss",)),
    "Retrieval/ATMS_retrieval.py": (
        "b07626ae3b9ba3acbad5a06fb74be85e37ac4331757c11ada5ef2f8ebecd7021",
        ("Config", "iTransformer", "PatchEmbedding", "FlattenHead", "ResidualAdd", "Enc_eeg", "Proj_eeg", "ATMS")),
}


class Rearrange(nn.Module):
    """The only layout transform used by the selected ATMS classes."""

    def __init__(self, shape):
        super().__init__()
        if shape != "b e (h) (w) -> b (h w) e":
            raise ValueError(f"Unexpected author layout {shape}")

    def forward(self, x):
        return x.flatten(2).transpose(1, 2)


def author_encoder(cache):
    cache.mkdir(exist_ok=True)
    environment = dict(nn=nn, torch=torch, F=F, np=np, math=math,
                       sqrt=math.sqrt, Tensor=Tensor, Rearrange=Rearrange)
    for path, (digest, names) in LAYERS.items():
        source = cache / Path(path).name
        if source.exists():
            body = source.read_text(encoding="utf-8")
        else:
            url = f"https://api.github.com/repos/ncclab-sustech/EEG_Image_decode/contents/{path}?ref={REVISION}"
            request = requests.get(url, timeout=15)
            request.raise_for_status()
            body = base64.b64decode(request.json()["content"]).decode("utf-8").replace("\r\n", "\n")
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != digest:
            raise ValueError(f"Author source digest mismatch: {path}")
        if not source.exists():
            source.write_text(body, encoding="utf-8")
        parsed = ast.parse(body)
        # The upstream script's command line entry and I/O do not run here.
        blocks = [node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name in names]
        if {block.name for block in blocks} != set(names):
            raise ValueError(f"Missing author layer in {path}")
        exec(compile(ast.Module(body=blocks, type_ignores=[]), path, "exec"), environment)
    return environment["ATMS"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--train-runs", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--latency", choices=(600, 1000), type=int, default=600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
    config.update(subjects=args.subjects, train_runs=args.train_runs, epochs=args.epochs, batch_size=128,
                  seeds=[20261123], neural_methods=["atm_author"], device="cuda")
    (args.out / "run.json").write_text(json.dumps({"source": "native_author_atm", "config": config,
        "latency": args.latency, "revision": REVISION, "cache": "pinned_sources", "torch": torch.__version__},
        indent=2), encoding="utf-8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    Encoder = author_encoder(args.out / "pinned_sources")
    visual = visuals()
    seed = config["seeds"][0]
    results = []
    for subject in args.subjects:
        print(f"Author ATMS encoder for subject {subject:02d}", flush=True)
        fit, val, test = raw_splits(subject, config, visual, native_atm=True)
        limit = args.latency//4
        mean = fit.eeg[..., :limit].mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(fit.eeg[..., :limit].std(axis=0, dtype=np.float64).astype(np.float32), 1e-8)
        feats = [np.pad((split.eeg[..., :limit]-mean)/scale, ((0, 0), (0, 0), (0, 250-limit)))
                 for split in (fit, val, test)]
        val_gallery, val_true = np.unique(val.ids, return_inverse=True)
        folder = args.out / f"sub-{subject:02d}"
        folder.mkdir()
        (folder / "split.json").write_text(json.dumps(test.metadata, indent=2), encoding="utf-8")
        np.savez_compressed(folder / "indices.npz", training_ids=fit.ids, validation_ids=val.ids,
                            test_ids=test.ids, previous=test.previous, following=test.following,
                            foil_previous=test.foil_previous, foil_following=test.foil_following)

        class AtmWrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.native = Encoder()

            def forward(self, x):
                return self.native(x, torch.full((len(x),), subject, device=x.device, dtype=torch.long))

        start = time.perf_counter()
        with (folder / f"long_atm_author_{seed}_training.jsonl").open("w", encoding="utf-8") as trace:
            def log(row):
                trace.write(json.dumps(row)+"\n")
                trace.flush()
                print(f"  epoch {row['epoch']}: val MRR {row['validation']['mrr']:.4f}", flush=True)

            scores, details = contrastive(
                "atm_author", feats[0], visual["train"][fit.ids], fit.ids, feats[1],
                visual["train"][val_gallery], val_true, feats[2], visual["test"], config, seed, log, AtmWrapper)
        np.save(folder / f"long_atm_author_{seed}_scores.npy", scores)
        row = dict(subject=subject, window="long", method="atm_author", seed=seed, n=len(test.ids),
                   seconds=time.perf_counter()-start, **details, **metrics(scores, test.ids),
                   neighbors=neighbor_diagnostics(scores, test, visual["test"]))
        results.append(row)
        print(json.dumps(row), flush=True)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
