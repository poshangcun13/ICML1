"""Rebuild the 64-image ORHA base-encoder control with the matched transform."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from neurodisc_dreamsim import load_cls_model
from neurodisc_benchmark import sha256, write_json


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = args.assets / "dino_vitbase16_pretrain.pth"
    adapter = args.assets / "dreamsim_official/dino_vitb16_single_lora"
    if sha256(weights) != "bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e":
        raise ValueError("Unexpected DINO weights")
    if sha256(args.stimuli) != "e04d57a345c28360bb416e9a4f0e08af1dc04a3a5097b77612da671fc764388d":
        raise ValueError("Unexpected stimulus archive")
    model, transform = load_cls_model(weights, adapter)
    with ZipFile(args.stimuli) as z:
        names = sorted((n for n in z.namelist() if n.endswith(".jpg")), key=lambda n: int(Path(n).stem))
        assert [int(Path(n).stem) for n in names] == list(range(1, 65))
        blobs = [z.read(n) for n in names]
    features = []
    with model.disable_adapter():
        for start in (0, 32):
            batch = []
            for blob in blobs[start:start + 32]:
                with Image.open(BytesIO(blob)) as img:
                    batch.append(transform(img))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vectors = model.embed(torch.cat(batch).cuda())
            features.append(normalize(vectors.float(), dim=1).cpu().numpy())
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out / "dino_base.npy", np.concatenate(features))
    write_json(args.out / "receipt.json", dict(archive_sha256=sha256(args.stimuli),
               weights_sha256=sha256(weights), n=64, aligned_to="orha_photo_benchmark_v1"))


if __name__ == "__main__":
    main()
