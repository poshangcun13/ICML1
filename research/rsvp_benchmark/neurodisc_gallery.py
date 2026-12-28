"""Extract pinned DINOv2 final-layer visual features for the selected images."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import timm
from timm.models.vision_transformer import checkpoint_filter_fn
import torch
from torch.nn import functional as F

from fetch_data import CACHE
from frontier_features import (ASSETS, DINO_SHA, IMAGE_SIZE, TEST_ZIP_SHA, TRAIN_ZIP_SHA,
                               digest, tensor)


@torch.inference_mode()
def features(archive, subset, indices, metadata, model):
    results = []
    with ZipFile(archive) as source:
        entries = {"/".join(name.split("/")[-2:]): name
                   for name in source.namelist() if name.lower().endswith(".jpg")}
        for start in range(0, len(indices), 64):
            batch = []
            for number in indices[start:start+64]:
                key = f"{metadata[subset+'_img_concepts'][number]}/{metadata[subset+'_img_files'][number]}"
                with Image.open(BytesIO(source.read(entries[key]))) as image:
                    batch.append(ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                                              method=Image.Resampling.BICUBIC))
            pixels = tensor(batch, (.485, .456, .406), (.229, .224, .225))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls = model.forward_features(pixels)[:, 0]
            results.append(F.normalize(cls.float(), dim=1).cpu().numpy())
            if start == 0 or start//64 % 24 == 0:
                print(f"DINOv2 {subset}: {start+len(batch)}/{len(indices)}", flush=True)
    result = np.concatenate(results)
    if result.shape != (len(indices), 384) or not np.isfinite(result).all():
        raise ValueError("Invalid DINOv2 final CLS features")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = CACHE / "stimuli" / "training_images.zip"
    test = CACHE / "stimuli" / "test_images.zip"
    weight = ASSETS / "dinov2_vits14_pretrain.pth"
    hashes = {path.name: digest(path, expected) for path, expected in
              ((train, TRAIN_ZIP_SHA), (test, TEST_ZIP_SHA), (weight, DINO_SHA))}
    metadata = np.load(CACHE / "stimuli" / "image_metadata.npy", allow_pickle=True).item()
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", img_size=IMAGE_SIZE,
                              pretrained=False, num_classes=0)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint_filter_fn(state, model), strict=True)
    model.cuda().eval()
    with np.load(args.design, allow_pickle=False) as spec:
        subsets = {k: spec[k] for k in ("fit", "val", "fine")}
    combined = np.concatenate(list(subsets.values()))
    indices = np.arange(200)
    arrays = {"train_ids": combined, "test_ids": indices,
              "test": features(test, "test", indices, metadata, model),
              "train": features(train, "train", combined, metadata, model)}
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "gallery.npz"
    np.savez_compressed(path, **arrays)
    (args.out / "manifest.json").write_text(json.dumps(dict(
        architecture="DINOv2 ViT-S/14", token="final normalized CLS", image_size=IMAGE_SIZE,
        source_sha256=hashes, design_sha256=digest(args.design), gallery_sha256=digest(path),
        train_images=len(combined), test_images=len(indices), precision="BF16 inference", timm=timm.__version__,
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
