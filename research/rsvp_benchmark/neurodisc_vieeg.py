"""ViEEG author encoder and three-view feature preparation for the held-out gallery."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from frontier_lite import AUTHOR_REVISION, author_vieeg


class ViEEGEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = author_vieeg(n_channel=channels)

    def forward(self, eeg):
        # Preserve the full epoch while matching the author graph's fixed 250 samples.
        eeg = F.interpolate(eeg, size=250, mode="linear", align_corners=False)
        return torch.cat([F.normalize(view, dim=-1) for view in self.encoder(eeg[:, None])], dim=-1)


def main():
    import open_clip
    from PIL import Image
    from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

    from fetch_data import CACHE
    from frontier_features import (ASSETS, CLIP_SHA, IMAGE_SIZE, TEST_ZIP_SHA, TRAIN_ZIP_SHA,
                                   VisualFeatures, digest, extract, tensor)
    from neurodisc_benchmark import sha256, write_json

    class Views(VisualFeatures):
        def __init__(self):
            self.mask_model = "lraspp"
            self.imagenet_mean = (.485, .456, .406)
            self.imagenet_std = (.229, .224, .225)
            self.hashes = dict(clip_rn50=digest(ASSETS/"RN50.pt", CLIP_SHA))
            with (ASSETS/"RN50.pt").open("rb") as source:
                weights = torch.jit.load(source, map_location="cpu").state_dict()
            self.clip = open_clip.create_model("RN50-quickgelu").visual
            self.clip.load_state_dict({k.removeprefix("visual."): v for k, v in weights.items()
                                       if k.startswith("visual.")})
            self.clip.cuda().eval()
            release = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
            self.mask = lraspp_mobilenet_v3_large(weights=release, progress=False).cuda().eval()
            self.hashes["lraspp"] = sha256(Path(torch.hub.get_dir())/"checkpoints"/release.url.split("/")[-1])

        @torch.inference_mode()
        def __call__(self, scenes):
            masks = self.alpha(scenes)
            black = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
            foreground = [Image.composite(scene, black, mask) for scene, mask in zip(scenes, masks)]
            views = [scenes, foreground, [mask.convert("RGB") for mask in masks]]
            image_batch = tensor(sum(views, []), (.48145466, .4578275, .40821073),
                                 (.26862954, .26130258, .27577711))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = self.clip(image_batch)
            branch = torch.stack(F.normalize(raw.float(), dim=-1).chunk(3), dim=1).flatten(1)
            return {"vec": F.normalize(branch, dim=1).cpu().numpy()}

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    begin = time.perf_counter()
    weights = Views()
    train, test = (CACHE/"stimuli"/f"{split}_images.zip" for split in ("training", "test"))
    checks = {source.name: digest(source, expected) for source, expected in
              ((train, TRAIN_ZIP_SHA), (test, TEST_ZIP_SHA))}
    meta = np.load(CACHE/"stimuli"/"image_metadata.npy", allow_pickle=True).item()
    with np.load(args.design, allow_pickle=False) as data:
        train_ids = np.concatenate([data[k] for k in ("fit", "val", "fine")])
        test_ids = data["official"]
    feature = extract(train, "train", train_ids, meta, weights, args.batch_size)
    feature.update(extract(test, "test", test_ids, meta, weights, args.batch_size))
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/"gallery.npz"
    np.savez_compressed(path, train_ids=train_ids, test_ids=test_ids, train=feature["train_vec"],
                        test=feature["test_vec"])
    write_json(args.out/"manifest.json", dict(design_sha256=sha256(args.design), source_sha256=checks,
               gallery_sha256=sha256(path), weight_sha256=weights.hashes, encoder_commit=AUTHOR_REVISION,
               total_seconds=time.perf_counter()-begin, visual_backbone="OpenAI CLIP RN50",
               mask="torchvision LRASPP-MobileNetV3-Large"))


if __name__ == "__main__":
    main()
