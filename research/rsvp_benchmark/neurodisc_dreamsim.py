"""Extract DreamSim author features and its matched, adapter-disabled control."""

import argparse
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from torchvision import transforms
from dreamsim.config import dreamsim_args
from dreamsim.feature_extraction.extractor import ViTExtractor
from dreamsim.feature_extraction.vision_transformer import vit_base
from dreamsim.model import PerceptualModel
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

from fetch_data import CACHE
from frontier_features import TRAIN_ZIP_SHA, TEST_ZIP_SHA, digest
from neurodisc_benchmark import sha256, write_json


def load_cls_model(base, adapter):
    # DreamSim's single-DINO CLS route never uses the DINO projection head.
    backbone = vit_base(patch_size=16, num_classes=0)
    backbone.load_state_dict(torch.load(base, map_location="cpu", weights_only=True), strict=True)
    with patch.object(ViTExtractor, "create_model", return_value=backbone):
        model = PerceptualModel(**dreamsim_args["model_config"]["dino_vitb16"], device="cuda",
                                normalize_embeds=True)
    model = PeftModel.from_pretrained(model, str(adapter)).cuda().eval().requires_grad_(False)
    saved = load_file(str(adapter / "adapter_model.safetensors"))
    loaded = get_peft_model_state_dict(model)
    if loaded.keys() != saved.keys() or any(not torch.equal(loaded[k].cpu(), v) for k, v in saved.items()):
        raise ValueError("One or more author LoRA tensors did not load exactly")
    transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])

    def preprocess(image):
        return transform(image.convert("RGB")).unsqueeze(0)

    return model, preprocess


@torch.inference_mode()
def extract(archive, partition, ids, metadata, model, preprocess):
    results = {"dreamsim": [], "dreamsim_base": []}
    with ZipFile(archive) as source:
        entries = {"/".join(path.split("/")[-2:]): path for path in source.namelist()
                   if path.lower().endswith(".jpg")}
        for start in range(0, len(ids), 48):
            tensors = []
            for i in ids[start:start+48]:
                key = f"{metadata[partition+'_img_concepts'][i]}/{metadata[partition+'_img_files'][i]}"
                with Image.open(BytesIO(source.read(entries[key]))) as image:
                    tensors.append(preprocess(image))
            batch = torch.cat(tensors).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                adapted = model.embed(batch)
                with model.disable_adapter():
                    base = model.embed(batch)
            for name, features in (("dreamsim", adapted), ("dreamsim_base", base)):
                results[name].append(normalize(features.float(), dim=1).cpu().numpy())
            if start == 0 or (start//48) % 32 == 0:
                print(f"DreamSim pair {partition}: {start+len(batch)}/{len(ids)}", flush=True)
    return {name: np.concatenate(values) for name, values in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    begin = time.perf_counter()
    train, test = (CACHE / "stimuli" / f"{split}_images.zip" for split in ("training", "test"))
    checks = {p.name: digest(p, expected) for p, expected in ((train, TRAIN_ZIP_SHA), (test, TEST_ZIP_SHA))}
    adapter = args.assets / "dreamsim_official" / "dino_vitb16_single_lora"
    required = [args.assets / "dino_vitbase16_pretrain.pth", adapter / "adapter_config.json",
                adapter / "adapter_model.safetensors"]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Stage the official DreamSim release ZIP into --assets first")
    weights = {p.relative_to(args.assets).as_posix(): sha256(p) for p in required}
    model, preprocess = load_cls_model(required[0], adapter)
    meta = np.load(CACHE / "stimuli" / "image_metadata.npy", allow_pickle=True).item()
    with np.load(args.design, allow_pickle=False) as design:
        train_ids = np.concatenate([design[key] for key in ("fit", "val", "fine")])
        test_ids = design["official"]
    study = extract(train, "train", train_ids, meta, model, preprocess)
    official = extract(test, "test", test_ids, meta, model, preprocess)
    if np.allclose(study["dreamsim"], study["dreamsim_base"]):
        raise ValueError("The DreamSim LoRA switch has no effect")
    for name in study:
        if any(not np.isfinite(x).all() for x in (study[name], official[name])):
            raise ValueError(f"Nonfinite {name} embedding")
        directory = args.out / name
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / "gallery.npz"
        np.savez_compressed(path, train=study[name], test=official[name], train_ids=train_ids, test_ids=test_ids)
        write_json(directory / "manifest.json", dict(design_sha256=sha256(args.design), source_sha256=checks,
                   gallery_sha256=sha256(path), weight_sha256=weights, fp="BF16 forward, normalized FP32 output",
                   dreamsim=version("dreamsim"), peft=version("peft"), torch=torch.__version__,
                   backbone="DINO ViT-B/16 CLS", human_feedback_lora_enabled=(name == "dreamsim"),
                   total_shared_seconds=time.perf_counter()-begin))


if __name__ == "__main__":
    main()
