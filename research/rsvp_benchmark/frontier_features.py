"""Cache real image views for the lightweight ViEEG and DTHA runs."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.nn import functional as F

from data import raw_splits, visuals
from fetch_data import CACHE, ROOT

ASSETS = ROOT / "datasets" / "Visual_EEG_frontier_lite"
CLIP_SHA = "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"
DINO_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
U2NETP_SHA = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
TRAIN_ZIP_SHA = "dc9cc627141ba230641f729f84b80eb01f0a963d288c971eefcf76b4a7581f3a"
TEST_ZIP_SHA = "57ed472cd88f68ccf88e9ecbadf3da91ac222d8548684d5680be95bcf47ec14a"
SIGMAS = (1, 9, 27)
DINO_BLOCKS = (0, 2, 5)
IMAGE_SIZE = 224
BASE_CONFIG = Path(__file__).with_name("config.json")


def digest(path, expected=None):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return actual


def tensor(images, mean, std, size=IMAGE_SIZE, device="cuda"):
    batch = np.stack([np.asarray(image.resize((size, size), Image.Resampling.BICUBIC))
                      for image in images])
    pixels = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255
    return ((pixels - pixels.new_tensor(mean)[None, :, None, None])
            / pixels.new_tensor(std)[None, :, None, None])


class VisualFeatures:
    def __init__(self, mask_model):
        import open_clip
        import timm
        from timm.models.vision_transformer import checkpoint_filter_fn

        self.mask_model = mask_model
        self.hashes = {"RN50.pt": digest(ASSETS / "RN50.pt", CLIP_SHA),
                       "dinov2_vits14_pretrain.pth": digest(ASSETS / "dinov2_vits14_pretrain.pth", DINO_SHA)}
        with (ASSETS / "RN50.pt").open("rb") as stream:
            clip = torch.jit.load(stream, map_location="cpu")
        self.clip = open_clip.create_model("RN50-quickgelu").visual
        clip_state = {key.removeprefix("visual."): value for key, value in clip.state_dict().items()
                      if key.startswith("visual.")}
        self.clip.load_state_dict(clip_state)
        self.clip.cuda().eval()
        self.dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", img_size=IMAGE_SIZE,
                                      pretrained=False, num_classes=0)
        state = torch.load(ASSETS / "dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True)
        self.dino.load_state_dict(checkpoint_filter_fn(state, self.dino), strict=True)
        self.dino.cuda().eval()
        if mask_model == "u2netp":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.inter_op_num_threads = 1
            path = ASSETS / "u2netp.onnx"
            self.hashes[path.name] = digest(path, U2NETP_SHA)
            self.mask = ort.InferenceSession(path.read_bytes(), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        else:
            from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

            weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
            self.mask = lraspp_mobilenet_v3_large(weights=weights, progress=False).cuda().eval()
            self.hashes[weights.url.rsplit("/", 1)[-1]] = digest(
                Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1])
        self.imagenet_mean = (.485, .456, .406)
        self.imagenet_std = (.229, .224, .225)

    def alpha(self, images):
        if self.mask_model == "u2netp":
            inputs = tensor(images, self.imagenet_mean, self.imagenet_std, size=320, device="cpu").numpy()
            key = self.mask.get_inputs()[0].name
            output = self.mask.get_outputs()[0].name
            probabilities = np.stack([self.mask.run([output], {key: x[None]})[0][0, 0] for x in inputs])
        else:
            pixels = tensor(images, self.imagenet_mean, self.imagenet_std)
            probabilities = (1 - self.mask(pixels)["out"].softmax(dim=1)[:, 0]).cpu().numpy()
        normal = []
        for alpha in probabilities:
            bottom = alpha.min()
            alpha = (alpha-bottom) / max(float(alpha.max()-bottom), 1e-6)
            normal.append(Image.fromarray(np.rint(255*alpha).astype(np.uint8)).resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR))
        return normal

    @torch.inference_mode()
    def __call__(self, sharp):
        alpha = self.alpha(sharp)
        black = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
        foreground = [Image.composite(image, black, mask) for image, mask in zip(sharp, alpha)]
        grayscale = [mask.convert("RGB") for mask in alpha]
        blurred = [[image.filter(ImageFilter.GaussianBlur(sigma)) for image in sharp] for sigma in SIGMAS]
        clip = []
        for view in (sharp, foreground, grayscale, *blurred):
            pixels = tensor(view, (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feature = self.clip(pixels)
            clip.append(F.normalize(feature.float(), dim=-1).cpu().numpy())
        dino_input = tensor(sharp, self.imagenet_mean, self.imagenet_std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            layers = self.dino.forward_intermediates(
                dino_input, indices=list(DINO_BLOCKS), return_prefix_tokens=True, norm=True,
                stop_early=True, intermediates_only=True)
        dino = [F.normalize(prefix[:, 0].float(), dim=-1).cpu().numpy() for _, prefix in layers]
        if len(dino) != len(DINO_BLOCKS):
            raise ValueError("Missing requested shallow DINOv2 blocks")
        return {"vieeg": np.stack(clip[:3], axis=1), "blur": np.stack(clip[3:], axis=1),
                "dino": np.stack(dino, axis=1),
                "mask_area": np.array([np.mean(np.asarray(mask) >= 128) for mask in alpha])}


def extract(archive, subset, ids, meta, featurize, batch_size):
    segments = {}
    with ZipFile(archive) as z:
        entries = {"/".join(name.split("/")[-2:]): name for name in z.namelist() if name.lower().endswith(".jpg")}
        keys = [f"{meta[subset+'_img_concepts'][i]}/{meta[subset+'_img_files'][i]}" for i in ids]
        if len(set(keys)) != len(keys):
            raise ValueError("Image identities are not unique in metadata")
        for i in range(0, len(keys), batch_size):
            photos = []
            for key in keys[i:i+batch_size]:
                with Image.open(BytesIO(z.read(entries[key]))) as image:
                    photos.append(ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                                                method=Image.Resampling.BICUBIC))
            output = featurize(photos)
            for name, values in output.items():
                segments.setdefault(name, []).append(values)
            if i == 0 or i//batch_size % 12 == 0:
                print(f"{subset} views {i+len(photos)}/{len(keys)}", flush=True)
    arrays = {f"{subset}_{name}": np.concatenate(values) for name, values in segments.items()}
    if not all(np.isfinite(value).all() and len(value) == len(ids) for value in arrays.values()):
        raise ValueError(f"Invalid cached visual features for {subset}")
    arrays[f"{subset}_ids"] = ids
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mask-model", choices=("u2netp", "lraspp"), default="lraspp")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    start = time.perf_counter()
    native_config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    reference = visuals()
    ids = []
    for subject in args.subjects:
        fit, val, _ = raw_splits(subject, native_config, reference)
        ids.extend((fit.ids, val.ids))
    train_ids = np.unique(np.concatenate(ids))
    test_ids = np.arange(len(reference["test"]))
    training, testing = (CACHE / "stimuli" / f"{name}_images.zip" for name in ("training", "test"))
    hashes = {training.name: digest(training, TRAIN_ZIP_SHA), testing.name: digest(testing, TEST_ZIP_SHA)}
    meta = np.load(CACHE / "stimuli" / "image_metadata.npy", allow_pickle=True).item()
    featurize = VisualFeatures(args.mask_model)
    for name, archive in (("train", training), ("test", testing)):
        indices = train_ids if name == "train" else test_ids
        views = extract(archive, name, indices, meta, featurize, args.batch_size)
        if name == "train":
            result = views
        else:
            result.update(views)
    args.out.mkdir(parents=True)
    path = args.out / "features.npz"
    np.savez_compressed(path, **result)
    info = dict(subjects=args.subjects, training_ids=len(train_ids), test_ids=len(test_ids),
                clip="OpenAI CLIP RN50", dino="Meta DINOv2 ViT-S/14", mask=args.mask_model,
                sigmas=SIGMAS, dino_blocks=DINO_BLOCKS, image_size=IMAGE_SIZE,
                camera="bicubic center crop", asset_sha256={**hashes, **featurize.hashes},
                feature_sha256=digest(path), seconds=time.perf_counter()-start)
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
