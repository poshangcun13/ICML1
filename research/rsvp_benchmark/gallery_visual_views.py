"""Extract CLIP RN50 and author UBP blur features from the verified photo archives."""

import argparse
import ast
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import numpy as np
import open_clip
from PIL import Image
import torch
from torch.nn import functional as F

from fetch_data import CACHE
from frontier_features import ASSETS, CLIP_SHA, TEST_ZIP_SHA, TRAIN_ZIP_SHA, digest, extract, tensor
from neurodisc_benchmark import sha256, write_json


@lru_cache
def author_module(path, name):
    spec = spec_from_file_location(name,path)
    module = module_from_spec(spec)
    former = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if former is None:
            sys.modules.pop(name,None)
        else:
            sys.modules[name] = former
        raise
    return module


class ClipViews:
    def __init__(self, blur=False, bridge=False):
        self.backbone = open_clip.create_model("RN50-quickgelu").visual.cuda().eval()
        self.hashes = {"clip_rn50":digest(ASSETS/"RN50.pt",CLIP_SHA)}
        with (ASSETS/"RN50.pt").open("rb") as handle:
            reference = torch.jit.load(handle,map_location="cpu").state_dict()
        self.backbone.load_state_dict({k.removeprefix("visual."):v for k,v in reference.items() if k.startswith("visual.")})
        self.filters = {}
        if blur:
            import cv2
            from scipy.optimize import fsolve

            source = ASSETS/"author_UBP/base/inpating_data.py"
            parsed = ast.parse(source.read_text(encoding="utf-8"))
            definition = next(x for x in parsed.body if isinstance(x,ast.ClassDef) and x.name=="FoveaBlur")
            official = {"np":np,"Image":Image,"cv2":cv2,"fsolve":fsolve}
            exec(compile(ast.Module(body=[definition],type_ignores=[]),str(source),"exec"),official)
            self.hashes["ubp_visual_source"] = sha256(source)
            self.filters = {f"blur_{i}":official["FoveaBlur"](224,224,kernel,curve_type="exp",system_g=3)
                            for i,kernel in enumerate((45,51,57))}
        if bridge:
            import cv2

            source = ASSETS/"author_NeuroBridge/module/image_augmentation.py"
            parsed = ast.parse(source.read_text(encoding="utf-8"))
            names = {"GaussianBlur","GaussianNoise","LowResolution","Mosaic"}
            ops = [x for x in parsed.body if isinstance(x,ast.ClassDef) and x.name in names]
            official = {"np":np,"Image":Image,"cv2":cv2,"random":random}
            exec(compile(ast.Module(body=ops,type_ignores=[]),str(source),"exec"),official)
            self.filters.update({"gaussian_blur":official["GaussianBlur"](15),"gaussian_noise":official["GaussianNoise"](std=25.),
                                 "low_resolution":official["LowResolution"](.1),"mosaic":official["Mosaic"](5)})
            self.hashes["neurobridge_visual_source"] = sha256(source)

    @torch.inference_mode()
    def __call__(self, images):
        images = [im.resize((224,224),Image.Resampling.BICUBIC) for im in images]
        raw = {"clip":images}
        raw.update({key:[transform(im) for im in images] for key,transform in self.filters.items()})
        result = {}
        for key,variants in raw.items():
            x = tensor(variants,(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                vectors = self.backbone(x)
            result[key] = F.normalize(vectors.float(),dim=-1).cpu().numpy()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--things-design",type=Path)
    inputs.add_argument("--orha-stimuli",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bridge",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    np.random.seed(20261124)
    model = ClipViews(blur=bool(args.things_design) and not args.bridge,bridge=args.bridge)
    if args.things_design:
        train,test = (CACHE/"stimuli"/f"{part}_images.zip" for part in ("training","test"))
        sources = {part.name:digest(part,checksum) for part,checksum in ((train,TRAIN_ZIP_SHA),(test,TEST_ZIP_SHA))}
        meta = np.load(CACHE/"stimuli/image_metadata.npy",allow_pickle=True).item()
        with np.load(args.things_design,allow_pickle=False) as design:
            train_ids = np.concatenate([design[p] for p in ("fit","val","fine")])
            test_ids = design["official"]
        data = extract(train,"train",train_ids,meta,model,48)
        data.update(extract(test,"test",test_ids,meta,model,48))
        np.savez_compressed(args.out/"views.npz",**data)
    else:
        source = args.orha_stimuli
        receipt = json.loads(source.with_name("manifest.json").read_text(encoding="utf-8"))
        sources = {source.name:digest(source,receipt["osf_sha256"])}
        with ZipFile(source) as archive:
            images = {int(Path(n).stem):n for n in archive.namelist() if n.lower().endswith(".jpg")}
            if sorted(images)!=list(range(1,65)):
                raise ValueError("ORHA photo IDs differ from the published manifest")
            bank = []
            for i in range(1,65):
                with Image.open(BytesIO(archive.read(images[i]))) as frame:
                    bank.append(frame.convert("RGB"))
        np.save(args.out/"clip.npy",model(bank)["clip"])
    write_json(args.out/"manifest.json",dict(sources=sources,model_hashes=model.hashes))


if __name__=="__main__":
    main()
