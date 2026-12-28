"""Build verified visual inputs for all eight external-cohort gallery baselines."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

from fetch_data import CACHE
from frontier_features import IMAGE_SIZE, TEST_ZIP_SHA, TRAIN_ZIP_SHA, VisualFeatures, digest, extract, tensor
from gallery_visual_views import ClipViews
from neurodisc_benchmark import sha256, write_json


class ExternalViews(ClipViews):
    def __init__(self):
        super().__init__(blur=True,bridge=True)
        self.mask_model="lraspp"
        self.imagenet_mean=(.485,.456,.406)
        self.imagenet_std=(.229,.224,.225)
        release=LRASPP_MobileNet_V3_Large_Weights.DEFAULT
        self.mask=lraspp_mobilenet_v3_large(weights=release,progress=False).cuda().eval()
        self.hashes["lraspp"]=sha256(Path(torch.hub.get_dir())/"checkpoints"/release.url.split("/")[-1])

    @torch.inference_mode()
    def __call__(self,images):
        result=super().__call__(images)
        masks=VisualFeatures.alpha(self,images)
        black=Image.new("RGB",(IMAGE_SIZE,IMAGE_SIZE))
        foreground=[Image.composite(scene,black,mask) for scene,mask in zip(images,masks)]
        inputs=foreground+[mask.convert("RGB") for mask in masks]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            vec=self.backbone(tensor(inputs,(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711)))
        fg,mt=F.normalize(vec.float(),dim=-1).cpu().numpy().reshape(2,len(images),-1)
        result["vieeg"]=np.stack((result["clip"],fg,mt),axis=1).reshape(len(images),-1)/np.float32(np.sqrt(3))
        return result


def reuse(results, part):
    base=results/"gallery_rn50_ubp_views_v2/views.npz"
    bridge=results/"gallery_rn50_neurobridge_views_v1/views.npz"
    vieeg=results/"neurodisc_vieeg_features_v1/gallery.npz"
    with (np.load(base,allow_pickle=False) as a,np.load(bridge,allow_pickle=False) as b,
          np.load(vieeg,allow_pickle=False) as c):
        ids=a[f"{part}_ids"]
        for other in (b,c):
            np.testing.assert_array_equal(other[f"{part}_ids"],ids)
        out={key:a[f"{part}_{key}"] for key in ("clip","blur_0","blur_1","blur_2")}
        out.update({key:b[f"{part}_{key}"] for key in ("gaussian_blur","gaussian_noise","low_resolution","mosaic")})
        out["vieeg"]=c[part]
    return ids,out,{p.name+"/"+p.parent.name:sha256(p) for p in (base,bridge,vieeg)}


def alljoined(args, model):
    data=args.results/"alljoined_photo_data_v2"
    people=[]
    for path in sorted(data.glob("sub-*_epochs.npz")):
        with np.load(path,allow_pickle=False) as z:
            people.append(np.concatenate([z[k+"_ids"] for k in ("fit","val","fine")]))
    train=np.unique(np.concatenate(people))
    hold,hold_features,_=reuse(args.results,"test")
    known,known_features,hashes=reuse(args.results,"train")
    sources={p.name:digest(p,key) for p,key in ((CACHE/"stimuli/training_images.zip",TRAIN_ZIP_SHA),
                                               (CACHE/"stimuli/test_images.zip",TEST_ZIP_SHA))}
    missing=np.setdiff1d(train,known)
    meta=np.load(CACHE/"stimuli/image_metadata.npy",allow_pickle=True).item()
    extra=extract(CACHE/"stimuli/training_images.zip","train",missing,meta,model,args.batch_size)
    joined=np.concatenate((known,missing))
    positions={photo:i for i,photo in enumerate(joined)}
    order=np.asarray([positions[p] for p in train])
    features={k:np.concatenate((feature,extra["train_"+k]))[order] for k,feature in known_features.items()}
    arrays={"train_ids":train,"test_ids":hold,**{"train_"+k:v for k,v in features.items()},
            **{"test_"+k:v for k,v in hold_features.items()}}
    np.savez(args.out/"views.npz",**arrays)
    return dict(stimulus_sources=sources,reused_sources=hashes,additional_train_images=len(missing),train_images=len(train))


def orha(args,model):
    archive=args.stimuli
    manifest=json.loads(archive.with_name("manifest.json").read_text(encoding="utf-8"))
    key=digest(archive,manifest["osf_sha256"])
    with ZipFile(archive) as source:
        photos={int(Path(name).stem):name for name in source.namelist() if name.lower().endswith(".jpg")}
        if set(photos)!=set(range(1,65)):
            raise ValueError("Unexpected published ORHA stimulus catalog")
        images=[]
        for i in range(1,65):
            with Image.open(BytesIO(source.read(photos[i]))) as frame:
                images.append(ImageOps.fit(frame.convert("RGB"),(IMAGE_SIZE,IMAGE_SIZE),method=Image.Resampling.BICUBIC))
    batches=[model(images[i:i+args.batch_size]) for i in range(0,len(images),args.batch_size)]
    np.savez(args.out/"views.npz",photo_ids=np.arange(64),**{k:np.concatenate([b[k] for b in batches]) for k in batches[0]})
    return dict(stimulus_sources={archive.name:key},photos=len(images))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--study",choices=("alljoined","orha"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--stimuli",type=Path,default=Path("datasets/ORHA_Stimuli_OSF/stimuli.zip"))
    parser.add_argument("--batch-size",type=int,default=48)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    np.random.seed(20261124)
    model=ExternalViews()
    receipt=(alljoined if args.study=="alljoined" else orha)(args,model)
    write_json(args.out/"manifest.json",dict(study=args.study,weights=model.hashes,**receipt))


if __name__=="__main__":
    main()
