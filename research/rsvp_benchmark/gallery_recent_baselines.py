"""Train conference retrieval backbones on the locked, matched THINGS-EEG2 split."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import CHANNELS, visuals
from frontier_features import ASSETS
from gallery_visual_views import author_module
from model import symmetric_alignment
from neurodisc_benchmark import build_targets, fit_standardizer, repetition_views, sha256, standardize, validate, write_json
from strong_gallery_replay import SEEDS


NAMES = {"alignvis":"AlignVis (NICE + DreamSim)","ubp":"UBP (RN50)","avde":"AVDE retrieval (LaBraM)",
         "neurobridge":"NeuroBridge"}


class AuthorNICE(nn.Module):
    def __init__(self, path, channels, width):
        super().__init__()
        module = author_module(path,"gallery_author_nice")
        self.core = module.NICE(embedding_dim=1440,proj_dim=width,n_channels=channels)

    def forward(self, x):
        return self.core(F.interpolate(x,size=250,mode="linear",align_corners=False)[:,None])


@lru_cache(maxsize=1)
def labram_state():
    weights=ASSETS/"author_LaBraM/checkpoints/labram-base.pth"
    allowed=[argparse.Namespace,np.dtype,type(np.dtype(np.float64)),type(np.dtype(np.float32)),
             (np._core.multiarray.scalar,"numpy.core.multiarray.scalar")]
    with torch.serialization.safe_globals(allowed):
        source=torch.load(weights,map_location="cpu",weights_only=True)
    model=source.get("model",source)
    return {key.removeprefix("student."):value for key,value in model.items()},sha256(weights)


class AuthorLaBraM(nn.Module):
    def __init__(self,width):
        super().__init__()
        source = ASSETS/"author_AVDE"
        package = ModuleType("models")
        package.__path__ = [str(source/"models")]
        old = {key:sys.modules.get(key) for key in ("models","models.helpers","loss")}
        try:
            sys.modules["models"] = package
            sys.modules["models.helpers"] = author_module(source/"models/helpers.py","avde_helpers")
            sys.modules["loss"] = author_module(source/"loss.py","avde_loss")
            author = author_module(source/"models/labram.py","avde_gallery_labram")
        finally:
            for tag,value in old.items():
                if value is None:
                    sys.modules.pop(tag,None)
                else:
                    sys.modules[tag] = value
        self.core = author.labram_base_patch200_200(num_classes=width,use_mean_pooling=True,use_abs_pos_emb=True,
                                                  use_rel_pos_bias=False,init_values=.1,qkv_bias=False)
        pretrained,checkpoint_digest=labram_state()
        keys = self.core.state_dict()
        compatible = {key:value for key,value in pretrained.items()
                      if key in keys and keys[key].shape==value.shape and not key.startswith("head.")}
        fraction = sum(v.numel() for k,v in compatible.items())/sum(v.numel() for k,v in keys.items() if not k.startswith("head."))
        if fraction<.94:
            raise ValueError(f"LaBraM checkpoint only covered {fraction:.2%} of the AVDE backbone")
        missing,_ = self.core.load_state_dict(compatible,strict=False)
        self.channel_ids = author.get_input_chans([ch.upper() for ch in CHANNELS])
        self.core.requires_grad_(False)
        for block in self.core.blocks[-2:]:
            block.requires_grad_(True)
        self.core.fc_norm.requires_grad_(True)
        self.core.head.requires_grad_(True)
        self.initialization = dict(pretrained_fraction=fraction,missing=missing,checkpoint_sha256=checkpoint_digest)

    def forward(self,x):
        x = F.interpolate(x,size=200,mode="linear",align_corners=False).unsqueeze(2)
        return self.core(x,input_chans=self.channel_ids)[0]


def source_images(args,design):
    tags = ("fit","val","fine","official")
    selected = np.concatenate([design[k] for k in tags[:3]])
    cuts = np.cumsum([len(design[k]) for k in tags[:2]])
    if args.method=="alignvis":
        with np.load(args.results/"neurodisc_dreamsim_features_v1/dreamsim/gallery.npz",allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["train_ids"],selected)
            np.testing.assert_array_equal(bank["test_ids"],design["official"])
            inputs = dict(zip(tags,[*np.split(bank["train"],cuts),bank["test"]]))
    elif args.method=="ubp":
        with np.load(args.views,allow_pickle=False) as bank:
            np.testing.assert_array_equal(bank["train_ids"],selected)
            np.testing.assert_array_equal(bank["test_ids"],design["official"])
            inputs = dict(zip(tags,[*np.split(bank["train_blur_1"],cuts),bank["test_blur_1"]]))
            inputs["variants"] = np.stack([bank[f"train_blur_{k}"][:len(design["fit"])] for k in range(3)],axis=1)
    elif args.method=="neurobridge":
        from gallery_neurobridge import bridge_images
        inputs = bridge_images(args,design)
    else:
        visual=visuals()
        inputs = {part:visual["train"][design[part]] for part in tags[:3]}
        inputs["official"] = visual["test"][design["official"]]
    return {tag:torch.as_tensor(x,dtype=torch.float32,device="cuda") for tag,x in inputs.items()}


def make_model(method,channels,samples,width):
    if method=="alignvis":
        return AuthorNICE(ASSETS/"author_AlignVis/src/brain_architectures/nice.py",channels,width)
    if method=="avde":
        return AuthorLaBraM(width)
    if method=="neurobridge":
        from gallery_neurobridge import bridge_model
        return bridge_model(channels,samples,width)
    module=author_module(ASSETS/"author_UBP/base/eeg_backbone.py","gallery_author_ubp")
    return module.EEGProjectLayer(z_dim=width,c_num=channels,timesteps=(0,samples))


@torch.inference_mode()
def image_scores(model,method,x,images,batch_size):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        value=torch.cat([model(part) for part in x.split(batch_size)])
        if method=="neurobridge":
            images=model.project_image(images)
    return (F.normalize(value.float(),dim=-1)@F.normalize(images.float(),dim=-1).T).cpu().numpy()


def train(args,eeg,val,pictures,seed,log):
    torch.manual_seed(seed)
    model=make_model(args.method,*eeg.shape[2:],pictures["fit"].shape[-1]).cuda()
    trainable=[p for p in model.parameters() if p.requires_grad]
    lr=1e-4 if args.method in {"ubp","avde","neurobridge"} else 1e-3
    optimizer=torch.optim.AdamW(trainable,lr=lr)
    if args.method=="neurobridge":
        from gallery_neurobridge import bridge_loss,fit_time_prior
        eeg=fit_time_prior(eeg,seed)
    rng=np.random.default_rng(seed)
    count=len(eeg)
    similarity=torch.ones(count,device="cuda")
    variant=torch.ones(count,dtype=torch.long,device="cuda")

    def predict(x,images):
        return image_scores(model,args.method,x,images,args.batch_size)

    best=None
    for epoch in range(args.epochs):
        model.train()
        losses=[]
        for indices in torch.from_numpy(rng.permutation(count)).cuda().split(args.batch_size):
            if len(indices)<2:
                continue
            take=int(rng.choice([1,2,eeg.shape[1]]))
            repetitions=torch.from_numpy(rng.choice(eeg.shape[1],take,replace=False)).cuda()
            query=eeg[indices][:,repetitions].mean(dim=1)
            image=(pictures["variants"][indices,variant[indices]] if args.method=="ubp" else pictures["fit"][indices])
            if args.method=="neurobridge":
                loss=bridge_loss(model,query,image)
            else:
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=model(query)
                scale=model.softplus(model.logit_scale) if args.method=="ubp" else 1/.07
                score=scale*F.normalize(z.float(),dim=-1)@F.normalize(image,dim=-1).T
                loss=symmetric_alignment(score,indices)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            if args.method=="ubp":
                with torch.no_grad():
                    diagonal=score.diagonal().detach()
                    smoothed=.3*diagonal+.7*similarity[indices]
                    mean,sd=smoothed.mean(),smoothed.std()
                    variant[indices]=1+(diagonal<mean-1.959964*sd).long()-(diagonal>mean+1.959964*sd).long()
                    similarity[indices]=smoothed
        ceiling=float(torch.stack(losses).mean())
        if not np.isfinite(ceiling):
            raise ValueError("Non-finite contrastive loss")
        model.eval()
        mrr=validate(predict,repetition_views(val),pictures["val"])
        log.write(json.dumps(dict(epoch=epoch+1,loss=ceiling,validation_mrr=mrr))+"\n")
        if best is None or mrr>best[0]:
            best=mrr,epoch+1,{k:p.detach().cpu().clone() for k,p in model.state_dict().items()}
    mrr,epoch,state=best
    model.load_state_dict(state)
    model.eval()
    meta=dict(best_epoch=epoch,validation_mrr=mrr,parameters=sum(p.numel() for p in trainable),
              initialization=getattr(model,"initialization",None))
    return predict,state,meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--method",choices=NAMES,required=True)
    parser.add_argument("--views",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--subjects",type=int,nargs="+",default=list(range(1,11)))
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    args.out.mkdir(parents=True,exist_ok=False)
    with np.load(args.data/"design.npz",allow_pickle=False) as z:
        design={key:z[key] for key in z.files}
    pictures=source_images(args,design)
    records=[]
    for subject in args.subjects:
        with np.load(args.data/f"sub-{subject:02}.npz",allow_pickle=False) as data:
            mu,scale=fit_standardizer(data["fit"])
            fit,val=[standardize(data[key],mu,scale) for key in ("fit","val")]
        tests=build_targets(args.data,subject,mu,scale)
        for seed in args.seeds:
            start=perf_counter()
            stem=f"sub-{subject:02}_{seed}"
            with (args.out/f"{stem}_train.jsonl").open("x",encoding="utf-8") as log:
                predict,state,details=train(args,fit,val,pictures,seed,log)
            query,truth=tests["official"]["k1"]
            out={"truth":truth,NAMES[args.method]:predict(query,pictures["official"])}
            np.savez_compressed(args.out/f"{stem}.npz",**out)
            torch.save(state,args.out/f"{stem}.pt")
            record=dict(subject=subject,seed=seed,seconds=perf_counter()-start,**details)
            records.append(record)
            print(f"{args.method} {stem}: {record['seconds']:.2f}s",flush=True)
    write_json(args.out/"run.json",dict(model=NAMES[args.method],epochs=args.epochs,batch_size=args.batch_size,
                                       design_sha256=sha256(args.data/"design.npz"),methods=records))


if __name__=="__main__":
    main()
