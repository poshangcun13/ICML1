"""Adapt the NeuroBridge author EEG/visual projectors to the locked photo split."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from frontier_features import ASSETS
from gallery_visual_views import author_module


SOURCE=ASSETS/"author_NeuroBridge/module"
VIEWS=("gaussian_blur","gaussian_noise","low_resolution","mosaic")


class Bridge(nn.Module):
    def __init__(self,channels,times,width):
        super().__init__()
        author=author_module(SOURCE/"eeg_encoder/model.py","bridge_eeg")
        projection=author_module(SOURCE/"projector.py","bridge_projection")
        loss=author_module(SOURCE/"loss.py","bridge_loss")
        self.eeg=author.EEGProject(width,times,channels)
        self.project_eeg=projection.ProjectorLinear(width,512)
        self.project_image=projection.ProjectorLinear(width,512)
        self.criterion=loss.ContrastiveLoss(.07,1.,1.,True,True,False,False,True)

    def forward(self,x):
        return self.project_eeg(self.eeg(x.contiguous()))


def bridge_images(args,design):
    cuts=np.cumsum([len(design[k]) for k in ("fit","val")])
    with np.load(args.views,allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["train_ids"],np.concatenate([design[k] for k in ("fit","val","fine")]))
        np.testing.assert_array_equal(archive["test_ids"],design["official"])
        train,test=[np.stack([archive[f"{key}_{view}"] for view in VIEWS]).mean(axis=0) for key in ("train","test")]
    return dict(zip(("fit","val","fine","official"),[*np.split(train,cuts),test]))


def bridge_model(channels,times,width):
    return Bridge(channels,times,width)


def bridge_loss(model,query,image):
    # The matched 100 Hz input uses a three-sample approximation of the author smoothing window.
    return model.criterion(model(query),model.project_image(image),None)


def fit_time_prior(eeg,seed):
    # Freeze one Bernoulli draw for each fitting photo and channel, independently of test queries.
    rng=np.random.default_rng(seed)
    applied=torch.as_tensor(rng.random((len(eeg),1,eeg.shape[-2],1))<.30,device=eeg.device)
    pooled=F.avg_pool1d(eeg.flatten(0,1),3,stride=1,padding=1,count_include_pad=False).reshape_as(eeg)
    return torch.where(applied,pooled,eeg)
