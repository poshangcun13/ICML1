"""Classic EEG convolutional backbones with a shared retrieval projection."""

import torch
from torch import nn


class _Square(nn.Module):
    def forward(self, value):
        return value.square()


class _SafeLog(nn.Module):
    def forward(self, value):
        return value.clamp_min(1e-6).log()


def classic_encoder(name, channels, time_samples, outputs):
    if name == "eegnet":
        layers = [nn.Conv2d(1,8,(1,25),padding=(0,12),bias=False),nn.BatchNorm2d(8),
                  nn.Conv2d(8,16,(channels,1),groups=8,bias=False),nn.BatchNorm2d(16),nn.ELU(),
                  nn.AvgPool2d((1,4)),nn.Dropout(.5),
                  nn.Conv2d(16,16,(1,7),padding=(0,3),groups=16,bias=False),
                  nn.Conv2d(16,16,1,bias=False),nn.BatchNorm2d(16),nn.ELU(),
                  nn.AvgPool2d((1,4)),nn.Dropout(.5)]
    elif name == "shallowconvnet":
        layers = [nn.Conv2d(1,40,(1,11)),nn.Conv2d(40,40,(channels,1),bias=False),
                  nn.BatchNorm2d(40),_Square(),nn.AvgPool2d((1,30),stride=(1,6)),_SafeLog(),nn.Dropout(.5)]
    elif name == "deepconvnet":
        layers = [nn.Conv2d(1,25,(1,5),padding=(0,2)),nn.Conv2d(25,25,(channels,1),bias=False),
                  nn.BatchNorm2d(25),nn.ELU(),nn.MaxPool2d((1,2)),nn.Dropout(.5)]
        for source,target in zip((25,50,100),(50,100,200)):
            layers.extend([nn.Conv2d(source,target,(1,5),padding=(0,2),bias=False),nn.BatchNorm2d(target),
                           nn.ELU(),nn.MaxPool2d((1,2)),nn.Dropout(.5)])
    else:
        raise ValueError(f"Unknown classic EEG model {name}")
    feature = nn.Sequential(nn.Unflatten(1,(1,channels)),*layers,nn.Flatten(1))
    with torch.no_grad():
        feature.eval()
        dimensions = feature(torch.zeros(1,channels,time_samples)).shape[1]
        feature.train()
    return nn.Sequential(feature,nn.Linear(dimensions,outputs))
