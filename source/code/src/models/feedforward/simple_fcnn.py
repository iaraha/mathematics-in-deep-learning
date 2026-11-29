import torch
from torch import nn


class SimpleFCNN(nn.Module):
    def __init__(self, channels=None, n_classes=10, activation=nn.ReLU):
        super().__init__()
        channels = [784] if channels is None else channels
        layers = []
        for a, b in zip(channels, channels[1:]):
            layers.extend((nn.Linear(a, b), activation()))
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(channels[-1], n_classes)

    def __forward_kernel(self, x):
        return self.classifier(self.backbone(x.flatten(1)))

    def forward(self, batch):
        logits = self.__forward_kernel(batch['data']['image'])
        batch['signals'] = {'output': logits}
        self.postprocessing(batch)
        return batch

    def postprocessing(self, batch):
        logits = batch['signals']['output']
        batch['postprocessed'] = {'class': logits.argmax(dim=1)}
