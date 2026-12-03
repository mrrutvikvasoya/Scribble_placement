"""A plain 4-stage U-Net.

Input : (batch, 1, H, W) image
Output: (batch, numClasses, H, W) raw logits

`dropout` defaults to 0 (a plain U-Net). A non-zero value adds Dropout2d after
each decoder block, used only as a regulariser; we never do MC-dropout inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, inChannels, outChannels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inChannels, outChannels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
            nn.Conv2d(outChannels, outChannels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, inChannels, outChannels):
        super().__init__()
        self.conv = DoubleConv(inChannels, outChannels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class DecoderBlock(nn.Module):
    def __init__(self, inChannels, skipChannels, outChannels, dropout):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(inChannels + skipChannels, outChannels)
        self.drop = nn.Dropout2d(p=dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
        return self.drop(self.conv(torch.cat([x, skip], dim=1)))


class UNet(nn.Module):
    def __init__(self, inChannels=1, numClasses=4, features=(64, 128, 256, 512), dropout=0.0):
        super().__init__()

        self.encoders = nn.ModuleList()
        channels = inChannels
        for featureSize in features:
            self.encoders.append(EncoderBlock(channels, featureSize))
            channels = featureSize

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.decoders = nn.ModuleList()
        decoderChannels = features[-1] * 2
        for featureSize in reversed(features):
            self.decoders.append(DecoderBlock(decoderChannels, featureSize, featureSize, dropout))
            decoderChannels = featureSize

        self.head = nn.Conv2d(features[0], numClasses, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x, skip = encoder(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)

        return self.head(x)


def buildModel(cfg, device):
    """Construct a U-Net from the config dict and move it to `device`."""
    modelCfg = cfg["model"]
    model = UNet(
        inChannels=1,
        numClasses=cfg["numClasses"],
        features=tuple(modelCfg["features"]),
        dropout=float(modelCfg.get("dropout", 0.0)),
    )
    return model.to(device)
