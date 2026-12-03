"""Single-pass predictive entropy, the only uncertainty signal we use.

One forward pass, softmax, then per-pixel Shannon entropy (no MC dropout, no
BALD). The entropy map says where the model is least certain, which is where the
next scribble goes.
"""

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8


@torch.no_grad()
def entropyVolume(model, image, device, batchSize=8):
    """Per-pixel predictive entropy for one (Z, H, W) image volume."""
    model.eval()
    chunks = []
    for start in range(0, image.shape[0], batchSize):
        batch = image[start:start + batchSize]
        tensor = torch.from_numpy(batch).unsqueeze(1).float().to(device)
        probs = F.softmax(model(tensor), dim=1)
        sliceEntropy = -(probs * torch.log(probs + EPS)).sum(dim=1)
        chunks.append(sliceEntropy.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def entropyMaps(model, volumeCache, device, batchSize=8):
    """Entropy volume for every cached volume: {pathKey: (Z, H, W) float32}."""
    maps = {}
    for pathKey, volume in volumeCache.items():
        maps[pathKey] = entropyVolume(model, volume["image"], device, batchSize=batchSize)
    return maps
