"""Dataset plumbing for the .h5 slice files written by preprocess.py.

Each .h5 holds (Z, 256, 256) `image`, `label` and `scribble` arrays. Scribbles
are generated per run and held in memory (a scribble store: a dict mapping each
h5 path to a (Z, H, W) uint8 array), so the .h5 files themselves are never
modified. Images and labels are cached in memory once for speed.
"""

import math
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.ndimage import affine_transform
from torch.utils.data import DataLoader, Dataset

from smartscribble.constants import IGNORE_INDEX


def mixSeeds(*integers):
    """Fold ints into one uint32, used to derive a per-sample augmentation seed."""
    mixed = 0
    for item in integers:
        mixed = ((mixed * 1_000_003) + int(item)) & 0xFFFF_FFFF
    return mixed


def listSplit(dataDir, split):
    """Sorted list of .h5 file paths for one split ('train' | 'val' | 'test')."""
    splitDir = Path(dataDir) / split
    files = sorted(splitDir.glob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No .h5 files found in {splitDir}")
    return files


def loadVolumes(h5Paths):
    """Read every volume's image + label into memory once.

    Returns {pathString: {"image": (Z,H,W) float32, "label": (Z,H,W) int64}}.
    """
    cache = {}
    for path in h5Paths:
        with h5py.File(path, "r") as handle:
            cache[str(path)] = {
                "image": handle["image"][:].astype(np.float32),
                "label": handle["label"][:].astype(np.int64),
            }
    return cache


# ---------------------------------------------------------------------------
# Training-time augmentation (all kept mild for short-axis cardiac MRI).
#
# Geometry (flip / rotate / scale) is applied *jointly* to image, label and
# scribble with the same transform, so they stay aligned; the image is
# interpolated bilinearly while label and scribble use nearest-neighbour, so
# class ids stay integer and pixels brought in from outside become background
# (label) / unlabelled (scribble) instead of a wrong class. Intensity jitter
# (brightness / contrast / gamma) touches the image only and is safe because
# the image is in [0, 1].
# ---------------------------------------------------------------------------

HFLIP_PROB = 0.5
AFFINE_PROB = 0.5                 # one resample applies rotation + scale together
MAX_ROTATION_DEG = 15.0
SCALE_RANGE = (0.9, 1.1)
BRIGHTNESS_PROB = 0.5
BRIGHTNESS_DELTA = 0.10           # additive shift (image is in [0, 1])
CONTRAST_PROB = 0.5
CONTRAST_RANGE = (0.9, 1.1)
GAMMA_PROB = 0.5
GAMMA_RANGE = (0.8, 1.2)


def randomHorizontalFlip(image, label, scribble, rng):
    """Joint left-right mirror, the one anatomically safe flip for short-axis MRI."""
    if rng.random() < HFLIP_PROB:
        image = np.ascontiguousarray(image[:, ::-1])
        label = np.ascontiguousarray(label[:, ::-1])
        scribble = np.ascontiguousarray(scribble[:, ::-1])
    return image, label, scribble


def randomAffine(image, label, scribble, rng):
    """Joint random rotation + isotropic scale (zoom) about the image centre."""
    if rng.random() >= AFFINE_PROB:
        return image, label, scribble
    theta = math.radians(rng.uniform(-MAX_ROTATION_DEG, MAX_ROTATION_DEG))
    scale = rng.uniform(*SCALE_RANGE)
    cos, sin = math.cos(theta), math.sin(theta)
    matrix = np.array([[cos, -sin], [sin, cos]], dtype=np.float64) / scale
    center = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
    offset = center - matrix @ center

    def warp(array, order, cval):
        return affine_transform(array, matrix, offset=offset, order=order,
                                mode="constant", cval=cval, output_shape=array.shape)

    image = warp(image, order=1, cval=0.0)
    label = warp(label, order=0, cval=0)
    scribble = warp(scribble, order=0, cval=IGNORE_INDEX)
    return image, label, scribble


def randomIntensity(image, rng):
    """Brightness, contrast and gamma jitter on the image only (kept in [0, 1])."""
    if rng.random() < BRIGHTNESS_PROB:
        image = image + rng.uniform(-BRIGHTNESS_DELTA, BRIGHTNESS_DELTA)
    if rng.random() < CONTRAST_PROB:
        mean = float(image.mean())
        image = (image - mean) * rng.uniform(*CONTRAST_RANGE) + mean
    image = np.clip(image, 0.0, 1.0)
    if rng.random() < GAMMA_PROB:
        image = image ** rng.uniform(*GAMMA_RANGE)
    return np.clip(image, 0.0, 1.0)


def augmentSample(image, label, scribble, rng):
    """Full training-time pipeline: geometry first, then image-only intensity."""
    image, label, scribble = randomHorizontalFlip(image, label, scribble, rng)
    image, label, scribble = randomAffine(image, label, scribble, rng)
    image = randomIntensity(image, rng)
    return image, label, scribble


class ScribbleDataset(Dataset):
    """2D slices drawn from the volume cache + the in-memory scribble store.

    With `scribbledOnly=True` (training), slices without any annotated pixel are
    skipped. Validation/test loaders pass False to keep every slice.
    """

    def __init__(self, h5Paths, volumeCache, scribbleStore,
                 scribbledOnly=True, augment=False, seed=0):
        self.volumeCache = volumeCache
        self.scribbleStore = scribbleStore
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.index = []
        for path in h5Paths:
            pathKey = str(path)
            scribbleVolume = scribbleStore[pathKey]
            for sliceIdx in range(scribbleVolume.shape[0]):
                if scribbledOnly and not (scribbleVolume[sliceIdx] != IGNORE_INDEX).any():
                    continue
                self.index.append((pathKey, sliceIdx))

    def __len__(self):
        return len(self.index)

    def setEpoch(self, epoch):
        """Let augmentation vary across epochs while staying reproducible."""
        self.epoch = int(epoch)

    def __getitem__(self, idx):
        pathKey, sliceIdx = self.index[idx]
        image = self.volumeCache[pathKey]["image"][sliceIdx]
        label = self.volumeCache[pathKey]["label"][sliceIdx]
        scribble = self.scribbleStore[pathKey][sliceIdx].astype(np.int64)

        if self.augment:
            # Per-(seed, epoch, sample) RNG: reproducible, fresh each epoch, and
            # independent of the number of DataLoader workers.
            rng = np.random.default_rng(mixSeeds(self.seed, self.epoch, idx))
            image, label, scribble = augmentSample(image, label, scribble, rng)

        imageTensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).float()
        labelTensor = torch.from_numpy(np.ascontiguousarray(label)).long()
        scribbleTensor = torch.from_numpy(np.ascontiguousarray(scribble)).long()
        return imageTensor, labelTensor, scribbleTensor


def seedWorker(workerId):
    """Seed each DataLoader worker's numpy/random from torch's per-worker seed."""
    workerSeed = torch.initial_seed() % 2**32
    np.random.seed(workerSeed)
    import random
    random.seed(workerSeed)


def makeLoader(h5Paths, volumeCache, scribbleStore, batchSize,
               scribbledOnly=True, shuffle=True, augment=False,
               numWorkers=0, seed=0):
    dataset = ScribbleDataset(
        h5Paths, volumeCache, scribbleStore,
        scribbledOnly=scribbledOnly, augment=augment, seed=seed,
    )
    # Seed the shuffling generator so the batch order is reproducible, and seed
    # each worker so any worker-side RNG is pinned too.
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batchSize,
        shuffle=shuffle,
        num_workers=numWorkers,
        pin_memory=torch.cuda.is_available(),    # avoids a useless warning on CPU
        drop_last=False,
        generator=generator,
        worker_init_fn=seedWorker if numWorkers > 0 else None,
    )
