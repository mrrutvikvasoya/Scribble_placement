"""Segmentation metrics and scribble-geometry measures.

Per-volume Dice for validation, the HD95 helper, and the boundary-overlap
measure (how much of a scribble lands on the class boundary), which we use to
check whether entropy placement just ends up where the boundary rule would.
"""

import warnings

import h5py
import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt

from smartscribble.constants import CLASS_NAMES, FOREGROUND_CLASSES

try:
    from medpy.metric.binary import hd95 as medpyHd95
    HAS_MEDPY = True
except ImportError:
    HAS_MEDPY = False


# ---------------------------------------------------------------------------
# Overlap metrics.
# ---------------------------------------------------------------------------

def diceScore(predMask, targetMask, smooth=1e-6):
    intersection = float((predMask & targetMask).sum())
    denominator = float(predMask.sum() + targetMask.sum())
    return (2 * intersection + smooth) / (denominator + smooth) if denominator > 0 else 0.0


def imageDiagonalMm(shape, voxelSpacing):
    """Worst-case HD95 penalty: the physical diagonal of the volume in mm."""
    return float(np.sqrt(sum((dim * sp) ** 2 for dim, sp in zip(shape, voxelSpacing))))


def hd95Safe(predMask, targetMask, voxelSpacing, context=""):
    """HD95 with a finite penalty for empty predictions (NaN only if target absent)."""
    if not targetMask.any():
        return float("nan")
    if not predMask.any():
        return imageDiagonalMm(targetMask.shape, voxelSpacing)
    try:
        return float(medpyHd95(predMask, targetMask, voxelspacing=voxelSpacing))
    except Exception as error:
        warnings.warn(f"HD95 failed {context}: {error}; using diagonal penalty.", RuntimeWarning)
        return imageDiagonalMm(targetMask.shape, voxelSpacing)


# ---------------------------------------------------------------------------
# Boundary-overlap: how much of a stroke sits on the class boundary ring.
# ---------------------------------------------------------------------------

def boundaryBand(classMask, width=2):
    """The boundary ring of a class mask, as a `width`-px band hugging the edge.

    Construction: take the innermost 1-px ring
    `mask & ~erode(mask)`, dilate it to thicken the band, then clip back to the
    mask so the band stays *inside* the structure. `width` is the band thickness
    in pixels (default 2; 3 is also reasonable). width<=1 returns the bare 1-px
    ring.
    """
    mask = np.asarray(classMask, dtype=bool)
    if not mask.any():
        return mask
    ring = mask & ~binary_erosion(mask)            # innermost 1-px boundary ring
    if width <= 1:
        return ring
    band = binary_dilation(ring, iterations=width - 1) & mask
    return band


def boundaryOverlap(strokeMask, classMask, width=2):
    """Fraction of a stroke's pixels that fall in the class's boundary band."""
    total = int(np.asarray(strokeMask, dtype=bool).sum())
    if total == 0:
        return float("nan")
    band = boundaryBand(classMask, width)
    return float((np.asarray(strokeMask, dtype=bool) & band).sum()) / total


def normalizedStrokeDepth(strokeMask, classMask):
    """Mean normalized boundary depth (0 = edge, 1 = medial axis) of a stroke."""
    stroke = np.asarray(strokeMask, dtype=bool)
    if not stroke.any():
        return float("nan")
    edt = distance_transform_edt(np.asarray(classMask, dtype=bool))
    if edt.max() < 1.0:
        return 0.0
    return float((edt[stroke] / edt.max()).mean())


def _strokeStatistic(scribbleStore, volumeCache, statistic):
    """Aggregate a per-stroke statistic over a store: per-class + overall means."""
    perClass = {classId: [] for classId in FOREGROUND_CLASSES}
    for pathKey, scribbleVolume in scribbleStore.items():
        labelVolume = volumeCache[pathKey]["label"]
        for sliceIdx in range(scribbleVolume.shape[0]):
            for classId in FOREGROUND_CLASSES:
                stroke = scribbleVolume[sliceIdx] == classId
                if not stroke.any():
                    continue
                perClass[classId].append(statistic(stroke, labelVolume[sliceIdx] == classId))
    result = {CLASS_NAMES[classId]: (float(np.mean(values)) if values else float("nan"))
              for classId, values in perClass.items()}
    allValues = [value for values in perClass.values() for value in values]
    result["overall"] = float(np.mean(allValues)) if allValues else float("nan")
    return result


def scribbleBoundaryFraction(scribbleStore, volumeCache, width=2):
    """Mean boundary overlap of foreground strokes across a whole scribble store.

    If entropy_guided scores about as high here as the boundary baseline, the
    entropy signal is mostly just finding the boundary.
    """
    return _strokeStatistic(scribbleStore, volumeCache,
                            lambda stroke, mask: boundaryOverlap(stroke, mask, width))


def scribbleRealizedDepth(scribbleStore, volumeCache):
    """Mean realized normalized depth of foreground strokes (per class + overall)."""
    return _strokeStatistic(scribbleStore, volumeCache, normalizedStrokeDepth)


# ---------------------------------------------------------------------------
# Prediction + validation Dice.
# ---------------------------------------------------------------------------

@torch.no_grad()
def predictVolume(model, image, device, batchSize=8):
    """Argmax prediction over every Z slice of one (Z, H, W) volume."""
    model.eval()
    chunks = []
    for start in range(0, image.shape[0], batchSize):
        batch = image[start:start + batchSize]
        tensor = torch.from_numpy(batch).unsqueeze(1).float().to(device)
        chunks.append(model(tensor).argmax(dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def meanDice(model, h5Paths, device, numClasses=4, batchSize=8, volumeCache=None):
    """Per-volume macro Dice averaged across volumes (the validation metric).

    If `volumeCache` is given (the dict from data.loadVolumes), images and
    labels are read from memory instead of re-opening the .h5 files each call.
    """
    perClass = {classId: [] for classId in range(1, numClasses)}
    perVolumeMeans = []
    model.eval()
    for path in h5Paths:
        if volumeCache is not None:
            image = volumeCache[str(path)]["image"]
            label = volumeCache[str(path)]["label"]
        else:
            with h5py.File(path, "r") as handle:
                image = handle["image"][:].astype(np.float32)
                label = handle["label"][:]
        pred = predictVolume(model, image, device, batchSize=batchSize)
        present = []
        for classId in range(1, numClasses):
            targetMask = label == classId
            if not targetMask.any():
                continue
            value = diceScore(pred == classId, targetMask)
            perClass[classId].append(value)
            present.append(value)
        if present:
            perVolumeMeans.append(float(np.mean(present)))
    result = {
        CLASS_NAMES[classId]: float(np.mean(perClass[classId])) if perClass[classId] else 0.0
        for classId in range(1, numClasses)
    }
    result["Mean"] = float(np.mean(perVolumeMeans)) if perVolumeMeans else 0.0
    return result
