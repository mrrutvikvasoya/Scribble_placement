"""Preprocess ACDC NIfTI volumes into per-frame .h5 slice files.

Per patient frame:  load -> z-normalise -> center-crop/pad to 256x256 -> save .h5

Output keys (per file):
    image    (Z, 256, 256) float32   intensity in [0, 1]
    label    (Z, 256, 256) int8      class in {0, 1, 2, 3}
    scribble (Z, 256, 256) uint8     IGNORE_INDEX everywhere (filled at run time)
Plus an attribute `voxel_spacing` = (sz, sy, sx) in mm, used by HD95.

The preprocessed MSCMRseg data uses a dataset-specific raw layout; the resulting
h5 files (same keys/format as above) are already provided under data/h5_mscmr.

Usage:
    python preprocess.py --trainDir <ACDC/training> --testDir <ACDC/testing> --outDir data/h5
"""

import argparse
import configparser
import random
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

from smartscribble.constants import IGNORE_INDEX

SEED = 42
VAL_RATIO = 0.20
CROP_SIZE = 256
CLIP_STD = 3.0


def readInfoCfg(patientDir):
    """Parse Info.cfg -> {'ED': frameNumber, 'ES': frameNumber}."""
    text = "[s]\n" + (patientDir / "Info.cfg").read_text()
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return {"ED": int(parser["s"]["ed"]), "ES": int(parser["s"]["es"])}


def loadNii(path, dtype):
    return nib.load(str(path)).get_fdata().astype(dtype)


def readVoxelSpacing(path):
    """Voxel spacing in mm ordered to match the stored (Z, H, W) axes -> (sz, sy, sx)."""
    spacingH, spacingW, spacingZ = (float(value) for value in nib.load(str(path)).header.get_zooms()[:3])
    return (spacingZ, spacingH, spacingW)


def normalize(volume):
    """Z-score normalise, clip +/- CLIP_STD sigma, rescale to [0, 1]."""
    std = volume.std()
    if std < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)
    volume = (volume - volume.mean()) / std
    volume = np.clip(volume, -CLIP_STD, CLIP_STD)
    return ((volume + CLIP_STD) / (2 * CLIP_STD)).astype(np.float32)


def cropOrPad(array, size=CROP_SIZE):
    """Center-crop or zero-pad the first two axes to `size`."""
    for axis in (0, 1):
        length = array.shape[axis]
        if length == size:
            continue
        if length < size:
            padTotal = size - length
            padWidth = [(0, 0), (0, 0), (0, 0)]
            padWidth[axis] = (padTotal // 2, padTotal - padTotal // 2)
            array = np.pad(array, padWidth, mode="constant", constant_values=0)
        else:
            start = (length - size) // 2
            selector = [slice(None), slice(None), slice(None)]
            selector[axis] = slice(start, start + size)
            array = array[tuple(selector)]
    return array


def saveH5(path, image, label, voxelSpacing):
    """Write one (Z, H, W) image + label + all-IGNORE scribble to .h5."""
    imageArray = np.transpose(image, (2, 0, 1)).astype(np.float32)
    labelArray = np.transpose(label, (2, 0, 1)).astype(np.int8)
    scribbleArray = np.full(labelArray.shape, IGNORE_INDEX, dtype=np.uint8)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("image", data=imageArray, compression="gzip")
        handle.create_dataset("label", data=labelArray, compression="gzip")
        handle.create_dataset("scribble", data=scribbleArray, compression="gzip")
        handle.attrs["voxel_spacing"] = np.asarray(voxelSpacing, dtype=np.float32)


def processPatient(patientDir, outDir, patientId):
    """Write one .h5 per (ED, ES) frame; require ground truth to exist."""
    info = readInfoCfg(patientDir)
    for frameNumber, tag in [(info["ED"], "ED"), (info["ES"], "ES")]:
        stem = f"{patientId}_frame{frameNumber:02d}"
        imagePath = patientDir / f"{stem}.nii.gz"
        gtPath = patientDir / f"{stem}_gt.nii.gz"
        if not gtPath.exists():
            raise FileNotFoundError(f"Ground truth missing for {stem}: {gtPath}")
        image = loadNii(imagePath, np.float32)
        label = loadNii(gtPath, np.int8)
        saveH5(
            outDir / f"{patientId}_{tag}.h5",
            cropOrPad(normalize(image)),
            cropOrPad(label),
            voxelSpacing=readVoxelSpacing(imagePath),
        )


def trainValSplit(patients, valRatio, seed):
    rng = random.Random(seed)
    shuffled = list(patients)
    rng.shuffle(shuffled)
    numVal = round(len(shuffled) * valRatio)
    return shuffled[numVal:], shuffled[:numVal]


def main():
    parser = argparse.ArgumentParser(description="Preprocess ACDC .nii.gz -> .h5")
    parser.add_argument("--trainDir", type=Path, required=True, help="ACDC training directory")
    parser.add_argument("--testDir", type=Path, required=True, help="ACDC testing directory")
    parser.add_argument("--outDir", type=Path, default=Path("data/h5"))
    args = parser.parse_args()

    trainOut = args.outDir / "train"
    valOut = args.outDir / "val"
    testOut = args.outDir / "test"
    for directory in (trainOut, valOut, testOut):
        directory.mkdir(parents=True, exist_ok=True)
        for stale in directory.glob("*.h5"):
            stale.unlink()

    allTrain = sorted(p for p in args.trainDir.iterdir() if p.name.startswith("patient"))
    trainPatients, valPatients = trainValSplit(allTrain, VAL_RATIO, SEED)
    valNames = {p.name for p in valPatients}
    print(f"train={len(trainPatients)}  val={len(valPatients)}")
    for patientDir in allTrain:
        target = valOut if patientDir.name in valNames else trainOut
        processPatient(patientDir, target, patientDir.name)
        print(f"  [{target.name}] {patientDir.name}")

    allTest = sorted(p for p in args.testDir.iterdir() if p.name.startswith("patient"))
    print(f"test={len(allTest)}")
    for patientDir in allTest:
        processPatient(patientDir, testOut, patientDir.name)
        print(f"  [test] {patientDir.name}")

    counts = {split: len(list((args.outDir / split).glob("*.h5"))) for split in ("train", "val", "test")}
    print("\n" + "  ".join(f"{key}={value}" for key, value in counts.items()))


if __name__ == "__main__":
    main()
