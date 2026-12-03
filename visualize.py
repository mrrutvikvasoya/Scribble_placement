"""Paper-grade qualitative figures for a finished run.

    python visualize.py --checkpoint results/<run>/best.pth

Writes to <run>/figures/ (override with --outDir):

    predictions.png      MRI | ground truth | model prediction, for N test slices
    entropy.png          MRI | ground truth | predictive-entropy heatmap (GT outline)
    training_curve.png   train loss + validation Dice per epoch
                         (only if <run>/training_history.csv exists)

Predictions and the entropy heatmap come from the checkpoint run on the test
volumes; the training curve is read from the per-run history CSV that train.py
writes. Classes: 1=RV (red), 2=MYO (green), 3=LV (blue).
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from smartscribble.config import loadConfig
from smartscribble.entropy import entropyVolume
from smartscribble.metrics import diceScore, predictVolume
from smartscribble.model import buildModel

CLASS_COLORS = {1: (0.90, 0.10, 0.10), 2: (0.10, 0.80, 0.20), 3: (0.20, 0.45, 0.95)}
CLASS_NAMES = {1: "RV", 2: "MYO", 3: "LV"}
FOREGROUND = (1, 2, 3)


# ---------------------------------------------------------------------------
# Small drawing helpers.
# ---------------------------------------------------------------------------

def bare(axis):
    axis.set_xticks([])
    axis.set_yticks([])


def overlayClasses(axis, image, mask, alpha=0.55):
    """Grayscale MRI with the foreground class masks drawn over it."""
    axis.imshow(image, cmap="gray", interpolation="none")
    rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    for classId, color in CLASS_COLORS.items():
        rgba[mask == classId] = (*color, alpha)
    axis.imshow(rgba, interpolation="none")
    bare(axis)


def cropToHeart(label, pad=32):
    """Bounding box around the foreground so panels zoom into the heart."""
    ys, xs = np.where(label > 0)
    if ys.size == 0:
        return slice(None), slice(None)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad, label.shape[0])
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad, label.shape[1])
    return slice(y0, y1), slice(x0, x1)


def legendHandles():
    return [Patch(facecolor=CLASS_COLORS[c], label=CLASS_NAMES[c]) for c in FOREGROUND]


# ---------------------------------------------------------------------------
# Slice selection + model outputs.
# ---------------------------------------------------------------------------

def selectTestSlices(testPaths, numSlices):
    """Pick `numSlices` informative test slices, spread across patients.

    Prefers slices that contain all three structures; falls back to any slice
    with foreground if too few all-three slices exist.
    """
    full, anyFg = [], []
    for path in testPaths:
        with h5py.File(path, "r") as handle:
            label = handle["label"][:]
        for z in range(label.shape[0]):
            present = set(np.unique(label[z])) & set(FOREGROUND)
            if len(present) == 3 and int((label[z] == 3).sum()) >= 30:
                full.append((str(path), z))
            elif present:
                anyFg.append((str(path), z))
    candidates = full if len(full) >= numSlices else (full + anyFg)
    if not candidates:
        raise SystemExit("No foreground test slices found to visualise.")
    if len(candidates) <= numSlices:
        return candidates
    picks = np.linspace(0, len(candidates) - 1, numSlices).round().astype(int)
    return [candidates[i] for i in picks]


def computeOutputs(model, paths, device):
    """{path: (image, label, prediction, entropy)} for the given volume paths."""
    outputs = {}
    for path in paths:
        with h5py.File(path, "r") as handle:
            image = handle["image"][:].astype(np.float32)
            label = handle["label"][:]
        prediction = predictVolume(model, image, device)
        entropy = entropyVolume(model, image, device)
        outputs[path] = (image, label, prediction, entropy)
    return outputs


# ---------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------

def savePredictionFigure(chosen, outputs, outPath):
    """MRI | ground truth | prediction, one row per slice."""
    rows = len(chosen)
    figure, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows), squeeze=False)
    for row, (path, z) in enumerate(chosen):
        image, label, prediction, _ = outputs[path]
        img, lab, pred = image[z], label[z], prediction[z]
        rowSlice, colSlice = cropToHeart(lab)
        present = [c for c in FOREGROUND if (lab == c).any()]
        meanDice = float(np.mean([diceScore(pred == c, lab == c) for c in present])) \
            if present else float("nan")

        axes[row][0].imshow(img[rowSlice, colSlice], cmap="gray", interpolation="none")
        bare(axes[row][0])
        axes[row][0].set_ylabel(f"{Path(path).stem}\nz={z}", fontsize=8)
        overlayClasses(axes[row][1], img[rowSlice, colSlice], lab[rowSlice, colSlice])
        overlayClasses(axes[row][2], img[rowSlice, colSlice], pred[rowSlice, colSlice])
        axes[row][2].set_xlabel(f"Dice {meanDice:.2f}", fontsize=8)
        if row == 0:
            axes[row][0].set_title("MRI", fontsize=10)
            axes[row][1].set_title("Ground truth", fontsize=10)
            axes[row][2].set_title("Prediction", fontsize=10)

    figure.legend(handles=legendHandles(), loc="lower center", ncol=3, fontsize=9)
    figure.suptitle("Qualitative segmentation results", fontsize=12)
    figure.tight_layout(rect=[0, 0.04, 1, 0.97])
    figure.savefig(outPath, dpi=180)
    plt.close(figure)
    print(f"  wrote {outPath}")


def saveEntropyFigure(chosen, outputs, outPath):
    """MRI | ground truth | predictive-entropy heatmap with the GT outline."""
    rows = len(chosen)
    figure, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows), squeeze=False)
    heat = None
    for row, (path, z) in enumerate(chosen):
        image, label, _, entropy = outputs[path]
        img, lab, ent = image[z], label[z], entropy[z]
        rowSlice, colSlice = cropToHeart(lab)

        axes[row][0].imshow(img[rowSlice, colSlice], cmap="gray", interpolation="none")
        bare(axes[row][0])
        axes[row][0].set_ylabel(f"{Path(path).stem}\nz={z}", fontsize=8)
        overlayClasses(axes[row][1], img[rowSlice, colSlice], lab[rowSlice, colSlice])

        axes[row][2].imshow(img[rowSlice, colSlice], cmap="gray", interpolation="none")
        heat = axes[row][2].imshow(ent[rowSlice, colSlice], cmap="magma", alpha=0.65,
                                   interpolation="none")
        for classId in FOREGROUND:                       # white GT outline for reference
            classMask = lab[rowSlice, colSlice] == classId
            if classMask.any():
                axes[row][2].contour(classMask, levels=[0.5], colors="white", linewidths=0.6)
        bare(axes[row][2])
        if row == 0:
            axes[row][0].set_title("MRI", fontsize=10)
            axes[row][1].set_title("Ground truth", fontsize=10)
            axes[row][2].set_title("Predictive entropy", fontsize=10)

    if heat is not None:
        figure.colorbar(heat, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01, label="entropy")
    figure.suptitle("Predictive entropy vs. structure boundaries", fontsize=12)
    figure.savefig(outPath, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"  wrote {outPath}")


def saveTrainingCurve(historyPath, outPath):
    """Train loss (left axis) + validation Dice (right axis) per epoch."""
    rounds, losses, vals = [], [], []
    with open(historyPath) as handle:
        for record in csv.DictReader(handle):
            rounds.append(int(record["round"]))
            losses.append(float(record["loss"]))
            vals.append(float(record["valDice"]))
    if not losses:
        print(f"  {historyPath} is empty; skipping training curve")
        return

    steps = range(1, len(losses) + 1)
    figure, lossAxis = plt.subplots(figsize=(7.5, 4.5))
    lossAxis.plot(steps, losses, color="tab:red", marker=".", linewidth=1.5, label="train loss")
    lossAxis.set_xlabel("epoch (cumulative over rounds)")
    lossAxis.set_ylabel("train loss", color="tab:red")
    lossAxis.tick_params(axis="y", labelcolor="tab:red")

    diceAxis = lossAxis.twinx()
    diceAxis.plot(steps, vals, color="tab:blue", marker=".", linewidth=1.5, label="val Dice")
    diceAxis.set_ylabel("validation Dice", color="tab:blue")
    diceAxis.tick_params(axis="y", labelcolor="tab:blue")

    for i in range(1, len(rounds)):                      # mark entropy-loop round boundaries
        if rounds[i] != rounds[i - 1]:
            lossAxis.axvline(i + 0.5, color="gray", linestyle=":", alpha=0.6)

    lossAxis.set_title("Training curve")
    figure.tight_layout()
    figure.savefig(outPath, dpi=180)
    plt.close(figure)
    print(f"  wrote {outPath}")


# ---------------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Qualitative figures for a finished run.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None,
                        help="Config (defaults to the run's saved config_used.yaml, "
                             "else configs/acdc.yaml).")
    parser.add_argument("--dataDir", type=Path, default=None,
                        help="Dataset root (defaults to dataDir in the config).")
    parser.add_argument("--outDir", type=Path, default=None,
                        help="Where to write figures (defaults to <checkpoint>/../figures).")
    parser.add_argument("--numSlices", type=int, default=6)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    savedConfig = args.checkpoint.parent / "config_used.yaml"
    configPath = args.config or (savedConfig if savedConfig.exists()
                                 else Path("configs/acdc.yaml"))
    cfg = loadConfig(configPath)
    dataDir = args.dataDir or Path(cfg["dataDir"])
    testPaths = sorted((dataDir / "test").glob("*.h5"))
    if not testPaths:
        raise FileNotFoundError(f"No test .h5 files in {dataDir / 'test'}")

    requested = args.device or (cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    device = torch.device(requested if (requested != "cuda" or torch.cuda.is_available()) else "cpu")
    model = buildModel(cfg, device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()

    outDir = args.outDir or (args.checkpoint.parent / "figures")
    outDir.mkdir(parents=True, exist_ok=True)

    chosen = selectTestSlices(testPaths, args.numSlices)
    print(f"Visualising {len(chosen)} test slices from {args.checkpoint} on {device} ...")
    outputs = computeOutputs(model, sorted({path for path, _ in chosen}), device)

    savePredictionFigure(chosen, outputs, outDir / "predictions.png")
    saveEntropyFigure(chosen, outputs, outDir / "entropy.png")

    historyPath = args.checkpoint.parent / "training_history.csv"
    if historyPath.exists():
        saveTrainingCurve(historyPath, outDir / "training_curve.png")
    else:
        print(f"  no {historyPath.name} next to the checkpoint; skipping training curve")


if __name__ == "__main__":
    main()
