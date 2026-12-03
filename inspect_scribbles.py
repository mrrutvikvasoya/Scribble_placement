"""Visual + numeric QA for the scribble generator.

For a handful of ACDC slices it draws every placement method side by side over
the MRI (with the GT outline for reference) and writes:

    scribble_inspection/slice_*.png   one figure per slice, all methods
    scribble_inspection/analysis.txt  per-method numeric checks

It also checks the things you would otherwise eyeball: stroke length (does it
match the budget), single-connectedness, the mean normalized depth of each stroke
(should track the requested depth), empty strokes, and label leakage (any
scribble pixel whose class disagrees with the GT).

Usage:
    python inspect_scribbles.py                       # geometric methods only
    python inspect_scribbles.py --checkpoint results/acdc_centerline_seed0/best.pth
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label as connectedComponents

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from smartscribble import scribbles as S
from smartscribble.metrics import boundaryOverlap

CLASS_COLORS = {0: (1.0, 0.85, 0.0), 1: (0.90, 0.10, 0.10), 2: (0.10, 0.80, 0.20), 3: (0.20, 0.45, 0.95)}
CLASS_NAMES = {0: "background", 1: "RV", 2: "MYO", 3: "LV"}
FOREGROUND = (1, 2, 3)

# (label, depth) for the geometric methods; entropy_guided is added separately.
GEOMETRIC_METHODS = [
    ("centerline (d=1.0)", 1.0),
    ("depth=0.70", 0.70),
    ("depth=0.50", 0.50),
    ("depth=0.30", 0.30),
    ("boundary (d=0.0)", 0.0),
]


def normalizedDepthOfStroke(strokeMask, classMask):
    """Mean normalized boundary depth (0=edge, 1=medial axis) of stroke pixels."""
    if not strokeMask.any():
        return float("nan")
    edt = distance_transform_edt(classMask)
    if edt.max() < 1.0:
        return 0.0
    return float((edt[strokeMask] / edt.max()).mean())


def analyseSlice(label, scribble, budget):
    """Per-class checks for one generated scribble against its GT label."""
    rows = []
    for classId in FOREGROUND:
        classMask = label == classId
        strokeMask = scribble == classId
        if not classMask.any():
            continue
        components = 0
        if strokeMask.any():
            _, components = connectedComponents(strokeMask, structure=np.ones((3, 3)))
        leak = int((strokeMask & ~classMask).sum())
        rows.append({
            "class": CLASS_NAMES[classId],
            "length": int(strokeMask.sum()),
            "components": components,
            "depth": normalizedDepthOfStroke(strokeMask, classMask),
            "boundaryFrac": (boundaryOverlap(strokeMask, classMask)
                             if strokeMask.any() else float("nan")),
            "leak": leak,
            "empty": not strokeMask.any(),
        })
    return rows


def overlayPanel(axis, image, scribble, label, title):
    axis.imshow(image, cmap="gray", interpolation="none")
    overlay = np.zeros((*scribble.shape, 4), dtype=np.float32)
    for classId, color in CLASS_COLORS.items():
        mask = scribble == classId
        if classId != 0:                       # thicken FG strokes for visibility,
            # but clip back to the true class so the figure never *shows* a stroke
            # outside its region (the strokes themselves are always inside).
            mask = binary_dilation(mask) & (label == classId)
        overlay[mask] = (*color, 1.0)
    axis.imshow(overlay, interpolation="none")
    for classId in FOREGROUND:                 # faint GT outline for reference
        gtMask = label == classId
        if gtMask.any():
            axis.contour(gtMask, levels=[0.5], colors=[CLASS_COLORS[classId]],
                         linewidths=0.6, alpha=0.45)
    axis.set_title(title, fontsize=9)
    axis.set_xticks([]); axis.set_yticks([])


def gtPanel(axis, image, label, title):
    axis.imshow(image, cmap="gray", interpolation="none")
    overlay = np.zeros((*label.shape, 4), dtype=np.float32)
    for classId in FOREGROUND:
        overlay[label == classId] = (*CLASS_COLORS[classId], 0.45)
    axis.imshow(overlay, interpolation="none")
    axis.set_title(title, fontsize=9)
    axis.set_xticks([]); axis.set_yticks([])


def cropToHeart(label, pad=40):
    """A bounding box around the foreground so panels zoom into the heart."""
    ys, xs = np.where(label > 0)
    if ys.size == 0:
        return slice(None), slice(None)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, label.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, label.shape[1])
    return slice(y0, y1), slice(x0, x1)


def selectSlices(dataDir, numSlices):
    """Pick diverse slices: ones with all 3 classes, plus a couple of apical ones."""
    trainDir = Path(dataDir) / "train"
    paths = sorted(trainDir.glob("*.h5"))
    if not paths:
        raise FileNotFoundError(
            f"No .h5 files in {trainDir} — run this from the repo root "
            f"(CV/SmartScribble) or pass the right --dataDir.")
    full, apical = [], []
    for path in paths:
        with h5py.File(path, "r") as handle:
            label = handle["label"][:]
        for z in range(label.shape[0]):
            present = set(np.unique(label[z])) & set(FOREGROUND)
            lvArea = int((label[z] == 3).sum())
            if len(present) == 3 and lvArea >= 30:
                full.append((str(path), z))
            elif 0 < lvArea < S.MIN_STROKE_PIXELS * 3:
                apical.append((str(path), z))
        if len(full) >= numSlices * 3 and len(apical) >= 3:
            break
    rng = np.random.default_rng(0)
    # Reserve up to 2 slots for apical slices; keep the count in [0, len(full)] so
    # small --numSlices (e.g. 1 or 2) can never ask for a negative sample size.
    nFull = max(0, min(numSlices - 2, len(full)))
    chosen = [full[i] for i in rng.choice(len(full), size=nFull, replace=False)] if nFull else []
    chosen += apical[:2]
    return chosen[:numSlices]   # honour --numSlices exactly (e.g. 1 -> one slice)


def loadEntropyForSlices(checkpoint, slices, dataDir, configPath):
    """Optional: compute a real entropy map per inspected slice from a checkpoint."""
    import torch
    from smartscribble.config import loadConfig
    from smartscribble.entropy import entropyVolume
    from smartscribble.model import buildModel
    cfg = loadConfig(configPath)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = buildModel(cfg, device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    cache = {}
    for pathKey, _ in slices:
        if pathKey in cache:
            continue
        with h5py.File(pathKey, "r") as handle:
            image = handle["image"][:].astype(np.float32)
        cache[pathKey] = entropyVolume(model, image, device)
    return cache


def main():
    parser = argparse.ArgumentParser(description="Visual + numeric QA for scribbles.")
    parser.add_argument("--dataDir", type=Path, default=Path("data/h5"))
    parser.add_argument("--outDir", type=Path, default=Path("scribble_inspection"))
    parser.add_argument("--numSlices", type=int, default=10)
    parser.add_argument("--budget", type=int, default=25)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="If given, also draw the entropy_guided method using this model.")
    parser.add_argument("--config", type=Path, default=None,
                        help="Config for the --checkpoint model (defaults to the run's saved "
                             "config_used.yaml, else configs/acdc.yaml).")
    args = parser.parse_args()

    args.outDir.mkdir(parents=True, exist_ok=True)
    slices = selectSlices(args.dataDir, args.numSlices)
    if not slices:
        raise SystemExit("No qualifying slices found to inspect (check --dataDir / --numSlices).")
    print(f"Selected {len(slices)} slices for inspection.")

    entropyByPath = None
    if args.checkpoint is not None and args.checkpoint.exists():
        savedConfig = args.checkpoint.parent / "config_used.yaml"
        configPath = args.config or (savedConfig if savedConfig.exists() else Path("configs/acdc.yaml"))
        print(f"Loading entropy from {args.checkpoint}  (config: {configPath}) ...")
        entropyByPath = loadEntropyForSlices(args.checkpoint, slices, args.dataDir, configPath)

    # method label -> aggregated per-class stats across all slices
    aggregate = {}

    def record(methodLabel, rows):
        bucket = aggregate.setdefault(methodLabel, {})
        for row in rows:
            store = bucket.setdefault(row["class"], {"length": [], "comp1": 0, "n": 0,
                                                     "depth": [], "boundaryFrac": [],
                                                     "leak": 0, "empty": 0})
            store["n"] += 1
            store["length"].append(row["length"])
            store["comp1"] += int(row["components"] == 1)
            if not np.isnan(row["depth"]):
                store["depth"].append(row["depth"])
            if not np.isnan(row["boundaryFrac"]):
                store["boundaryFrac"].append(row["boundaryFrac"])
            store["leak"] += row["leak"]
            store["empty"] += int(row["empty"])

    for sliceNo, (pathKey, z) in enumerate(slices):
        with h5py.File(pathKey, "r") as handle:
            image = handle["image"][z]
            label = handle["label"][z].astype(np.int64)

        methods = list(GEOMETRIC_METHODS)
        scribblesForSlice = []
        sliceSeed = S.mixSeeds(S.stringToInt(Path(pathKey).stem), z)
        for title, depth in methods:
            scribble = S.geometricScribble(label, depth=depth, budget=args.budget, sliceSeed=sliceSeed)
            scribblesForSlice.append((title, scribble))
            record(title, analyseSlice(label, scribble, args.budget))

        randomScribble = S.randomScribble(label, budget=args.budget, sliceSeed=sliceSeed)
        scribblesForSlice.append(("random", randomScribble))
        record("random", analyseSlice(label, randomScribble, args.budget))

        if entropyByPath is not None:
            entropyMap = entropyByPath[pathKey][z]
            scribble = S.entropyScribble(label, entropyMap, budget=args.budget,
                                         topFraction=0.30, sliceSeed=sliceSeed)
            scribblesForSlice.append(("entropy_guided", scribble))
            record("entropy_guided", analyseSlice(label, scribble, args.budget))

        rowSlice, colSlice = cropToHeart(label)
        panels = 1 + len(scribblesForSlice)
        cols = 4
        rows = int(np.ceil(panels / cols))
        figure, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows))
        axes = np.atleast_1d(axes).ravel()
        gtPanel(axes[0], image[rowSlice, colSlice], label[rowSlice, colSlice], "Ground truth")
        for i, (title, scribble) in enumerate(scribblesForSlice, start=1):
            overlayPanel(axes[i], image[rowSlice, colSlice], scribble[rowSlice, colSlice],
                         label[rowSlice, colSlice], title)
        for j in range(panels, len(axes)):
            axes[j].axis("off")

        legend = [Patch(facecolor=CLASS_COLORS[c], label=CLASS_NAMES[c]) for c in (1, 2, 3, 0)]
        figure.legend(handles=legend, loc="lower center", ncol=4, fontsize=9)
        figure.suptitle(f"{Path(pathKey).stem}  slice z={z}", fontsize=11)
        figure.tight_layout(rect=[0, 0.04, 1, 0.97])
        outPath = args.outDir / f"slice_{sliceNo:02d}_{Path(pathKey).stem}_z{z}.png"
        figure.savefig(outPath, dpi=130)
        plt.close(figure)
        print(f"  wrote {outPath}")

    writeAnalysis(aggregate, args.outDir / "analysis.txt", args.budget)


def writeAnalysis(aggregate, outPath, budget):
    lines = [f"Scribble QA  (budget = {budget} px)", "=" * 72, ""]
    totalLeak = 0
    for methodLabel, perClass in aggregate.items():
        lines.append(f"{methodLabel}")
        lines.append(f"  {'class':<10}{'n':>4}{'meanLen':>9}{'1-comp%':>9}"
                     f"{'meanDepth':>11}{'bnd%':>7}{'empty':>7}{'leak':>6}")
        for className in ("RV", "MYO", "LV"):
            if className not in perClass:
                continue
            store = perClass[className]
            meanLen = np.mean(store["length"]) if store["length"] else 0.0
            comp1pct = 100.0 * store["comp1"] / max(store["n"], 1)
            meanDepth = np.mean(store["depth"]) if store["depth"] else float("nan")
            boundaryPct = 100.0 * np.mean(store["boundaryFrac"]) if store["boundaryFrac"] else float("nan")
            totalLeak += store["leak"]
            lines.append(f"  {className:<10}{store['n']:>4}{meanLen:>9.1f}{comp1pct:>8.0f}%"
                         f"{meanDepth:>11.2f}{boundaryPct:>6.0f}%{store['empty']:>7}{store['leak']:>6}")
        lines.append("")
    lines.append("-" * 72)
    lines.append(f"TOTAL LABEL-LEAKAGE PIXELS (must be 0): {totalLeak}")
    lines.append("Notes: meanDepth ~ requested depth for the geometric methods")
    lines.append("       (0=boundary .. 1=centerline); random has no single target -- it draws")
    lines.append("       a uniform depth in [0,1] per stroke, so its meanDepth sits near 0.5")
    lines.append("       with wide spread across the dial;")
    lines.append("       bnd% = % of stroke pixels on the class boundary band (boundary-overlap);")
    lines.append("       meanLen ~ budget EXCEPT centerline (d=1) on compact structures,")
    lines.append("       where the medial axis is a short mark (a disk's centre is a point).")
    text = "\n".join(lines)
    outPath.write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
