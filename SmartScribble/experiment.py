"""Orchestration: run one placement experiment end to end.

A single experiment = one placement strategy + one seed:

    centerline      geometric stroke at depth 1.0 (medial axis)
    boundary        geometric stroke at depth 0.0 (boundary ring)
    depth           geometric stroke at an arbitrary depth in [0, 1]
    entropy_guided  iterative entropy-guided *placement* (centerline warm-up,
                    then a few rounds of train -> entropy -> re-place -> retrain
                    over the whole training set). This is model-in-the-loop
                    *placement*, not active data acquisition.

It generates scribbles, trains a U-Net, evaluates on the test set, measures the
scribbles' boundary overlap, and writes everything under <resultsDir>/<runName>/.
"""

import csv
import json
import time
from pathlib import Path

import torch
import yaml

from smartscribble.data import listSplit, loadVolumes
from smartscribble.entropy import entropyMaps
from smartscribble.evaluation import evaluateTestSet, nanToNone, writePerPatientCsv
from smartscribble.metrics import scribbleBoundaryFraction, scribbleRealizedDepth
from smartscribble.scribbles import (
    buildEntropyStore,
    buildGeometricStore,
    buildRandomStore,
    countLabelledPixels,
)
from smartscribble.training import setSeed, trainModel

STRATEGY_DEPTH = {"centerline": 1.0, "boundary": 0.0}


def writeTrainingHistory(history, csvPath):
    """Per-epoch loss + validation Dice, for the training-curve figure."""
    with open(csvPath, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["round", "epoch", "loss", "valDice"])
        for row in history:
            writer.writerow([row["round"], row["epoch"],
                             f"{row['loss']:.6f}", f"{row['valDice']:.6f}"])


def makeRunName(cfg, strategy, depth, seed, tag=None):
    """Run-folder name encoding every knob that defines the experiment.

    Budget is always included and the noise / loop / top-fraction knobs are added
    so that budget, noise and round sweeps land in distinct folders instead of
    silently overwriting each other.
    """
    parts = [cfg["dataset"], strategy]
    if strategy == "depth":
        parts.append(f"d{depth:.2f}")
    parts.append(f"b{cfg['placement']['budget']}")
    severity = cfg["noise"]["severity"]
    if severity > 0:
        parts.append(f"noise{severity:.2f}")
    if not cfg["training"].get("augment", True):
        parts.append("aug0")          # default is augment=True; only mark the off case
    if strategy == "entropy_guided":
        parts.append(f"r{cfg['loop']['rounds']}")
        parts.append(f"top{cfg['placement']['topFraction']:.2f}")
    if tag:
        parts.append(tag)
    parts.append(f"seed{seed}")
    return "_".join(parts)


def buildScribbles(cfg, strategy, depth, seed, trainPaths, valPaths,
                   trainCache, valCache, device, epochs):
    """Produce the final scribble store + trained model for `strategy`.

    Geometric strategies need no model; `entropy_guided` runs the iterative
    placement loop. Returns (model, scribbleStore, bestValDice).
    """
    placement, scribbleCfg = cfg["placement"], cfg["scribble"]
    budget, topFraction = placement["budget"], placement["topFraction"]
    storeKwargs = dict(
        backgroundMargin=scribbleCfg["backgroundMargin"],
        backgroundMaxPixels=scribbleCfg["backgroundMaxPixels"],
        severity=cfg["noise"]["severity"],
    )

    if strategy == "entropy_guided":
        rounds = cfg["loop"]["rounds"]
        store = buildGeometricStore(trainCache, depth=1.0, budget=budget, runSeed=seed, **storeKwargs)
        model, bestVal, history = None, 0.0, []
        for roundIdx in range(rounds):
            model, bestVal, roundHistory = trainModel(
                cfg, trainPaths, valPaths, trainCache, valCache,
                store, device, epochs, seed, roundIdx=roundIdx)
            history.extend(roundHistory)
            if roundIdx < rounds - 1:
                print(f"  computing entropy maps after round {roundIdx} ...")
                maps = entropyMaps(model, trainCache, device)
                store = buildEntropyStore(trainCache, maps, budget=budget,
                                          topFraction=topFraction, runSeed=seed, **storeKwargs)
        return model, store, bestVal, history

    if strategy == "random":
        store = buildRandomStore(trainCache, budget=budget, runSeed=seed, **storeKwargs)
    else:
        depthValue = STRATEGY_DEPTH.get(strategy, depth)
        store = buildGeometricStore(trainCache, depth=depthValue, budget=budget,
                                    runSeed=seed, **storeKwargs)
    model, bestVal, history = trainModel(cfg, trainPaths, valPaths, trainCache, valCache,
                                         store, device, epochs, seed)
    return model, store, bestVal, history


def runExperiment(cfg, strategy, depth, seed, maxTrain, maxVal, maxTest, epochs, tag=None):
    setSeed(seed)
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")

    dataDir = Path(cfg["dataDir"])
    trainPaths = listSplit(dataDir, "train")[:maxTrain]
    valPaths = listSplit(dataDir, "val")[:maxVal]
    testPaths = listSplit(dataDir, "test")[:maxTest]
    print(f"dataset={cfg['dataset']}  strategy={strategy}  depth={depth}  seed={seed}  "
          f"device={device}\n  train={len(trainPaths)} val={len(valPaths)} test={len(testPaths)}")

    trainCache = loadVolumes(trainPaths)
    valCache = loadVolumes(valPaths)

    startTime = time.time()
    model, finalStore, bestVal, history = buildScribbles(
        cfg, strategy, depth, seed, trainPaths, valPaths, trainCache, valCache, device, epochs,
    )
    elapsed = time.time() - startTime

    print("\nEvaluating on the test set ...")
    testResult = evaluateTestSet(model, testPaths, device, numClasses=cfg["numClasses"])
    effort = countLabelledPixels(finalStore)
    labelledFgPixels = effort["foreground"]
    percentLabelled = (100.0 * effort["total"] / effort["imagePixels"]
                       if effort["imagePixels"] else 0.0)
    boundaryFraction = scribbleBoundaryFraction(finalStore, trainCache)
    realizedDepth = scribbleRealizedDepth(finalStore, trainCache)

    runName = makeRunName(cfg, strategy, depth, seed, tag=tag)
    outDir = Path(cfg["resultsDir"]) / runName
    outDir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), outDir / "best.pth")
    # Save the exact resolved config beside the checkpoint so evaluate.py /
    # visualize.py can rebuild the matching architecture without guessing which
    # --config produced it (a mismatched config silently fails to load).
    with open(outDir / "config_used.yaml", "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    writePerPatientCsv(testResult, outDir / "test_per_patient.csv")
    writeTrainingHistory(history, outDir / "training_history.csv")

    meta = {
        "dataset": cfg["dataset"],
        "strategy": strategy,
        "depth": depth if strategy == "depth" else STRATEGY_DEPTH.get(strategy, None),
        "seed": seed,
        "budget": cfg["placement"]["budget"],
        "topFraction": cfg["placement"]["topFraction"] if strategy == "entropy_guided" else None,
        "rounds": cfg["loop"]["rounds"] if strategy == "entropy_guided" else None,
        "noiseSeverity": cfg["noise"]["severity"],
        "augment": cfg["training"].get("augment", True),
        "epochs": epochs,
        "maxTrain": maxTrain, "maxVal": maxVal, "maxTest": maxTest,
        "bestValDice": bestVal,
        "testMeanDice": testResult["summary"]["Mean"]["diceMean"],
        "boundaryOverlap": boundaryFraction,
        "realizedDepth": realizedDepth,
        "effort": effort,
        "labelledFgPixels": labelledFgPixels,
        "percentLabelled": percentLabelled,
        "trainSeconds": round(elapsed, 1),
        "summary": testResult["summary"],
    }
    with open(outDir / "result.json", "w") as handle:
        json.dump(nanToNone(meta), handle, indent=2, allow_nan=False)

    summary = testResult["summary"]
    print(f"\n=== {runName} ===")
    print(f"  test mean Dice      = {summary['Mean']['diceMean']:.4f}")
    for name in ("RV", "MYO", "LV"):
        print(f"  {name:<4} dice          = {summary[name]['diceMean']:.4f}")
    print(f"  boundary overlap    = {boundaryFraction['overall']:.3f} "
          f"(RV={boundaryFraction['RV']:.2f} MYO={boundaryFraction['MYO']:.2f} LV={boundaryFraction['LV']:.2f})")
    print(f"  labelled FG pixels  = {labelledFgPixels}  "
          f"({percentLabelled:.3f}% of all image pixels annotated)")
    print(f"  written to {outDir}")
    return meta
