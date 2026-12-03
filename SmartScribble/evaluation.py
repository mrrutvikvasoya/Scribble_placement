"""Test-set evaluation and result serialisation.

`evaluateTestSet` reports per-patient Dice + HD95 over the test volumes and an
aggregate summary; the writers turn that into the CSV/JSON a run leaves on disk.
"""

import csv
import math

import h5py
import numpy as np

from smartscribble.constants import CLASS_NAMES
from smartscribble.metrics import HAS_MEDPY, diceScore, hd95Safe, predictVolume


def evaluateTestSet(model, h5Paths, device, numClasses=4, batchSize=8, verbose=True):
    """Per-patient Dice + HD95 over the test set, plus an aggregate summary."""
    diceByClass = {classId: [] for classId in CLASS_NAMES}
    hd95ByClass = {classId: [] for classId in CLASS_NAMES}
    emptyPredByClass = {classId: 0 for classId in CLASS_NAMES}   # HD95 diagonal-penalty cases
    perPatient = {}

    model.eval()
    for path in h5Paths:
        with h5py.File(path, "r") as handle:
            image = handle["image"][:].astype(np.float32)
            label = handle["label"][:]
            if "voxel_spacing" not in handle.attrs:
                raise KeyError(f"{path} lacks a voxel_spacing attribute (required for HD95 "
                               f"in mm); regenerate it with preprocess.py.")
            spacing = tuple(handle.attrs["voxel_spacing"])
        pred = predictVolume(model, image, device, batchSize=batchSize)

        entry = {}
        patientDice = []
        for classId, name in CLASS_NAMES.items():
            predMask = pred == classId
            targetMask = label == classId
            if not targetMask.any():
                entry[name] = {"dice": float("nan"), "hd95": float("nan")}
                continue
            dice = diceScore(predMask, targetMask)
            hd = (hd95Safe(predMask, targetMask, spacing, context=f"{path.stem}/{name}")
                  if HAS_MEDPY else float("nan"))
            entry[name] = {"dice": dice, "hd95": hd}
            diceByClass[classId].append(dice)
            patientDice.append(dice)
            if not math.isnan(hd):
                hd95ByClass[classId].append(hd)
                if not predMask.any():            # empty prediction -> diagonal penalty
                    emptyPredByClass[classId] += 1
        entry["mean"] = float(np.mean(patientDice)) if patientDice else float("nan")
        perPatient[path.stem] = entry
        if verbose:
            line = "  ".join(f"{n}={entry[n]['dice']:.3f}" for n in CLASS_NAMES.values())
            print(f"  {path.stem:<26} {line}  mean={entry['mean']:.3f}")

    summary = {
        name: {
            "diceMean": float(np.mean(diceByClass[classId])) if diceByClass[classId] else float("nan"),
            "diceStd": float(np.std(diceByClass[classId])) if diceByClass[classId] else float("nan"),
            "hd95Mean": float(np.mean(hd95ByClass[classId])) if hd95ByClass[classId] else float("nan"),
            "hd95Std": float(np.std(hd95ByClass[classId])) if hd95ByClass[classId] else float("nan"),
            # how many of this class's HD95 values are empty-prediction diagonal
            # penalties (synthetic), vs measured distances -> HD95 reliability.
            "hd95EmptyPred": emptyPredByClass[classId],
            "hd95Scored": len(hd95ByClass[classId]),
        }
        for classId, name in CLASS_NAMES.items()
    }
    patientMeans = [e["mean"] for e in perPatient.values() if not math.isnan(e["mean"])]
    totalEmpty = sum(emptyPredByClass.values())
    totalScored = sum(len(hd95ByClass[c]) for c in CLASS_NAMES)
    summary["Mean"] = {
        "diceMean": float(np.mean(patientMeans)) if patientMeans else float("nan"),
        "diceStd": float(np.std(patientMeans)) if patientMeans else float("nan"),
        "hd95EmptyPred": totalEmpty,
        "hd95Scored": totalScored,
    }
    if verbose and HAS_MEDPY:
        print(f"  HD95: {totalEmpty}/{totalScored} class-cases were EMPTY predictions "
              f"(penalised with the volume diagonal; the rest are measured distances)")
    return {"perPatient": perPatient, "summary": summary}


def formatCell(value, precision=6):
    if isinstance(value, float) and math.isnan(value):
        return ""
    return f"{value:.{precision}f}"


def writePerPatientCsv(result, csvPath):
    csvPath.parent.mkdir(parents=True, exist_ok=True)
    with open(csvPath, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patientId", "RV", "MYO", "LV", "mean",
                         "RV_hd95", "MYO_hd95", "LV_hd95"])
        for patientId, entry in result["perPatient"].items():
            writer.writerow([
                patientId,
                formatCell(entry["RV"]["dice"]),
                formatCell(entry["MYO"]["dice"]),
                formatCell(entry["LV"]["dice"]),
                formatCell(entry["mean"]),
                formatCell(entry["RV"]["hd95"], 4),
                formatCell(entry["MYO"]["hd95"], 4),
                formatCell(entry["LV"]["hd95"], 4),
            ])


def nanToNone(obj):
    """Recursively replace NaN with None so the result is valid JSON."""
    if isinstance(obj, float):
        return None if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {key: nanToNone(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [nanToNone(value) for value in obj]
    return obj
