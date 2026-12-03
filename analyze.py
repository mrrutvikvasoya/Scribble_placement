"""Analysis & figures for finished runs.

Reads every <resultsDir>/<run>/ folder that contains a result.json +
test_per_patient.csv and produces:

    summary       per-strategy mean Dice with 95% CI (seed-averaged per patient)
    equivalence   entropy_guided vs boundary: paired Wilcoxon + pre-registered
                  TOST equivalence test at margin --delta (default 0.01)
    depth         the placement-depth law: Dice vs normalized depth, with d*,
                  written to <resultsDir>/figures/depth_law.png

Runs are grouped by their full experimental identity (strategy + budget + noise +
rounds + augment), so distinct conditions are never silently averaged together.
Shared flags go *after* the subcommand: `--resultsDir`, `--dataset`, and the
`--budget` / `--noise` filters. Sweep/compare commands (depth/budget/noise/
equivalence) refuse to mix more than one value of a confounding knob.

Examples:
    python analyze.py summary
    python analyze.py depth --budget 25 --noise 0
    python analyze.py equivalence --delta 0.01 --budget 25
"""

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

CLASS_COLUMNS = ["RV", "MYO", "LV"]
CLASS_IDS = {"RV": 1, "MYO": 2, "LV": 3}   # label ids matching CLASS_COLUMNS


def parseCell(text):
    text = (text or "").strip()
    if text == "":
        return float("nan")
    return float(text)


def loadRuns(resultsDir):
    """Every run as {strategy, depth, seed, dataset, label, perPatient}."""
    resultsDir = Path(resultsDir)
    if not resultsDir.exists():
        raise SystemExit(f"Results directory not found: {resultsDir}")
    runs = []
    for runDir in sorted(resultsDir.iterdir()):
        metaPath = runDir / "result.json"
        csvPath = runDir / "test_per_patient.csv"
        if not (metaPath.exists() and csvPath.exists()):
            continue
        with open(metaPath) as handle:
            meta = json.load(handle)
        perPatient = {}
        with open(csvPath) as handle:
            for row in csv.DictReader(handle):
                perPatient[row["patientId"]] = {
                    "mean": parseCell(row["mean"]),
                    "RV": parseCell(row["RV"]),
                    "MYO": parseCell(row["MYO"]),
                    "LV": parseCell(row["LV"]),
                }
        strategy = meta["strategy"]
        depth = meta.get("depth")
        label = strategy if strategy != "depth" else f"depth={depth:.2f}"
        effort = meta.get("effort") or {}
        # Prefer the explicit foreground count; fall back for older runs.
        labelledFg = meta.get("labelledFgPixels")
        if labelledFg is None:
            labelledFg = effort.get("foreground",
                                    effort.get("total", 0) - effort.get("background", 0))
        percentLabelled = meta.get("percentLabelled")
        if percentLabelled is None and effort.get("imagePixels"):
            percentLabelled = 100.0 * effort.get("total", 0) / effort["imagePixels"]
        # Macro HD95 (mm): mean of the per-class HD95 means stored in result.json.
        # None when medpy was absent at run time (the field is then null).
        summaryMeta = meta.get("summary") or {}
        classHd95 = [summaryMeta.get(name, {}).get("hd95Mean") for name in CLASS_COLUMNS]
        classHd95 = [h for h in classHd95 if h is not None]
        hd95 = float(np.mean(classHd95)) if classHd95 else None
        runs.append({
            "strategy": strategy,
            "depth": depth,
            "seed": meta["seed"],
            "dataset": meta.get("dataset", "?"),
            "label": label,
            "perPatient": perPatient,
            "boundaryOverlap": meta.get("boundaryOverlap"),
            "realizedDepth": meta.get("realizedDepth"),
            "budget": meta.get("budget"),
            "noiseSeverity": meta.get("noiseSeverity") or 0.0,
            "rounds": meta.get("rounds"),
            "topFraction": meta.get("topFraction"),
            "augment": meta.get("augment", True),
            "labelledFgPixels": labelledFg,
            "percentLabelled": percentLabelled,
            "testMeanDice": meta.get("testMeanDice"),
            "hd95": hd95,
        })
    return runs


def conditionLabel(run):
    """Full experimental identity (everything but seed), so distinct conditions
    are never silently averaged together in summary/boundary/boxplot."""
    parts = [run["strategy"]]
    if run["strategy"] == "depth" and run["depth"] is not None:
        parts.append(f"d{run['depth']:.2f}")
    parts.append(f"b{run['budget']}")
    if run["noiseSeverity"]:
        parts.append(f"n{run['noiseSeverity']:.2f}")
    if run["strategy"] == "entropy_guided":
        if run.get("rounds"):
            parts.append(f"r{run['rounds']}")
        if run.get("topFraction") is not None:
            parts.append(f"top{run['topFraction']:.2f}")
    if run.get("augment") is False:
        parts.append("aug0")
    return "_".join(parts)


def ensureSingle(runs, key, flagName):
    """Refuse to sweep/compare across more than one value of a confounding knob."""
    values = sorted({run[key] for run in runs})
    if len(values) > 1:
        raise SystemExit(
            f"Runs span multiple {key}={values}; pass {flagName} to pick one "
            f"(or analyse each in its own --resultsDir).")


def loadFilteredRuns(args):
    """Load runs and keep a single dataset, so ACDC and MSCMR are never mixed."""
    runs = loadRuns(args.resultsDir)
    datasets = sorted({run["dataset"] for run in runs})
    if getattr(args, "dataset", None):
        runs = [run for run in runs if run["dataset"] == args.dataset]
        if not runs:
            raise SystemExit(f"No runs for dataset={args.dataset!r}. Available: {datasets}")
    elif len(datasets) > 1:
        raise SystemExit(f"Results mix datasets {datasets}; pass --dataset to pick one.")
    if getattr(args, "budget", None) is not None:
        runs = [run for run in runs if run["budget"] == args.budget]
    if getattr(args, "noise", None) is not None:
        runs = [run for run in runs if abs(run["noiseSeverity"] - args.noise) < 1e-9]
    if not runs:
        raise SystemExit("No runs match the given --dataset/--budget/--noise filters.")
    return runs


def seedAveragedPerPatient(runs, column="mean"):
    """{patientId: mean over seeds AND frames of `column`} for one strategy.

    The two cardiac phases of a patient (ED and ES, stored as `patientXXX_ED` /
    `_ES`) are collapsed to ONE value per patient. They are the same heart, so
    treating each frame as an independent unit would roughly double n and make the
    CIs / paired tests anti-conservative. Aggregating to the patient is the
    independent unit of analysis.
    """
    collected = defaultdict(list)
    for run in runs:
        for frameId, values in run["perPatient"].items():
            value = values[column]
            if not np.isnan(value):
                patientId = frameId.split("_")[0]   # patientXXX_ED/_ES -> patientXXX
                collected[patientId].append(value)
    return {patientId: float(np.mean(vals)) for patientId, vals in collected.items() if vals}


def meanAndCi(values, confidence=0.95):
    """Mean and half-width of the t-based confidence interval."""
    values = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(values[0]), float("nan"), 1
    mean = float(values.mean())
    standardError = float(values.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * standardError)
    return mean, half, n


def groupByLabel(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["label"]].append(run)
    return grouped


def groupByCondition(runs):
    """Group by full experimental identity (never averages across budget/noise/…)."""
    grouped = defaultdict(list)
    for run in runs:
        grouped[conditionLabel(run)].append(run)
    return grouped


def commandSummary(args):
    runs = loadFilteredRuns(args)
    if not runs:
        print(f"No runs found under {args.resultsDir}")
        return
    grouped = groupByCondition(runs)
    print(f"dataset = {runs[0]['dataset']}")
    print(f"{'condition':<32}{'seeds':>6}{'patients':>9}{'meanDice':>11}{'95% CI':>11}"
          f"{'seedSD':>9}{'HD95mm':>9}{'%lab':>8}{'Dice/1k px':>12}")
    print("-" * 107)
    for label in sorted(grouped):
        labelRuns = grouped[label]
        perPatient = seedAveragedPerPatient(labelRuns)
        mean, half, n = meanAndCi(list(perPatient.values()))
        seeds = len({run["seed"] for run in labelRuns})
        ciText = f"+/-{half:.4f}" if not np.isnan(half) else "n/a"
        # Seed-to-seed spread: std of each seed's whole-run mean Dice (the CI above
        # averages seeds out, so this is where seed instability shows up).
        seedMeans = [r["testMeanDice"] for r in labelRuns if r.get("testMeanDice") is not None]
        sdText = f"{np.std(seedMeans):.4f}" if len(seedMeans) > 1 else "n/a"
        pixels = np.mean([r["labelledFgPixels"] for r in labelRuns if r["labelledFgPixels"]])
        perKpx = 1000.0 * mean / pixels if pixels else float("nan")
        pcts = [r["percentLabelled"] for r in labelRuns if r.get("percentLabelled") is not None]
        pctText = f"{np.mean(pcts):.3f}" if pcts else "n/a"
        hd95s = [r["hd95"] for r in labelRuns if r.get("hd95") is not None]
        hd95Text = f"{np.mean(hd95s):.2f}" if hd95s else "n/a"
        print(f"{label:<32}{seeds:>6}{n:>9}{mean:>11.4f}{ciText:>11}"
              f"{sdText:>9}{hd95Text:>9}{pctText:>8}{perKpx:>12.4f}")
    print("\n%lab        = annotated pixels (any class incl. background) / all image pixels")
    print("seedSD      = std of the per-seed mean Dice (seed-to-seed stability; the 95% CI")
    print("              is over patients with seeds averaged, so check this for seed noise)")
    print("HD95mm      = macro HD95 in mm (mean of per-class HD95; needs medpy)")
    print("Dice/1k px  = 1000 x meanDice / labelled-foreground pixels (the H1/H5 efficiency)")


def tost(differences, delta):
    """Equivalence test on the paired differences.

    Verdict: the 95% CI of the paired mean difference must lie entirely within
    [-delta, +delta]. That is the same as a two-one-sided test (TOST) at
    alpha = 0.025, so `pTost < 0.025` gives the identical decision; we report
    both.
    """
    values = np.asarray([d for d in differences if not np.isnan(d)], dtype=float)
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    nan = float("nan")
    if n < 2:
        # Need at least two paired observations to estimate variance.
        return {"n": n, "meanDiff": mean, "ci95": (nan, nan),
                "pTost": nan, "equivalent": False}
    standardError = float(values.std(ddof=1) / np.sqrt(n))
    if standardError == 0.0:
        # Zero variance (all paired differences identical): the CI is the point
        # `mean`, so equivalence is decided purely by whether it lies in [-d, d].
        equivalent = abs(mean) < delta
        return {"n": n, "meanDiff": mean, "ci95": (mean, mean),
                "pTost": 0.0 if equivalent else 1.0, "equivalent": equivalent}
    tLower = (mean - (-delta)) / standardError
    tUpper = (mean - delta) / standardError
    pLower = float(stats.t.sf(tLower, df=n - 1))   # H0: diff <= -delta
    pUpper = float(stats.t.cdf(tUpper, df=n - 1))   # H0: diff >= +delta
    pTost = max(pLower, pUpper)
    half95 = float(stats.t.ppf(0.975, n - 1) * standardError)   # 95% CI = TOST alpha 0.025
    ci95 = (mean - half95, mean + half95)
    equivalent = (ci95[0] >= -delta) and (ci95[1] <= delta)
    return {"n": n, "meanDiff": mean, "ci95": ci95,
            "pTost": pTost, "equivalent": equivalent}


def commandEquivalence(args):
    runs = loadFilteredRuns(args)
    # Compare entropy_guided vs boundary at a *single* budget/noise/augment.
    ensureSingle(runs, "budget", "--budget")
    ensureSingle(runs, "noiseSeverity", "--noise")
    ensureSingle(runs, "augment", "a single-augment --resultsDir")
    # entropy_guided also carries rounds/topFraction; refuse to pool two different
    # entropy_guided conditions into one arm of the H2 comparison.
    entropyRuns = [run for run in runs if run["strategy"] == "entropy_guided"]
    ensureSingle(entropyRuns, "rounds", "a single-rounds --resultsDir")
    ensureSingle(entropyRuns, "topFraction", "a single-topFraction --resultsDir")
    grouped = groupByLabel(runs)
    if "entropy_guided" not in grouped or "boundary" not in grouped:
        print("Need both 'entropy_guided' and 'boundary' runs for the equivalence test.")
        print(f"Found: {sorted(grouped)}")
        return

    entropyByPatient = seedAveragedPerPatient(grouped["entropy_guided"])
    boundaryByPatient = seedAveragedPerPatient(grouped["boundary"])
    sharedPatients = sorted(set(entropyByPatient) & set(boundaryByPatient))
    entropyValues = np.array([entropyByPatient[p] for p in sharedPatients])
    boundaryValues = np.array([boundaryByPatient[p] for p in sharedPatients])
    differences = entropyValues - boundaryValues

    entropyMean, entropyHalf, _ = meanAndCi(entropyValues)
    boundaryMean, boundaryHalf, _ = meanAndCi(boundaryValues)
    # Wilcoxon is undefined when every paired difference is zero; skip it then.
    canWilcoxon = len(sharedPatients) > 1 and not bool(np.allclose(differences, 0.0))
    wilcoxon = stats.wilcoxon(entropyValues, boundaryValues) if canWilcoxon else None
    result = tost(differences, args.delta)

    print(f"entropy_guided vs boundary  (n={len(sharedPatients)} patients)")
    print(f"  entropy_guided mean Dice = {entropyMean:.4f} +/- {entropyHalf:.4f}")
    print(f"  boundary       mean Dice = {boundaryMean:.4f} +/- {boundaryHalf:.4f}")
    print(f"  mean difference          = {result['meanDiff']:+.4f}")
    if wilcoxon is not None:
        print(f"  paired Wilcoxon p        = {wilcoxon.pvalue:.4g}")
    print(f"  equivalence margin delta = +/-{args.delta}")
    print(f"  95% CI of difference     = [{result['ci95'][0]:+.4f}, {result['ci95'][1]:+.4f}]"
          f"   <-- verdict basis")
    print(f"  TOST p (two one-sided)   = {result['pTost']:.4g}  "
          f"(equivalent iff p < 0.025, the same alpha as the 95% CI)")
    verdict = "EQUIVALENT (95% CI within +/-delta -> model adds nothing beyond the boundary rule)" \
        if result["equivalent"] else "NOT shown equivalent at this margin (95% CI escapes +/-delta)"
    print(f"  verdict                  = {verdict}")
    # Per-seed stability: the mean difference within each seed separately. The CI
    # above averages seeds, so this reveals whether the verdict is seed-stable
    # (consistent sign + small spread) or driven by one lucky/unlucky seed.
    eBySeed = {r["seed"]: r["testMeanDice"] for r in grouped["entropy_guided"]
               if r.get("testMeanDice") is not None}
    bBySeed = {r["seed"]: r["testMeanDice"] for r in grouped["boundary"]
               if r.get("testMeanDice") is not None}
    seedDiffs = [eBySeed[s] - bBySeed[s] for s in sorted(set(eBySeed) & set(bBySeed))]
    if len(seedDiffs) > 1:
        joined = ", ".join(f"{d:+.4f}" for d in seedDiffs)
        print(f"  per-seed mean diff       = [{joined}]  "
              f"(spread {max(seedDiffs) - min(seedDiffs):.4f}; consistent sign = seed-stable)")


def collectDepthRuns(runs):
    """Group runs into depth points: explicit `depth` runs plus the two endpoints
    centerline (d=1.0) and boundary (d=0.0). Returns {depth: [runs]}."""
    depthRuns = defaultdict(list)
    for run in runs:
        if run["strategy"] == "depth" and run["depth"] is not None:
            depthRuns[round(float(run["depth"]), 3)].append(run)
        elif run["strategy"] == "centerline":
            depthRuns[1.0].append(run)
        elif run["strategy"] == "boundary":
            depthRuns[0.0].append(run)
    return depthRuns


def computeDepthCurve(depthRuns):
    """Seed-averaged series along the sorted depths: mean Dice (+ CI half-width),
    per-class Dice, realized depth, and Dice per 1k labelled-foreground pixels."""
    depths = sorted(depthRuns)
    curve = {"depths": depths, "overall": [], "overallHalf": [],
             "perClass": {name: [] for name in CLASS_COLUMNS},
             "realized": [], "perKpx": [], "pixels": []}
    for depth in depths:
        perPatient = seedAveragedPerPatient(depthRuns[depth], column="mean")
        mean, half, _ = meanAndCi(list(perPatient.values()))
        curve["overall"].append(mean)
        curve["overallHalf"].append(half)
        for name in CLASS_COLUMNS:
            classValues = list(seedAveragedPerPatient(depthRuns[depth], column=name).values())
            curve["perClass"][name].append(
                float(np.mean(classValues)) if classValues else float("nan"))
        depthsRealized = [run["realizedDepth"]["overall"] for run in depthRuns[depth]
                          if run["realizedDepth"]]
        curve["realized"].append(
            float(np.mean(depthsRealized)) if depthsRealized else float("nan"))
        # Mean labelled-foreground pixels (the annotation cost) and Dice per 1k of
        # them (the efficiency quantity). The cost is reported too, because strokes
        # are not perfectly budget-matched (centerline carries ~15% fewer px), so
        # the Dice/1k-px optimum can reflect cost as well as placement.
        pixels = [r["labelledFgPixels"] for r in depthRuns[depth] if r["labelledFgPixels"]]
        meanPixels = float(np.mean(pixels)) if pixels else float("nan")
        curve["pixels"].append(meanPixels)
        curve["perKpx"].append(1000.0 * mean / meanPixels if meanPixels else float("nan"))
    return curve


def bootstrapDstarStability(depthRuns, nBoot=1000, rngSeed=0):
    """How often each depth wins the raw-Dice argmax under patient resampling.

    The reported d* is a bare argmax over a few points; this resamples the shared
    patient set with replacement `nBoot` times and records which depth is the
    best each time, giving a stability read on d*. Returns {depth: win-fraction}.
    """
    depths = sorted(depthRuns)
    perDepth = {d: seedAveragedPerPatient(depthRuns[d], column="mean") for d in depths}
    shared = sorted(set.intersection(*[set(perDepth[d]) for d in depths])) if depths else []
    if len(shared) < 2:
        return {}
    matrix = np.array([[perDepth[d][p] for p in shared] for d in depths])  # (nDepth, nPatient)
    rng = np.random.default_rng(rngSeed)
    wins = np.zeros(len(depths))
    for _ in range(nBoot):
        idx = rng.integers(0, len(shared), len(shared))
        wins[int(np.argmax(matrix[:, idx].mean(axis=1)))] += 1
    return {depths[i]: wins[i] / nBoot for i in range(len(depths))}


def printDepthTable(curve, effIdx, rawIdx):
    """Print the depth table and BOTH d* answers (placement vs efficiency)."""
    depths, overall, perKpx, realized, pixels = (
        curve["depths"], curve["overall"], curve["perKpx"], curve["realized"], curve["pixels"])
    perClass = curve["perClass"]
    print("target  realized   FGpx  meanDice  Dice/1kpx   "
          + "  ".join(f"{n:>7}" for n in CLASS_COLUMNS))
    for i, depth in enumerate(depths):
        print(f"{depth:<8.2f}{realized[i]:>8.2f}{pixels[i]:>7.0f}{overall[i]:>10.4f}"
              f"{perKpx[i]:>10.4f}   " + "  ".join(f"{perClass[n][i]:>7.4f}" for n in CLASS_COLUMNS))
    print("\nOptimal target depth d*:")
    print(f"  by raw Dice (placement effect)      d* = {depths[rawIdx]:.2f}  "
          f"(Dice = {overall[rawIdx]:.4f}, realized depth = {realized[rawIdx]:.2f})")
    print(f"  by Dice/1k-px (annotation efficiency) d* = {depths[effIdx]:.2f}  "
          f"(Dice/1k px = {perKpx[effIdx]:.4f}, realized depth = {realized[effIdx]:.2f})")
    print("  NOTE: strokes are not perfectly budget-matched (see the FGpx column;")
    print("        centerline carries ~15% fewer px), so the Dice/1k-px optimum partly")
    print("        rewards spending less annotation. Cite the raw-Dice d* for the pure")
    print("        placement effect; target 0.0 = boundary, 1.0 = centerline ('realized'")
    print("        = measured mean depth, which is compressed from the target).")


def plotDepthLaw(curve, rawDepth, effDepth, resultsDir):
    """Save the placement-depth-law figure (per-class + mean Dice vs depth, both d*)."""
    depths, perClass = curve["depths"], curve["perClass"]
    figure, axis = plt.subplots(figsize=(7.5, 5))
    for name in CLASS_COLUMNS:
        axis.plot(depths, perClass[name], marker="s", linewidth=1.5, alpha=0.7, label=name)
    overall = np.asarray(curve["overall"])
    band = np.nan_to_num(np.asarray(curve["overallHalf"]), nan=0.0)
    axis.fill_between(depths, overall - band, overall + band, color="black", alpha=0.15,
                      label="mean 95% CI")
    axis.plot(depths, overall, marker="o", linewidth=2.5, color="black", label="mean")
    # The y-axis is raw Dice, so the raw-Dice optimum is the primary marker; the
    # efficiency optimum is shown too (dotted) since it can land elsewhere.
    axis.axvline(rawDepth, color="red", linestyle="--", alpha=0.8,
                 label=f"d* = {rawDepth:.2f} (raw Dice)")
    if effDepth != rawDepth:
        axis.axvline(effDepth, color="green", linestyle=":", alpha=0.8,
                     label=f"d* = {effDepth:.2f} (Dice/1k px)")
    axis.set_xlabel("target normalized depth  (0 = boundary, 1 = centerline)")
    axis.set_ylabel("test Dice")
    axis.set_title("Placement-depth law")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figuresDir = Path(resultsDir) / "figures"
    figuresDir.mkdir(parents=True, exist_ok=True)
    outPath = figuresDir / "depth_law.png"
    figure.savefig(outPath, dpi=200)
    plt.close(figure)
    print(f"\nWrote {outPath}")


def commandDepth(args):
    runs = loadFilteredRuns(args)
    # The depth law must hold every other knob fixed, else "depth vs Dice" mixes
    # in budget/noise/augment effects.
    ensureSingle(runs, "budget", "--budget")
    ensureSingle(runs, "noiseSeverity", "--noise")
    ensureSingle(runs, "augment", "a single-augment --resultsDir")
    depthRuns = collectDepthRuns(runs)
    if not depthRuns:
        print("No depth / centerline / boundary runs found for the depth law.")
        return

    curve = computeDepthCurve(depthRuns)
    # Report d* both ways: by raw Dice (the pure placement effect) and by
    # Dice/1k-px (efficiency, but confounded by the imperfect budget match).
    if not np.any(np.isfinite(curve["perKpx"])):
        print("No depth has a finite Dice/1k-px (no labelled foreground pixels?); "
              "cannot select d*.")
        return
    effIdx = int(np.nanargmax(curve["perKpx"]))
    rawIdx = int(np.nanargmax(curve["overall"]))
    printDepthTable(curve, effIdx, rawIdx)
    # Stability of the raw-Dice d* under patient resampling (it is a bare argmax
    # over a few points, so report how often it stays the winner).
    stability = bootstrapDstarStability(depthRuns)
    if stability:
        rawDepth = curve["depths"][rawIdx]
        ranked = sorted(stability.items(), key=lambda kv: -kv[1])
        runner = next((f"{d:.2f} at {f:.0%}" for d, f in ranked if d != rawDepth), "n/a")
        print(f"  bootstrap stability: raw-Dice d*={rawDepth:.2f} wins "
              f"{stability[rawDepth]:.0%} of 1000 patient resamples (runner-up {runner})")
    plotDepthLaw(curve, curve["depths"][rawIdx], curve["depths"][effIdx], args.resultsDir)


def halfThicknessByClass(dataDir, split="train"):
    """Median half-thickness (px) per class = median over slices of the largest
    component's max EDT. This is exactly the `maxDistance` the placement divides by
    to normalize depth, so `absolute offset px = realized normalized depth x this`.
    """
    import h5py
    from scipy.ndimage import distance_transform_edt
    from smartscribble.scribbles import largestComponent

    files = sorted(glob.glob(str(Path(dataDir) / split / "*.h5")))
    if not files:
        raise SystemExit(f"No .h5 files under {Path(dataDir) / split} "
                         f"(needed to convert depth to px; pass --dataDir).")
    perClass = {name: [] for name in CLASS_COLUMNS}
    for path in files:
        with h5py.File(path, "r") as handle:
            label = handle["label"][:]
        for sliceLabel in label:
            for name, classId in CLASS_IDS.items():
                mask = sliceLabel == classId
                if mask.sum() < 10:
                    continue
                maxEdt = float(distance_transform_edt(largestComponent(mask)).max())
                if maxEdt >= 1.0:
                    perClass[name].append(maxEdt)
    return {name: float(np.median(values)) if values else float("nan")
            for name, values in perClass.items()}


def computeOffsetCurve(depthRuns, halfThickness):
    """Per class: Dice, realized normalized depth and ABSOLUTE px offset
    (= realized depth x the class half-thickness) along the sorted depth points."""
    depths = sorted(depthRuns)
    curve = {name: {"dice": [], "realized": [], "offset": []} for name in CLASS_COLUMNS}
    for depth in depths:
        runs = depthRuns[depth]
        for name in CLASS_COLUMNS:
            diceValues = list(seedAveragedPerPatient(runs, column=name).values())
            realized = [run["realizedDepth"][name] for run in runs
                        if run.get("realizedDepth") and name in run["realizedDepth"]]
            meanRealized = float(np.mean(realized)) if realized else float("nan")
            curve[name]["dice"].append(float(np.mean(diceValues)) if diceValues else float("nan"))
            curve[name]["realized"].append(meanRealized)
            curve[name]["offset"].append(meanRealized * halfThickness[name])
    return depths, curve


def printOffsetTable(depths, curve, halfThickness):
    """Per-class offset table + the constant-k vs constant-fraction verdict."""
    peakOffset, peakDepth = {}, {}
    for name in CLASS_COLUMNS:
        dice = curve[name]["dice"]
        idx = int(np.nanargmax(dice))
        peakOffset[name] = curve[name]["offset"][idx]
        peakDepth[name] = depths[idx]
        print(f"\n=== {name}  (half-thickness {halfThickness[name]:.1f} px) ===")
        print(f"{'target d':>8}{'realized':>9}{'offset px':>10}{'Dice':>8}")
        for i, depth in enumerate(depths):
            print(f"{depth:>8.2f}{curve[name]['realized'][i]:>9.2f}"
                  f"{curve[name]['offset'][i]:>10.2f}{dice[i]:>8.3f}")
        print(f"  peak Dice {dice[idx]:.3f} at target d={peakDepth[name]:.2f} "
              f"-> absolute offset = {peakOffset[name]:.2f} px")

    offsets = np.array([peakOffset[n] for n in CLASS_COLUMNS])
    fractions = offsets / np.array([halfThickness[n] for n in CLASS_COLUMNS])
    spreadRatio = (offsets.max() - offsets.min()) / offsets.mean()
    print("\nDo the per-structure Dice peaks collapse to ONE pixel offset?")
    print(f"  peak px offsets   : " + ", ".join(f"{n}={peakOffset[n]:.2f}" for n in CLASS_COLUMNS)
          + f"   (spread/mean = {spreadRatio:.2f})")
    print(f"  peak depth (= px/half-thick): "
          + ", ".join(f"{n}={fractions[i]:.2f}" for i, n in enumerate(CLASS_COLUMNS)))
    if spreadRatio < 0.35:
        print("  VERDICT: peaks COLLAPSE -> a constant ~k-px inward offset fits "
              "(absolute-offset rule supported).")
    else:
        print("  VERDICT: peaks SCALE with thickness (px offsets differ ~2x while the "
              "fractional depth stays ~constant)\n           -> a constant-px offset is "
              "NOT supported; a constant FRACTIONAL depth is the better invariant.")
    print("  NOTE: the depth runs sample fixed *fractions* (0,.3,.5,.7,1), so the px "
          "axis is coarse;\n        a decisive constant-k test needs fixed-px placement runs "
          "(a `fixed_offset_k` strategy).")


def plotOffsetLaw(depths, curve, halfThickness, resultsDir):
    """Dice vs ABSOLUTE px offset, one line per structure (the Test-A figure)."""
    figure, axis = plt.subplots(figsize=(7.5, 5))
    for name in CLASS_COLUMNS:
        offset, dice = curve[name]["offset"], curve[name]["dice"]
        axis.plot(offset, dice, marker="o", linewidth=2,
                  label=f"{name} (half-thick {halfThickness[name]:.1f} px)")
        idx = int(np.nanargmax(dice))
        axis.scatter([offset[idx]], [dice[idx]], s=120, facecolors="none",
                     edgecolors="black", zorder=5)
    axis.set_xlabel("absolute inward offset from boundary  (px) = realized depth x half-thickness")
    axis.set_ylabel("test Dice")
    axis.set_title("Test A: Dice vs absolute offset (circles = per-structure peak)")
    axis.grid(axis="both", linestyle=":", alpha=0.5)
    axis.legend()
    figure.tight_layout()
    figuresDir = Path(resultsDir) / "figures"
    figuresDir.mkdir(parents=True, exist_ok=True)
    outPath = figuresDir / "offset_law.png"
    figure.savefig(outPath, dpi=200)
    plt.close(figure)
    print(f"\nWrote {outPath}")


def commandOffset(args):
    """Test A: recast the depth law as Dice vs ABSOLUTE px offset per structure, to
    see if the per-structure optima collapse to one pixel offset (constant-k rule)
    or scale with thickness (constant fractional depth)."""
    runs = loadFilteredRuns(args)
    ensureSingle(runs, "budget", "--budget")
    ensureSingle(runs, "noiseSeverity", "--noise")
    ensureSingle(runs, "augment", "a single-augment --resultsDir")
    depthRuns = collectDepthRuns(runs)
    if not depthRuns:
        print("No depth / centerline / boundary runs found for the offset analysis.")
        return
    halfThickness = halfThicknessByClass(args.dataDir, args.trainSplit)
    depths, curve = computeOffsetCurve(depthRuns, halfThickness)
    printOffsetTable(depths, curve, halfThickness)
    plotOffsetLaw(depths, curve, halfThickness, args.resultsDir)


def commandBoundary(args):
    """Boundary overlap per strategy: the 'entropy ≈ boundary' check.

    Reports the mean fraction of each strategy's scribble pixels that land on the
    class boundary band. The claim only holds if entropy_guided ≈ boundary ≫
    centerline, so the baselines are printed alongside.
    """
    runs = loadFilteredRuns(args)
    grouped = groupByCondition(runs)
    print(f"dataset = {runs[0]['dataset']}   (boundary overlap = % of scribble pixels on the boundary)")
    print(f"{'condition':<32}{'overall':>9}{'RV':>8}{'MYO':>8}{'LV':>8}")
    print("-" * 65)
    for label in sorted(grouped):
        overlaps = [run["boundaryOverlap"] for run in grouped[label] if run["boundaryOverlap"]]
        if not overlaps:
            continue
        mean = {key: float(np.mean([o[key] for o in overlaps]))
                for key in ("overall", "RV", "MYO", "LV")}
        print(f"{label:<32}{mean['overall']:>8.0%}{mean['RV']:>8.0%}{mean['MYO']:>8.0%}{mean['LV']:>8.0%}")


def meanDiceOfRuns(runs):
    """Seed-averaged mean test Dice over a set of runs."""
    values = list(seedAveragedPerPatient(runs).values())
    return float(np.mean(values)) if values else float("nan")


def saveFigure(figure, args, name):
    figuresDir = Path(args.resultsDir) / "figures"
    figuresDir.mkdir(parents=True, exist_ok=True)
    outPath = figuresDir / name
    figure.savefig(outPath, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"\nWrote {outPath}")


def commandBudget(args):
    """Budget–efficiency curve: Dice vs annotation budget per strategy (E2)."""
    runs = [r for r in loadFilteredRuns(args) if r["budget"] is not None]
    ensureSingle(runs, "noiseSeverity", "--noise")   # budget is the swept axis
    ensureSingle(runs, "augment", "a single-augment --resultsDir")
    # entropy_guided also carries rounds/topFraction; refuse to silently pool two
    # different entropy_guided settings into one point of the curve.
    entropyRuns = [run for run in runs if run["strategy"] == "entropy_guided"]
    ensureSingle(entropyRuns, "rounds", "a single-rounds --resultsDir")
    ensureSingle(entropyRuns, "topFraction", "a single-topFraction --resultsDir")
    byStrategyBudget = defaultdict(list)
    for run in runs:
        byStrategyBudget[(run["strategy"], run["budget"])].append(run)
    # Only strategies actually swept over budget (>1 value); a strategy present at
    # a single budget (e.g. depth/centerline/random at b25) is not a budget curve.
    budgetsOf = lambda s: {b for (st, b) in byStrategyBudget if st == s}
    strategies = sorted({s for s in {k[0] for k in byStrategyBudget} if len(budgetsOf(s)) > 1})

    figure, axis = plt.subplots(figsize=(7.5, 5))
    print(f"{'strategy':<16}{'budget':>7}{'meanDice':>11}{'Dice/1k px':>12}")
    print("-" * 46)
    for strategy in strategies:
        budgets = sorted({b for (s, b) in byStrategyBudget if s == strategy})
        xs, ys = [], []
        for budget in budgets:
            runsHere = byStrategyBudget[(strategy, budget)]
            dice = meanDiceOfRuns(runsHere)
            pixels = np.mean([r["labelledFgPixels"] for r in runsHere if r["labelledFgPixels"]])
            perKpx = 1000.0 * dice / pixels if pixels else float("nan")
            xs.append(budget); ys.append(dice)
            print(f"{strategy:<16}{budget:>7}{dice:>11.4f}{perKpx:>12.4f}")
        axis.plot(xs, ys, marker="o", linewidth=2, label=strategy)
    axis.set_xlabel("annotation budget (stroke length, px)")
    axis.set_ylabel("test Dice")
    axis.set_title("Budget–efficiency curve")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend()
    saveFigure(figure, args, "budget_curve.png")


def commandNoise(args):
    """Annotator-noise robustness curve: Dice vs severity per strategy (E4)."""
    runs = loadFilteredRuns(args)
    ensureSingle(runs, "budget", "--budget")          # noise is the swept axis
    ensureSingle(runs, "augment", "a single-augment --resultsDir")
    # As in the budget curve, do not pool entropy_guided runs that differ in
    # rounds/topFraction into one point of the curve.
    entropyRuns = [run for run in runs if run["strategy"] == "entropy_guided"]
    ensureSingle(entropyRuns, "rounds", "a single-rounds --resultsDir")
    ensureSingle(entropyRuns, "topFraction", "a single-topFraction --resultsDir")
    byStrategySeverity = defaultdict(list)
    for run in runs:
        byStrategySeverity[(run["strategy"], run["noiseSeverity"])].append(run)
    # Only strategies actually swept over noise (>1 value); a strategy present at a
    # single severity (e.g. depth/centerline/random at noise 0) is not a noise curve.
    sevsOf = lambda s: {sv for (st, sv) in byStrategySeverity if st == s}
    strategies = sorted({s for s in {k[0] for k in byStrategySeverity} if len(sevsOf(s)) > 1})

    figure, axis = plt.subplots(figsize=(7.5, 5))
    print(f"{'strategy':<16}{'severity':>9}{'meanDice':>11}")
    print("-" * 36)
    for strategy in strategies:
        severities = sorted({s for (st, s) in byStrategySeverity if st == strategy})
        xs, ys = [], []
        for severity in severities:
            dice = meanDiceOfRuns(byStrategySeverity[(strategy, severity)])
            xs.append(severity); ys.append(dice)
            print(f"{strategy:<16}{severity:>9.2f}{dice:>11.4f}")
        axis.plot(xs, ys, marker="o", linewidth=2, label=strategy)
    axis.set_xlabel("annotator noise severity")
    axis.set_ylabel("test Dice")
    axis.set_title("Noise-robustness curve")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    axis.legend()
    saveFigure(figure, args, "noise_curve.png")


def commandBoxplot(args):
    """Placement box plot: per-patient Dice distribution per strategy (E1)."""
    runs = loadFilteredRuns(args)
    grouped = groupByCondition(runs)
    labels = sorted(grouped)
    data = [list(seedAveragedPerPatient(grouped[label]).values()) for label in labels]

    figure, axis = plt.subplots(figsize=(max(7.0, 1.4 * len(labels)), 5))
    # Set tick labels separately (not via the boxplot kwarg) so this works on every
    # matplotlib version -- the kwarg was renamed labels -> tick_labels in 3.9.
    axis.boxplot(data, showmeans=True)
    axis.set_xticks(range(1, len(labels) + 1))
    axis.set_xticklabels(labels)
    axis.set_ylabel("per-patient test Dice")
    axis.set_title("Placement comparison")
    axis.grid(axis="y", linestyle=":", alpha=0.5)
    plt.setp(axis.get_xticklabels(), rotation=30, ha="right")
    saveFigure(figure, args, "placement_box.png")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--resultsDir", type=Path, default=Path("results"))
    common.add_argument("--dataset", type=str, default=None,
                        help="Restrict to one dataset, e.g. acdc | mscmr "
                             "(required if the results folder mixes datasets).")
    common.add_argument("--budget", type=int, default=None,
                        help="Restrict to runs with this stroke budget.")
    common.add_argument("--noise", type=float, default=None,
                        help="Restrict to runs with this noise severity.")

    # NOTE: the shared options live on the *subparsers* only, not the top-level
    # parser. Attaching them to both makes the subparser default silently clobber
    # a value passed before the subcommand (so `analyze --resultsDir X summary`
    # would be ignored). Pass shared flags after the subcommand: `analyze summary
    # --resultsDir X`.
    parser = argparse.ArgumentParser(description="Analyse finished runs.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("summary", parents=[common]).set_defaults(func=commandSummary)

    equivalence = sub.add_parser("equivalence", parents=[common])
    equivalence.add_argument("--delta", type=float, default=0.01)
    equivalence.set_defaults(func=commandEquivalence)

    sub.add_parser("depth", parents=[common]).set_defaults(func=commandDepth)

    offset = sub.add_parser("offset", parents=[common])
    offset.add_argument("--dataDir", type=Path, default=Path("data/h5"),
                        help="Dataset dir (its <split>/*.h5 give the per-class half-thickness).")
    offset.add_argument("--trainSplit", type=str, default="train",
                        help="Split used to measure half-thickness (where scribbles are placed).")
    offset.set_defaults(func=commandOffset)

    sub.add_parser("boundary", parents=[common]).set_defaults(func=commandBoundary)
    sub.add_parser("budget", parents=[common]).set_defaults(func=commandBudget)
    sub.add_parser("noise", parents=[common]).set_defaults(func=commandNoise)
    sub.add_parser("boxplot", parents=[common]).set_defaults(func=commandBoxplot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
