"""Evaluate a saved checkpoint on a test set.

    python evaluate.py --checkpoint results/<run>/best.pth
"""

import argparse
import json
import math
from pathlib import Path

import torch

from smartscribble.config import loadConfig
from smartscribble.evaluation import evaluateTestSet, nanToNone, writePerPatientCsv
from smartscribble.metrics import HAS_MEDPY
from smartscribble.model import buildModel

DEFAULT_CONFIG = Path("configs/acdc.yaml")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a test set.")
    parser.add_argument("--config", type=Path, default=None,
                        help="Config (defaults to the run's saved config_used.yaml, "
                             "else configs/acdc.yaml).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataDir", type=Path, default=None,
                        help="Dataset root (defaults to dataDir in the config).")
    parser.add_argument("--outDir", type=Path, default=None,
                        help="Where to write the metrics (defaults next to the checkpoint).")
    args = parser.parse_args()

    savedConfig = args.checkpoint.parent / "config_used.yaml"
    configPath = args.config or (savedConfig if savedConfig.exists() else DEFAULT_CONFIG)
    print(f"Using config: {configPath}")
    cfg = loadConfig(configPath)
    dataDir = args.dataDir or Path(cfg["dataDir"])
    testPaths = sorted((dataDir / "test").glob("*.h5"))
    if not testPaths:
        raise FileNotFoundError(f"No test .h5 files in {dataDir / 'test'}")

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    model = buildModel(cfg, device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))

    print(f"Evaluating {args.checkpoint}  (HD95 enabled: {HAS_MEDPY})")
    result = evaluateTestSet(model, testPaths, device, numClasses=cfg["numClasses"])

    print("\n=== summary ===")
    for name, stats in result["summary"].items():
        line = f"  {name:<5} dice={stats['diceMean']:.4f} +/- {stats['diceStd']:.4f}"
        if "hd95Mean" in stats and not math.isnan(stats["hd95Mean"]):
            line += f"   HD95={stats['hd95Mean']:.2f} +/- {stats['hd95Std']:.2f} mm"
        print(line)

    outDir = args.outDir or args.checkpoint.parent
    outDir.mkdir(parents=True, exist_ok=True)
    with open(outDir / "test_metrics.json", "w") as handle:
        json.dump(nanToNone(result), handle, indent=2, allow_nan=False)
    writePerPatientCsv(result, outDir / "test_per_patient.csv")
    print(f"\nWritten metrics to {outDir}")


if __name__ == "__main__":
    main()
