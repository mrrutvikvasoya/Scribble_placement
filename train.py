"""Run one placement experiment.

    python train.py --strategy centerline --seed 0
    python train.py --strategy depth --depth 0.30 --seed 0
    python train.py --strategy entropy_guided --seed 0
    python train.py --strategy centerline --seed 0 \
        --dataDir data/h5_mscmr --dataset mscmr
"""

import argparse
from pathlib import Path

from smartscribble.config import loadConfig
from smartscribble.experiment import runExperiment

DEFAULT_CONFIG = Path("configs/acdc.yaml")


def main():
    parser = argparse.ArgumentParser(description="Run one placement experiment.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--strategy", required=True,
                        choices=["centerline", "boundary", "depth", "random", "entropy_guided"])
    parser.add_argument("--depth", type=float, default=0.5,
                        help="Target depth for --strategy depth (0=boundary, 1=centerline).")
    parser.add_argument("--budget", type=int, default=None,
                        help="Override placement.budget (max stroke length, px).")
    parser.add_argument("--noise", type=float, default=None,
                        help="Override noise.severity in [0, 1].")
    parser.add_argument("--topFraction", type=float, default=None,
                        help="Override placement.topFraction (entropy_guided).")
    parser.add_argument("--rounds", type=int, default=None,
                        help="Override loop.rounds (entropy_guided).")
    parser.add_argument("--tag", type=str, default=None,
                        help="Extra suffix appended to the run-folder name.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dataDir", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default=None, help="Tag used in the run name.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batchSize", type=int, default=None)
    parser.add_argument("--numWorkers", type=int, default=None)
    parser.add_argument("--maxTrain", type=int, default=None)
    parser.add_argument("--maxVal", type=int, default=None)
    parser.add_argument("--maxTest", type=int, default=None)
    args = parser.parse_args()

    cfg = loadConfig(args.config)
    if args.dataDir is not None:
        cfg["dataDir"] = str(args.dataDir)
    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.device is not None:
        cfg["training"]["device"] = args.device
    if args.numWorkers is not None:
        cfg["training"]["numWorkers"] = args.numWorkers
    if args.batchSize is not None:
        cfg["training"]["batchSize"] = args.batchSize
    if args.budget is not None:
        cfg["placement"]["budget"] = args.budget
    if args.noise is not None:
        cfg["noise"]["severity"] = args.noise
    if args.topFraction is not None:
        cfg["placement"]["topFraction"] = args.topFraction
    if args.rounds is not None:
        cfg["loop"]["rounds"] = args.rounds

    seed = args.seed if args.seed is not None else cfg["seed"]
    epochs = args.epochs if args.epochs is not None else cfg["training"]["epochs"]
    cfg["seed"] = seed                   # record the effective seed in config_used.yaml
    cfg["training"]["epochs"] = epochs   # and the effective epochs

    errors = validateRanges(args, cfg, epochs)
    if errors:
        parser.error("; ".join(errors))

    runExperiment(cfg, args.strategy, args.depth, seed,
                  args.maxTrain, args.maxVal, args.maxTest, epochs, tag=args.tag)


def validateRanges(args, cfg, epochs):
    """Return a list of human-readable range errors for the effective settings.

    Validates the effective values (CLI override or config), so a bad value
    fails the same way whether it came from a flag or the YAML.
    """
    errors = []
    if not (0.0 <= args.depth <= 1.0):
        errors.append(f"--depth must be in [0, 1], got {args.depth}")
    budget = cfg["placement"]["budget"]
    if not (isinstance(budget, int) and budget >= 1):
        errors.append(f"budget must be an integer >= 1, got {budget}")
    severity = cfg["noise"]["severity"]
    if not (0.0 <= severity <= 1.0):
        errors.append(f"noise severity must be in [0, 1], got {severity}")
    topFraction = cfg["placement"]["topFraction"]
    if not (0.0 < topFraction <= 1.0):
        errors.append(f"topFraction must be in (0, 1], got {topFraction}")
    rounds = cfg["loop"]["rounds"]
    if not (isinstance(rounds, int) and rounds >= 1):
        errors.append(f"rounds must be an integer >= 1, got {rounds}")
    if epochs < 1:
        errors.append(f"epochs must be >= 1, got {epochs}")
    for name in ("maxTrain", "maxVal", "maxTest"):
        value = getattr(args, name)
        if value is not None and value < 1:
            errors.append(f"--{name} must be >= 1, got {value}")
    return errors


if __name__ == "__main__":
    main()
