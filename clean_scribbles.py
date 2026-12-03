"""Reset the on-disk `scribble` field of every .h5 to the IGNORE sentinel (255).

The training pipeline generates scribbles in memory and ignores the on-disk
`scribble` array, so this just clears any values left in it. `image` and `label`
are not touched.

Usage:
    python clean_scribbles.py --dataDir data/h5
    python clean_scribbles.py --dataDir data/h5_mscmr
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from smartscribble.constants import IGNORE_INDEX


def main():
    parser = argparse.ArgumentParser(description="Reset h5 scribble fields to IGNORE.")
    parser.add_argument("--dataDir", type=Path, required=True)
    args = parser.parse_args()

    total, cleaned = 0, 0
    for split in ("train", "val", "test"):
        splitDir = args.dataDir / split
        if not splitDir.exists():
            continue
        for path in sorted(splitDir.glob("*.h5")):
            total += 1
            with h5py.File(path, "r+") as handle:
                if "scribble" not in handle:
                    continue
                scribble = handle["scribble"]
                if int((scribble[:] != IGNORE_INDEX).sum()) > 0:
                    scribble[...] = np.full(scribble.shape, IGNORE_INDEX, dtype=scribble.dtype)
                    cleaned += 1
    print(f"{args.dataDir}: reset {cleaned}/{total} files to IGNORE ({IGNORE_INDEX}).")


if __name__ == "__main__":
    main()
