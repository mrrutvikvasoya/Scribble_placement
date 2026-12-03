# SmartScribble

A study of **where** training scribbles should be drawn in weakly supervised cardiac MRI
segmentation.

> **Accepted at BVM 2027** — *It's Where, Not How Much: Evaluation of Scribble Placement
> over Annotation Budget in Weakly-Supervised Cardiac Segmentation.*
> Rutvik Vasoya and Tatyana Ivanovska, Ostbayerische Technische Hochschule Amberg-Weiden.

Scribble supervision replaces dense masks with a few short strokes per structure. Most
work improves the training method and treats the strokes as a fixed input. We instead hold
the network, the loss and the annotation budget constant, and vary only the position of
each stroke.

![Scribble placement strategies on one ACDC training slice](docs/scribble-strategies.png)

*One ACDC training slice at a budget of 25 pixels per stroke: the ground-truth mask, then
the strokes each placement strategy draws. Nothing else about the pipeline changes between
panels.*

## The idea

A stroke's position is one number, the normalized depth `d = D(p) / max_q D(q)`, where `D`
is the Euclidean distance transform of the structure. `d = 0` is the boundary and `d = 1`
the medial axis, so boundary tracing and centerline tracing become the two ends of one
scale instead of two separate methods.

| Strategy | Stroke position |
|---|---|
| `boundary` | `d = 0`, along the outline |
| `depth` | a chosen `d`, e.g. `--depth 0.5` |
| `centerline` | `d = 1`, along the medial axis |
| `random` | a new `d ~ U[0,1]` for every stroke |
| `entropy_guided` | where the network's predictive entropy is highest |

## Headline result

ACDC, 25 pixels per stroke, mean Dice over RV, MYO and LV and over 50 test patients,
averaged across three random seeds.

| Strategy | Mean Dice | HD95 (mm) |
|---|---|---|
| boundary (`d = 0`) | 0.684 | 22.2 |
| depth `d = 0.5` | 0.821 | 9.4 |
| centerline (`d = 1`) | 0.795 | 10.2 |
| random depth | 0.845 | 8.6 |
| **entropy-guided** | **0.878** | **7.1** |

Moving a stroke from the boundary to half depth raises Dice by 0.137 without annotating a
single extra pixel. No fixed depth is best — a new random depth per stroke beats all of
them, and entropy-guided placement beats random. With five pixels per stroke it already
outperforms a forty-pixel boundary stroke.

Full results, the budget and noise sweeps, and the stroke-geometry analysis are in the
paper.

## Setup

ACDC, 150 patients split 80 / 20 / 50 by patient. Four-stage 2D U-Net trained on scribbles
alone with partial cross-entropy plus foreground soft Dice. 21 conditions × 3 seeds = 63
runs.

## Installation

```bash
git clone https://github.com/mrrutvikvasoya/Scribble_placement.git
cd Scribble_placement
pip install -r requirements.txt
```

ACDC is not redistributed here. Download it from the
[challenge site](https://www.creatis.insa-lyon.fr/Challenge/acdc/) and build the cache:

```bash
python preprocess.py --trainDir <ACDC>/training --testDir <ACDC>/testing --outDir data/h5
```

## Running

```bash
python train.py --strategy depth --depth 0.5 --budget 25 --seed 0
python train.py --strategy entropy_guided --budget 25 --rounds 3 --topFraction 0.30 --seed 0
```

The finished metrics for all 63 runs of the paper are in `results-metrics/`. Every number
above is recomputed from them:

```bash
python analyze.py summary --resultsDir results-metrics
```

## Contents

```
SmartScribble/       library (placement, losses, U-Net, entropy, training, evaluation)
train.py             run one condition
preprocess.py        NIfTI to HDF5
analyze.py           tables, figures and statistical tests
evaluate.py visualize.py inspect_scribbles.py clean_scribbles.py
configs/             run defaults
results-metrics/     metrics for all 63 runs
docs/                figures used in this file
```

Model checkpoints are not included — each is about 120 MB, above GitHub's file limit. The
metrics, per-patient scores and training histories are, so every result is verifiable.

## Citation

```bibtex
@inproceedings{vasoya2027scribble,
  title     = {It's Where, Not How Much: Evaluation of Scribble Placement over
               Annotation Budget in Weakly-Supervised Cardiac Segmentation},
  author    = {Vasoya, Rutvik and Ivanovska, Tatyana},
  booktitle = {Bildverarbeitung f{\"u}r die Medizin (BVM)},
  year      = {2027}
}
```

## License

MIT — see [LICENSE](LICENSE). The ACDC dataset keeps its own license and is not
redistributed here.
