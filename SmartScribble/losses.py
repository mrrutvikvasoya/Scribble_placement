"""Scribble-supervised loss terms.

Both losses are evaluated on labelled pixels only: a scribble value of
IGNORE_INDEX marks an unannotated pixel that contributes nothing to the loss.
"""

import torch
import torch.nn.functional as F

from smartscribble.constants import IGNORE_INDEX


def partialCrossEntropy(logits, scribble):
    """Cross-entropy over annotated pixels only (scribble != IGNORE_INDEX)."""
    isLabelled = scribble != IGNORE_INDEX
    if not bool(isLabelled.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits, scribble, ignore_index=IGNORE_INDEX, reduction="mean",
    )


def maskedDiceLoss(logits, scribble, numClasses=4, smooth=1e-6):
    """Foreground Dice (classes 1..C-1) measured on annotated pixels only."""
    probs = F.softmax(logits, dim=1)
    isLabelled = scribble != IGNORE_INDEX

    perClassDice = []
    for classId in range(1, numClasses):
        target = (scribble == classId).float()[isLabelled]
        if float(target.sum()) == 0.0:
            continue
        pred = probs[:, classId][isLabelled]
        intersection = (pred * target).sum()
        denominator = pred.sum() + target.sum()
        perClassDice.append((2 * intersection + smooth) / (denominator + smooth))

    if not perClassDice:
        return logits.sum() * 0.0
    return 1.0 - torch.stack(perClassDice).mean()


def scribbleLoss(logits, scribble, numClasses=4):
    """The full training objective: partial cross-entropy + masked Dice."""
    return (partialCrossEntropy(logits, scribble)
            + maskedDiceLoss(logits, scribble, numClasses=numClasses))
