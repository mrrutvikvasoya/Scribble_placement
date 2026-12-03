"""Single-model training: one U-Net trained on a fixed scribble store."""

import os
import random

import numpy as np
import torch
import torch.optim as optim

from smartscribble.data import makeLoader
from smartscribble.losses import scribbleLoss
from smartscribble.metrics import meanDice
from smartscribble.model import buildModel


def setSeed(seed):
    """Seed every RNG and pin the deterministic flags we can afford.

    We deliberately do NOT call `torch.use_deterministic_algorithms(True)`: in
    recent torch it reroutes the decoder's bilinear `nn.Upsample` through a
    float64 decomposition that needs several GB extra and OOMs an 8 GB card. The
    cuDNN flags below already pin the convolutions; the one op left without a
    deterministic CUDA kernel is bilinear-upsample backward, so runs are
    reproducible at the seed level but not guaranteed bitwise (the 3-seed design
    absorbs that). The cuDNN flags and CUBLAS workspace only matter on GPU and
    cost nothing on CPU.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def trainModel(cfg, trainPaths, valPaths, trainCache, valCache, scribbleStore, device,
               epochs, seed, roundIdx=0):
    """Train one U-Net from scratch; keep the best (val-Dice) weights."""
    training = cfg["training"]
    model = buildModel(cfg, device)
    loader = makeLoader(
        trainPaths, trainCache, scribbleStore,
        batchSize=training["batchSize"], scribbledOnly=True, shuffle=True,
        augment=training.get("augment", True),
        numWorkers=training.get("numWorkers", 0), seed=seed,
    )
    optimizer = optim.Adam(model.parameters(), lr=training["learningRate"])
    patience = training.get("earlyStopPatience", 20)

    bestDice = float("-inf")
    bestState = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    epochsNoImprove = 0
    history = []   # per-epoch {round, epoch, loss, valDice} for the training-curve figure

    for epoch in range(1, epochs + 1):
        loader.dataset.setEpoch(epoch)   # fresh, reproducible augmentation each epoch
        model.train()
        runningLoss, batches = 0.0, 0
        for image, _, scribble in loader:
            image = image.to(device, non_blocking=True)
            scribble = scribble.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(image)
            loss = scribbleLoss(logits, scribble, numClasses=cfg["numClasses"])
            loss.backward()
            optimizer.step()
            runningLoss += float(loss.item())
            batches += 1

        valScores = meanDice(model, valPaths, device, numClasses=cfg["numClasses"],
                             volumeCache=valCache)
        valDice = valScores["Mean"]
        avgLoss = runningLoss / max(batches, 1)
        history.append({"round": roundIdx, "epoch": epoch, "loss": avgLoss, "valDice": valDice})
        if valDice > bestDice:
            bestDice = valDice
            bestState = {key: value.detach().cpu().clone()
                         for key, value in model.state_dict().items()}
            epochsNoImprove = 0
        else:
            epochsNoImprove += 1

        if epoch == 1 or epoch % 10 == 0 or epochsNoImprove >= patience:
            print(f"  [round {roundIdx}] epoch {epoch:3d}/{epochs}  loss={avgLoss:.4f}  "
                  f"valDice={valDice:.4f}  best={bestDice:.4f}")
        if epochsNoImprove >= patience:
            print(f"  early stop at epoch {epoch}")
            break

    model.load_state_dict(bestState)
    return model, bestDice, history
