"""Build simulated scribbles from the ground-truth masks.

One short connected stroke per foreground class. Geometric placement uses a
single knob, the normalized boundary depth `depth` in [0, 1]:

    depth = 0.0  ->  stroke hugs the class boundary    ("boundary")
    depth = 1.0  ->  stroke runs along the medial axis ("centerline")

centerline and boundary are just the two ends of this dial; anything in between
works too. entropyGuidedStroke instead starts the stroke at the model's most
uncertain interior pixel.

This is a simulation: for each class we take its GT mask, draw a stroke inside
it, and label the stroke from the GT. So the GT both bounds where a stroke can go
and gives it its label, the same way for every strategy, so only the placement
location differs between them. The model itself is trained on the sparse
scribbles alone and never sees the dense mask (see losses.py).

Output (uint8, shape (H, W)):
    0, 1, 2, 3      pixel labelled with that class
    IGNORE_INDEX    pixel left unannotated
"""

from pathlib import Path

import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    label as connectedComponents,
)
from skimage.morphology import skeletonize

from smartscribble.constants import FOREGROUND_CLASSES, IGNORE_INDEX

MIN_STROKE_PIXELS = 5      # below this a class is too small for a normal stroke
DEFAULT_BUDGET = 25        # default max stroke length (pixels)
MOMENTUM = 0.5             # how strongly a walk keeps its heading (smooth, not zig-zag)

EIGHT_NEIGHBOURS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    if not (dy == 0 and dx == 0)]


# ---------------------------------------------------------------------------
# Deterministic per-(patient, slice, class) seeding so that the three training
# seeds train on genuinely different stroke realisations.
# ---------------------------------------------------------------------------

def stringToInt(text):
    """PYTHONHASHSEED-independent hash of a string into a uint32."""
    value = 2_166_136_261
    for character in text:
        value = ((value ^ ord(character)) * 16_777_619) & 0xFFFF_FFFF
    return value


def mixSeeds(*integers):
    """Fold any number of ints into a single uint32 seed."""
    mixed = 0
    for item in integers:
        mixed = ((mixed * 1_000_003) + int(item)) & 0xFFFF_FFFF
    return mixed


# ---------------------------------------------------------------------------
# Low-level geometry helpers.
# ---------------------------------------------------------------------------

def largestComponent(mask):
    """The largest 8-connected component of a boolean mask (empty if none)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    components, count = connectedComponents(mask, structure=np.ones((3, 3), np.uint8))
    if count <= 1:
        return mask
    sizes = [int((components == comp).sum()) for comp in range(1, count + 1)]
    best = int(np.argmax(sizes)) + 1
    return components == best


def componentContaining(mask, point):
    """The 8-connected component of `mask` that contains `point`.

    Used to grow an entropy stroke from the *global* highest-entropy pixel even
    when that pixel sits in a small high-entropy blob (so it is never discarded
    in favour of a larger but lower-peak component).
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask[point]:
        return np.zeros_like(mask)
    components, _ = connectedComponents(mask, structure=np.ones((3, 3), np.uint8))
    return components == components[point]


def erodeSafe(mask, iterations):
    """Erode up to `iterations` times, stopping before the mask gets too small."""
    result = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        candidate = binary_erosion(result)
        if int(candidate.sum()) < MIN_STROKE_PIXELS:
            break
        result = candidate
    return result


def isClosedLoop(mask):
    """True if a thin mask is a closed loop (no endpoint pixels with a single neighbour)."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return False
    pointSet = set(zip(*np.where(mask)))
    for y, x in pointSet:
        degree = sum(((y + dy, x + dx) in pointSet) for dy, dx in EIGHT_NEIGHBOURS)
        if degree <= 1:
            return False
    return True


def walkArc(supportMask, maxLength, weightMap=None, rngSeed=0, anchor=None, momentum=MOMENTUM):
    """Walk a single 8-connected stroke of <= `maxLength` pixels over `supportMask`.

    Each step prefers the unvisited neighbour with the highest `weightMap` value
    and, by `momentum`, the one that best keeps the current heading. The momentum
    term is what makes a stroke come out as a smooth line or curve instead of
    zig-zagging into an L. `anchor`, if inside the support, is the start pixel;
    otherwise the walk starts at the highest-weight pixel, or at a line end (or a
    random pixel for a loop) when there is no weight.
    """
    supportMask = np.asarray(supportMask, dtype=bool)
    if not supportMask.any():
        return supportMask

    points = list(zip(*np.where(supportMask)))
    pointSet = set(points)
    rng = np.random.default_rng(rngSeed)

    def neighboursOf(point):
        found = []
        for dy, dx in EIGHT_NEIGHBOURS:
            candidate = (point[0] + dy, point[1] + dx)
            if candidate in pointSet:
                found.append(candidate)
        return found

    def touchesOnlyCurrent(candidate):
        # A valid next pixel touches the stroke so far only at `current`, so the
        # path never self-touches and can never close into a loop (no donuts).
        for dy, dx in EIGHT_NEIGHBOURS:
            neighbour = (candidate[0] + dy, candidate[1] + dx)
            if neighbour != current and neighbour in visited:
                return False
        return True

    def stepScore(candidate, fromPoint, heading):
        # A candidate's score: its weight-map value plus a momentum bonus for
        # staying aligned with the current heading (keeps strokes smooth, not zig-zag).
        value = float(weightMap[candidate]) if weightMap is not None else 0.0
        if heading is not None and fromPoint is not None:
            dy, dx = candidate[0] - fromPoint[0], candidate[1] - fromPoint[1]
            norm = (dy * dy + dx * dx) ** 0.5
            value += momentum * (dy * heading[0] + dx * heading[1]) / (norm + 1e-9)
        return value

    def pickBest(candidates, fromPoint, heading):
        # The highest-scoring candidate; ties (within epsilon) are broken randomly,
        # so the walk is reproducible yet not biased by neighbour ordering.
        scores = np.array([stepScore(c, fromPoint, heading) for c in candidates])
        tied = np.flatnonzero(scores >= scores.max() - 1e-9)
        return candidates[int(tied[rng.integers(len(tied))])]

    # Choose the start pixel: the given anchor if it is inside the support, else
    # the highest-weight pixel, else a line endpoint (a pixel with one neighbour)
    # or, on a closed loop with no endpoints, a random pixel.
    if anchor is not None and anchor in pointSet:
        start = anchor
    elif weightMap is not None:
        start = pickBest(points, None, None)
    else:
        endpoints = [point for point in points if len(neighboursOf(point)) == 1]
        pool = endpoints if endpoints else points
        start = pool[int(rng.integers(len(pool)))]

    arc = np.zeros_like(supportMask, dtype=bool)
    arc[start] = True
    visited = {start}
    current = start
    heading = None
    while int(arc.sum()) < maxLength:
        candidates = [n for n in neighboursOf(current)
                      if n not in visited and touchesOnlyCurrent(n)]
        if not candidates:
            break
        nextPoint = pickBest(candidates, current, heading)
        dy, dx = nextPoint[0] - current[0], nextPoint[1] - current[1]
        norm = (dy * dy + dx * dx) ** 0.5
        heading = (dy / norm, dx / norm)
        visited.add(nextPoint)
        arc[nextPoint] = True
        current = nextPoint
    return arc


# ---------------------------------------------------------------------------
# Placement strategies.
#
# The placements use a weighted walk so every stroke reaches the same budget
# length regardless of where it starts. That keeps the annotation budget matched
# across depths, so a depth effect is about depth and not about stroke length.
# ---------------------------------------------------------------------------

def topmostPixel(mask):
    """The top-most (then left-most) set pixel: a stable, deterministic anchor."""
    coords = np.argwhere(mask)
    order = np.lexsort((coords[:, 1], coords[:, 0]))  # row first, then column
    return tuple(coords[order[0]])


def isoDepthBand(component, edt, targetDistance):
    """Thin band of pixels at ~`targetDistance` from the boundary (⊆ component).

    Grows the tolerance until the band has enough pixels to walk. The band is a
    constant-depth strip, so a stroke taken from it sits at one depth instead of
    cutting across depths.
    """
    tolerance = 0.75
    while tolerance <= float(edt.max()) + 1.0:
        band = component & (np.abs(edt - targetDistance) <= tolerance)
        if int(band.sum()) >= MIN_STROKE_PIXELS:
            return band
        tolerance += 0.75
    return component


def strokeAtDepth(component, edt, maxDistance, depth, budget, rngSeed):
    """One open arc walked along the iso-depth contour at normalized `depth`.

    Takes the iso-depth band at the target depth, thins it to a 1-px line, and
    walks a smooth stroke along it from a fixed top anchor. The contour is usually
    a closed ring, so the length is capped to leave a gap and stay an OPEN arc
    (a human draws a curve, not a donut), and is capped at `budget`.
    """
    targetDistance = float(depth) * maxDistance
    band = largestComponent(isoDepthBand(component, edt, targetDistance))
    support = skeletonize(band)
    if int(support.sum()) < MIN_STROKE_PIXELS:
        support = band  # tiny region (e.g. the medial point of a small blob)

    supportLen = int(support.sum())
    if isClosedLoop(support):
        # On a closed ring, drop ~a quarter of the pixels (at least 2) so the
        # stroke leaves a gap and stays an open arc instead of tracing the circle.
        arcLength = min(budget, supportLen - max(2, supportLen // 4))
    else:
        arcLength = budget
    arcLength = min(max(arcLength, 3), supportLen)   # clamp into [3, supportLen]

    depthWeight = -np.abs(edt - targetDistance)
    anchor = topmostPixel(support)
    # walkArc's no-self-touch rule guarantees an open arc, and momentum keeps it smooth.
    return walkArc(support, arcLength, weightMap=depthWeight, rngSeed=rngSeed, anchor=anchor)


def placeAtDepth(classMask, depth, budget=DEFAULT_BUDGET, rngSeed=0):
    """One thin stroke at normalized `depth` (0 = boundary, 1 = centerline).

    Walks a smooth open arc along the iso-depth contour at the requested depth.

    Length floor: at high depth on a compact structure the medial axis is nearly a
    point, so the stroke would collapse to a dot. To keep every stroke budget-scale
    -- so the depth law compares *depth*, not stroke length -- if it comes out far
    below budget we relax the target toward the boundary, where the iso-depth ring
    is longer, and keep the deepest placement that still fills out. The realized
    depth (reported by the metrics) is then naturally below the request on such
    structures; on thick structures the requested depth already fills out, so
    nothing changes.
    """
    classMask = np.asarray(classMask, dtype=bool)
    component = largestComponent(classMask)
    if int(component.sum()) < MIN_STROKE_PIXELS:
        return component

    edt = distance_transform_edt(component)
    maxDistance = float(edt.max())
    if maxDistance < 1.0:
        return walkArc(component, budget, rngSeed=rngSeed)

    requested = float(np.clip(depth, 0.0, 1.0))
    minLength = max(3, int(round(0.6 * budget)))
    best = None
    # Try the requested depth first; only step toward the boundary if the stroke is
    # too short (a near-point medial axis). Normal strokes return on the first step,
    # so this is identical to a plain single-depth placement except for short ones.
    for target in np.linspace(requested, 0.0, 11):
        stroke = strokeAtDepth(component, edt, maxDistance, float(target), budget, rngSeed)
        if best is None or int(stroke.sum()) > int(best.sum()):
            best = stroke
        if int(stroke.sum()) >= minLength:
            return stroke
    return best


def entropyGuidedStroke(classMask, entropyMap, budget=DEFAULT_BUDGET,
                        topFraction=0.30, rngSeed=0):
    """One budget-length stroke starting at the most uncertain interior pixel.

    The anchor is the single highest-entropy pixel in the interior, found by a
    global argmax so a sharp peak in a small region is not missed. The stroke
    grows from there along high-entropy pixels, kept inside the top-`topFraction`
    region around the anchor; if that region is too small to reach the budget it
    spreads over the whole interior instead.
    """
    classMask = np.asarray(classMask, dtype=bool)
    component = largestComponent(classMask)
    if int(component.sum()) < MIN_STROKE_PIXELS:
        return component

    interior = erodeSafe(component, 1)
    if int(interior.sum()) < MIN_STROKE_PIXELS:
        interior = component

    # Global highest-entropy interior pixel = the anchor.
    maskedEntropy = np.where(interior, entropyMap, -np.inf)
    flatIndex = int(np.argmax(maskedEntropy))
    anchor = (flatIndex // entropyMap.shape[1], flatIndex % entropyMap.shape[1])

    # Grow along the high-entropy ridge: keep the top-fraction region's component
    # that contains the anchor (the anchor is the max, so it is always >= the
    # threshold and thus inside this region).
    scores = entropyMap[interior]
    threshold = float(np.quantile(scores, 1.0 - topFraction))
    ridge = componentContaining(interior & (entropyMap >= threshold), anchor)
    stroke = walkArc(ridge, budget, weightMap=entropyMap, rngSeed=rngSeed, anchor=anchor)
    if int(stroke.sum()) < min(budget, int(interior.sum())):
        stroke = walkArc(interior, budget, weightMap=entropyMap, rngSeed=rngSeed, anchor=anchor)
    if int(stroke.sum()) < max(3, budget // 3):
        # On a small/compact structure the interior is a tiny blob, so even the
        # interior walk collapses to a dot. The model's uncertainty sits at the
        # boundary there anyway, so fall back to a clean budget-length boundary
        # stroke (placeAtDepth has the length floor) rather than leave a dot.
        stroke = placeAtDepth(classMask, 0.0, budget=budget, rngSeed=rngSeed)
    return stroke


def randomInteriorStroke(classMask, budget=DEFAULT_BUDGET, rngSeed=0):
    """One clean stroke at a uniformly random depth in [0, 1]: the unstructured
    depth control (the placement floor).

    Same kind of stroke as every deliberate strategy (a smooth, connected,
    budget-matched arc) so only ONE thing differs from them -- the depth is drawn
    uniformly over the whole dial instead of being chosen. The full [0, 1] range
    (not a clamped sub-range) is deliberate: it spreads evenly across depths,
    including both extremes, so the mean is the expected score of an *arbitrary*
    depth choice -- the floor a deliberately chosen d* must beat -- rather than
    accidentally sampling only the good mid-depths.
    """
    depth = float(np.random.default_rng(rngSeed).uniform(0.0, 1.0))
    return placeAtDepth(classMask, depth, budget=budget, rngSeed=rngSeed)


def backgroundScatter(label, margin=3, maxPixels=400, rngSeed=0):
    """Scatter up to `maxPixels` background pixels at distance >= `margin` from FG."""
    foreground = label > 0
    rng = np.random.default_rng(rngSeed)
    stroke = np.zeros(label.shape, dtype=bool).ravel()

    if not foreground.any():
        chosen = rng.choice(label.size, size=min(maxPixels, label.size), replace=False)
        stroke[chosen] = True
        return stroke.reshape(label.shape)

    distance = distance_transform_edt(~foreground)
    pool = np.flatnonzero((distance >= margin).ravel())
    if pool.size == 0:
        return stroke.reshape(label.shape)
    chosen = rng.choice(pool, size=min(maxPixels, pool.size), replace=False)
    stroke[chosen] = True
    return stroke.reshape(label.shape)


def perturb(scribble, label, severity, rngSeed=0):
    """Annotator-noise model: drop a fraction of stroke pixels and jitter the rest.

    `severity` in [0, 1]. Jitter is always clipped back to the true class mask,
    so a perturbed stroke never leaks a wrong label.
    """
    if severity <= 0.0:
        return scribble
    rng = np.random.default_rng(rngSeed)
    noisy = np.full(scribble.shape, IGNORE_INDEX, dtype=np.uint8)

    # Background pixels are kept as-is (they are easy for a human to place).
    noisy[scribble == 0] = 0

    dropProbability = 0.4 * severity
    maxShift = int(round(3 * severity))
    for classId in FOREGROUND_CLASSES:
        strokePixels = np.argwhere(scribble == classId)
        if strokePixels.size == 0:
            continue
        classMask = label == classId
        keep = rng.random(len(strokePixels)) >= dropProbability
        kept = strokePixels[keep]
        if maxShift > 0 and len(kept) > 0:
            shifts = rng.integers(-maxShift, maxShift + 1, size=kept.shape)
            kept = kept + shifts
        for y, x in kept:
            if 0 <= y < classMask.shape[0] and 0 <= x < classMask.shape[1] and classMask[y, x]:
                noisy[y, x] = classId
    return noisy


# ---------------------------------------------------------------------------
# Per-slice scribble generation.
# ---------------------------------------------------------------------------

def geometricScribble(label, depth, budget, sliceSeed,
                      backgroundMargin=3, backgroundMaxPixels=400):
    """Geometric scribble for one slice: one depth stroke per class + BG scatter."""
    scribble = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
    for classId in (3, 1, 2):  # LV, RV, MYO; order does not matter (classes are disjoint)
        classMask = label == classId
        if not classMask.any():
            continue
        stroke = placeAtDepth(classMask, depth, budget=budget,
                              rngSeed=mixSeeds(sliceSeed, classId))
        if stroke.any():
            scribble[stroke] = classId
    background = backgroundScatter(label, backgroundMargin, backgroundMaxPixels, rngSeed=sliceSeed)
    scribble[background] = 0
    return scribble


def entropyScribble(label, entropyMap, budget, topFraction, sliceSeed,
                    backgroundMargin=3, backgroundMaxPixels=400):
    """Entropy-guided scribble for one slice: one guided stroke per class + BG scatter.

    The GT class mask bounds each per-class interior; entropy only ranks pixels
    within it (simulated class-wise placement; see the module docstring).
    """
    scribble = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
    for classId in (3, 1, 2):
        classMask = label == classId
        if not classMask.any():
            continue
        stroke = entropyGuidedStroke(classMask, entropyMap, budget=budget,
                                     topFraction=topFraction,
                                     rngSeed=mixSeeds(sliceSeed, classId))
        if stroke.any():
            scribble[stroke] = classId
    background = backgroundScatter(label, backgroundMargin, backgroundMaxPixels, rngSeed=sliceSeed)
    scribble[background] = 0
    return scribble


def randomScribble(label, budget, sliceSeed,
                   backgroundMargin=3, backgroundMaxPixels=400):
    """Random-interior scribble for one slice: one random stroke per class + BG."""
    scribble = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
    for classId in (3, 1, 2):
        classMask = label == classId
        if not classMask.any():
            continue
        stroke = randomInteriorStroke(classMask, budget=budget,
                                      rngSeed=mixSeeds(sliceSeed, classId))
        if stroke.any():
            scribble[stroke] = classId
    background = backgroundScatter(label, backgroundMargin, backgroundMaxPixels, rngSeed=sliceSeed)
    scribble[background] = 0
    return scribble


# ---------------------------------------------------------------------------
# Volume / dataset level store builders.
# ---------------------------------------------------------------------------

def buildGeometricStore(volumeCache, depth, budget, runSeed,
                        backgroundMargin=3, backgroundMaxPixels=400, severity=0.0):
    """Scribble store for every volume using fixed-depth geometric placement."""
    store = {}
    for pathKey, volume in volumeCache.items():
        label = volume["label"]
        patientSeed = mixSeeds(runSeed, stringToInt(Path(pathKey).stem))
        scribbleVolume = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
        for sliceIdx in range(label.shape[0]):
            sliceSeed = mixSeeds(patientSeed, sliceIdx)
            scribble = geometricScribble(
                label[sliceIdx], depth, budget, sliceSeed,
                backgroundMargin=backgroundMargin, backgroundMaxPixels=backgroundMaxPixels,
            )
            if severity > 0.0:
                scribble = perturb(scribble, label[sliceIdx], severity,
                                   rngSeed=mixSeeds(sliceSeed, 9_973))
            scribbleVolume[sliceIdx] = scribble
        store[pathKey] = scribbleVolume
    return store


def buildEntropyStore(volumeCache, entropyMaps, budget, topFraction, runSeed,
                      backgroundMargin=3, backgroundMaxPixels=400, severity=0.0):
    """Scribble store for every volume using entropy-guided placement."""
    store = {}
    for pathKey, volume in volumeCache.items():
        label = volume["label"]
        entropyVolume = entropyMaps[pathKey]
        patientSeed = mixSeeds(runSeed, stringToInt(Path(pathKey).stem))
        scribbleVolume = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
        for sliceIdx in range(label.shape[0]):
            sliceSeed = mixSeeds(patientSeed, sliceIdx)
            scribble = entropyScribble(
                label[sliceIdx], entropyVolume[sliceIdx], budget, topFraction, sliceSeed,
                backgroundMargin=backgroundMargin, backgroundMaxPixels=backgroundMaxPixels,
            )
            if severity > 0.0:
                scribble = perturb(scribble, label[sliceIdx], severity,
                                   rngSeed=mixSeeds(sliceSeed, 9_973))
            scribbleVolume[sliceIdx] = scribble
        store[pathKey] = scribbleVolume
    return store


def buildRandomStore(volumeCache, budget, runSeed,
                     backgroundMargin=3, backgroundMaxPixels=400, severity=0.0):
    """Scribble store for every volume using random-interior placement."""
    store = {}
    for pathKey, volume in volumeCache.items():
        label = volume["label"]
        patientSeed = mixSeeds(runSeed, stringToInt(Path(pathKey).stem))
        scribbleVolume = np.full(label.shape, IGNORE_INDEX, dtype=np.uint8)
        for sliceIdx in range(label.shape[0]):
            sliceSeed = mixSeeds(patientSeed, sliceIdx)
            scribble = randomScribble(
                label[sliceIdx], budget, sliceSeed,
                backgroundMargin=backgroundMargin, backgroundMaxPixels=backgroundMaxPixels,
            )
            if severity > 0.0:
                scribble = perturb(scribble, label[sliceIdx], severity,
                                   rngSeed=mixSeeds(sliceSeed, 9_973))
            scribbleVolume[sliceIdx] = scribble
        store[pathKey] = scribbleVolume
    return store


def countLabelledPixels(scribbleStore):
    """Effort proxy across the whole store.

    Returns per-class counts plus:
        total        all annotated pixels (background scatter + foreground strokes)
        foreground   annotated foreground pixels only (RV + MYO + LV)
        imagePixels  total grid pixels (the denominator for percent-labelled)

    `total` is the annotation footprint (any class); `foreground` is the
    denominator for Dice-per-labelled-pixel efficiency (background scatter does
    not drive the segmentation). `imagePixels` lets callers report what fraction
    of the image a human would have had to mark.
    """
    counts = {"background": 0, "RV": 0, "MYO": 0, "LV": 0,
              "total": 0, "foreground": 0, "imagePixels": 0}
    nameByClass = {0: "background", 1: "RV", 2: "MYO", 3: "LV"}
    for scribbleVolume in scribbleStore.values():
        counts["imagePixels"] += int(scribbleVolume.size)
        for classId, name in nameByClass.items():
            number = int((scribbleVolume == classId).sum())
            counts[name] += number
            counts["total"] += number
            if classId != 0:
                counts["foreground"] += number
    return counts
