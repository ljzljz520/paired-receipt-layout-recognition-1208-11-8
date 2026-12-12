"""Multinomial logistic-regression digit model (pure Python, fixed seed).

Weights are stored as 10 x 36 lists.  The model exposes everything the
training runners need: feature extraction of a region, a single classify
call, and one full-batch gradient epoch used by both the single-process and
the two-seat runners.
"""

from __future__ import annotations

import math
import random

from . import ocr, samples

NUM_CLASSES = 10
FEATURE_DIM = ocr.FEATURE_DIM
INIT_SEED = 20261212
INIT_RANGE = 0.02
LEARNING_RATE = 0.5


def init_weights(seed: int = INIT_SEED) -> list[list[float]]:
    rng = random.Random(seed)
    return [
        [rng.uniform(-INIT_RANGE, INIT_RANGE) for _ in range(FEATURE_DIM)]
        for _ in range(NUM_CLASSES)
    ]


def _softmax(logits: list[float]) -> list[float]:
    top = max(logits)
    exps = [math.exp(v - top) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


class DigitModel:
    def __init__(self, weights: list[list[float]] | None = None):
        self.weights = weights if weights is not None else init_weights()

    # -- inference ---------------------------------------------------------
    def probabilities(self, features: list[float]) -> list[float]:
        w = self.weights
        return _softmax([
            sum(w[k][j] * features[j] for j in range(FEATURE_DIM))
            for k in range(NUM_CLASSES)
        ])

    def classify(self, features: list[float]) -> tuple[int, float]:
        probs = self.probabilities(features)
        best = max(range(NUM_CLASSES), key=probs.__getitem__)
        return best, probs[best]

    def class_probability(self, features: list[float], target: int) -> float:
        return self.probabilities(features)[target]

    def read_region(self, rows, side: int) -> ocr.RegionRead:
        return ocr.recognise_region(rows, side, self)

    # -- training ----------------------------------------------------------
    def gradient(self, features: list[float], target: int) -> list[list[float]]:
        probs = self.probabilities(features)
        grad = [[0.0] * FEATURE_DIM for _ in range(NUM_CLASSES)]
        for k in range(NUM_CLASSES):
            delta = probs[k] - (1.0 if k == target else 0.0)
            if delta:
                row = grad[k]
                for j in range(FEATURE_DIM):
                    row[j] += delta * features[j]
        return grad

    def apply_update(self, gradient: list[list[float]], scale: float) -> None:
        for k in range(NUM_CLASSES):
            row = self.weights[k]
            grow = gradient[k]
            for j in range(FEATURE_DIM):
                row[j] -= scale * grow[j]

    def copy_weights(self) -> list[list[float]]:
        return [row[:] for row in self.weights]

    def load_weights(self, weights: list[list[float]]) -> None:
        self.weights = [row[:] for row in weights]


def region_samples(rows, side: int, expected_digits: tuple[str, ...]) -> list[tuple[list[float], int]]:
    """Extract (features, label) pairs from one ticket region, in row order.

    Re-uses the reader's segmentation so training and inference see exactly
    the same features.
    """
    background = ocr._background(rows)
    binary = ocr._binary(rows, background)
    bands = [b for b in ocr._bands(binary) if ocr.MIN_ROW_INK <= b[1] - b[0] <= ocr.MAX_ROW_INK]
    if len(bands) != samples.AMOUNT_ROWS:
        raise ocr.RecognitionError(f"training region: {len(bands)} amount rows")
    width = len(rows[0])
    out: list[tuple[list[float], int]] = []
    for row_index, (y0, y1) in enumerate(bands):
        blobs = ocr._column_blobs(binary, y0, y1)
        if len(blobs) != samples.DIGITS_PER_AMOUNT:
            raise ocr.RecognitionError(f"training region row {row_index}: {len(blobs)} digits")
        cell_y0 = int(round((y0 + y1) / 2.0 - samples.CELL_H / 2.0))
        for col_index, (bx0, bx1) in enumerate(blobs):
            cell_x0 = int(round((bx0 + bx1) / 2.0 - samples.CELL_W / 2.0))
            cell_x0 = max(0, min(width - samples.CELL_W, cell_x0))
            features = ocr._cell_features(rows, background, cell_x0, cell_y0)
            out.append((features, int(expected_digits[row_index][col_index])))
    return out


def strip_samples(strip_rows, digits: tuple[str, ...]) -> list[tuple[list[float], int]]:
    return region_samples(strip_rows, 0, digits)
