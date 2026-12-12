"""Three-round training runners.

Two execution plans are offered, both starting from the *same* fixed initial
weights and running the *same* data schedule:

* ``central``   — one process, all shards' gradients accumulated in-process.
* ``parallel``  — two seats (one per CPU), each seat accumulates the gradient
  of its half of the corpus; the two partial gradients are summed and the
  seeded averaging step is applied once per round.

The per-round update is ``w -= lr * (g_seat0 + g_seat1) / N``, which is
identical to the centralised full-batch update, so the two plans are expected
to agree to floating-point noise.  The workbench measures that agreement.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

from . import model as model_mod
from . import samples

ROUNDS = 3
SEAT_COUNT = 2


@dataclass
class RoundRecord:
    round: int
    loss: float
    accuracy: float
    seconds: float


@dataclass
class TrainingResult:
    plan: str
    weights: list[list[float]]
    rounds: list[RoundRecord] = field(default_factory=list)
    elapsed: float = 0.0
    seat_seconds: list[float] = field(default_factory=list)


def _layout_schedule() -> list[tuple[bool, int]]:
    """One entry per style block: (swapped?, ticket side focus).

    Both layouts are interleaved so every round sees the left/right swap.
    """
    return [(False, 0), (False, 1), (True, 0), (True, 1)]


def _half(rows, side: int):
    offset = 0 if side == 0 else samples.STRIP_W + samples.GUTTER_W
    return [row[offset:offset + samples.STRIP_W] for row in rows]


def build_training_samples(pairs: list[samples.Pair] | None = None):
    """Deterministic sample list: every ticket in both imposition layouts."""
    pairs = pairs if pairs is not None else samples.training_pairs()
    records: list[tuple[list[float], int]] = []
    for pair in pairs:
        left = samples.render_ticket(pair.left)
        right = samples.render_ticket(pair.right)
        straight = samples.compose(left, right)
        swapped = samples.compose(right, left)
        # original layout: L=left, R=right
        records += model_mod.region_samples(_half(straight, 0), 0, pair.left.digits)
        records += model_mod.region_samples(_half(straight, 1), 1, pair.right.digits)
        # swapped layout: L=right, R=left
        records += model_mod.region_samples(_half(swapped, 0), 0, pair.right.digits)
        records += model_mod.region_samples(_half(swapped, 1), 1, pair.left.digits)
    return records


def _evaluate(weights, samples_list) -> tuple[float, float]:
    model = model_mod.DigitModel([row[:] for row in weights])
    loss = 0.0
    correct = 0
    for features, target in samples_list:
        probs = model.probabilities(features)
        loss -= _log(probs[target])
        if max(range(10), key=probs.__getitem__) == target:
            correct += 1
    n = len(samples_list)
    return loss / n, correct / n


def _log(value: float) -> float:
    import math
    return math.log(max(value, 1e-12))


def _grad_chunk(args):
    """Worker payload: accumulate gradients for one shard from current weights."""
    weights, shard = args
    model = model_mod.DigitModel(weights)
    grad = [[0.0] * model_mod.FEATURE_DIM for _ in range(model_mod.NUM_CLASSES)]
    for features, target in shard:
        partial = model.gradient(features, target)
        for k in range(model_mod.NUM_CLASSES):
            gk = grad[k]
            pk = partial[k]
            for j in range(model_mod.FEATURE_DIM):
                gk[j] += pk[j]
    return grad


def _sum_gradients(grads):
    total = [[0.0] * model_mod.FEATURE_DIM for _ in range(model_mod.NUM_CLASSES)]
    for grad in grads:
        for k in range(model_mod.NUM_CLASSES):
            trow = total[k]
            grow = grad[k]
            for j in range(model_mod.FEATURE_DIM):
                trow[j] += grow[j]
    return total


def _apply(weights, grad, scale):
    for k in range(model_mod.NUM_CLASSES):
        wrow = weights[k]
        grow = grad[k]
        for j in range(model_mod.FEATURE_DIM):
            wrow[j] -= scale * grow[j]


def run_training(pairs=None, plan: str = "central", learning_rate: float = 1.0,
                 rounds: int = ROUNDS) -> TrainingResult:
    pairs = pairs if pairs is not None else samples.training_pairs()
    data = build_training_samples(pairs)
    weights = model_mod.init_weights()
    result = TrainingResult(plan=plan, weights=weights)

    shards: list[list] = []
    if plan == "parallel":
        shards = [data[i::SEAT_COUNT] for i in range(SEAT_COUNT)]
    elif plan != "central":
        raise ValueError(f"unknown plan: {plan}")

    total_start = time.perf_counter()
    pool = None
    try:
        if plan == "parallel":
            ctx = mp.get_context("fork")
            pool = ctx.Pool(SEAT_COUNT)
        for r in range(1, rounds + 1):
            start = time.perf_counter()
            if plan == "central":
                grad = _grad_chunk((weights, data))
                seat_seconds = [time.perf_counter() - start]
            else:
                seat_start = time.perf_counter()
                partials = pool.map(_grad_chunk, [(weights, shard) for shard in shards])
                seat_seconds = [time.perf_counter() - seat_start] * SEAT_COUNT
                grad = _sum_gradients(partials)
            _apply(weights, grad, learning_rate / len(data))
            loss, accuracy = _evaluate(weights, data)
            result.rounds.append(
                RoundRecord(round=r, loss=loss, accuracy=accuracy,
                            seconds=time.perf_counter() - start)
            )
            result.seat_seconds.extend(seat_seconds)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    result.elapsed = time.perf_counter() - total_start
    return result
