"""Validation harness: score agreement under left/right swap, and throughput.

A ticket's *score* is the mean probability the model assigns to the printed
digits of that ticket, read from the pixels of its half of the scan.  The
check is:

  For every one of the 36 built-in pairs, in both the original layout
  (left|right) and the swapped layout (right|left), compare each ticket's
  score computed with the parallel-trained model against the same ticket's
  score computed with the centralized reference model.  The absolute
  difference must stay <= 0.0004 for every ticket, whichever half it lands
  on.

Throughput is measured by reading whole regions (both halves of a scan) on
the pinned four-core budget.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass

from . import model as model_mod
from . import samples

TOLERANCE = 0.0004
CORES = 4
MIN_REGIONS_PER_SEC = 80


def half(rows, side: int):
    offset = 0 if side == 0 else samples.STRIP_W + samples.GUTTER_W
    return [row[offset:offset + samples.STRIP_W] for row in rows]


@dataclass
class TicketScore:
    pair_id: int
    side_label: str
    ticket_uid: str
    layout: str
    central: float
    parallel: float

    @property
    def delta(self) -> float:
        return abs(self.parallel - self.central)


@dataclass
class SwapCheck:
    scores: list[TicketScore]
    max_delta: float
    tolerance: float
    passed: bool
    regions: int


def _read_score(weights, region, digits):
    model = model_mod.DigitModel(weights)
    feats = model_mod.region_samples(region, 0, digits)
    total = 0.0
    for f, label in feats:
        probs = model.probabilities(f)
        total += probs[label]
    return total / len(feats)


def run_swap_check(central_weights, parallel_weights, pairs=None,
                   tolerance: float = TOLERANCE) -> SwapCheck:
    pairs = pairs if pairs is not None else samples.validation_pairs()
    scores: list[TicketScore] = []
    regions = 0
    for pair in pairs:
        left = samples.render_ticket(pair.left)
        right = samples.render_ticket(pair.right)
        for layout, order in (("original", (pair.left, pair.right)),
                              ("swapped", (pair.right, pair.left))):
            comp = samples.compose(
                left if layout == "original" else right,
                right if layout == "original" else left,
            )
            for side, ticket in enumerate(order):
                region = half(comp, side)
                c = _read_score(central_weights, region, ticket.digits)
                p = _read_score(parallel_weights, region, ticket.digits)
                side_label = "左" if side == 0 else "右"
                scores.append(TicketScore(
                    pair_id=pair.pair_id, side_label=side_label,
                    ticket_uid=ticket.uid, layout=layout,
                    central=c, parallel=p,
                ))
                regions += 1
    max_delta = max(s.delta for s in scores)
    return SwapCheck(scores=scores, max_delta=max_delta,
                     tolerance=tolerance, passed=max_delta <= tolerance,
                     regions=regions)


def _read_chunk(args):
    weights, regions = args
    model = model_mod.DigitModel(weights)
    count = 0
    for region, digits in regions:
        feats = model_mod.region_samples(region, 0, digits)
        for f, _label in feats:
            model.probabilities(f)
        count += 1
    return count


def _pin_to_cores(cores: int) -> None:
    """Restrict this process to the first ``cores`` CPUs (best effort)."""
    try:
        available = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return
    if len(available) <= cores:
        return
    try:
        os.sched_setaffinity(0, set(available[:cores]))
    except OSError:
        pass


def benchmark_throughput(weights, seconds: float = 1.0, cores: int = CORES,
                         pairs=None) -> dict:
    """Read regions with ``cores`` processes pinned to ``cores`` CPUs."""
    pairs = pairs if pairs is not None else samples.validation_pairs()
    regions: list[tuple[list[bytes], tuple[str, ...]]] = []
    for pair in pairs:
        left = samples.render_ticket(pair.left)
        right = samples.render_ticket(pair.right)
        comp = samples.compose(left, right)
        regions.append((half(comp, 0), pair.left.digits))
        regions.append((half(comp, 1), pair.right.digits))

    chunks = [regions[i::cores] for i in range(cores)]
    ctx = mp.get_context("fork")
    pool = ctx.Pool(cores, initializer=_pin_to_cores, initargs=(cores,))
    try:
        start = time.perf_counter()
        processed = 0
        deadline = start + seconds
        while time.perf_counter() < deadline:
            counts = pool.map(_read_chunk, [(weights, chunk) for chunk in chunks])
            processed += sum(counts)
        elapsed = time.perf_counter() - start
    finally:
        pool.close()
        pool.join()
    return {
        "cores": cores,
        "regions": processed,
        "seconds": elapsed,
        "regions_per_second": processed / elapsed,
        "minimum": MIN_REGIONS_PER_SEC,
        "passed": processed / elapsed >= MIN_REGIONS_PER_SEC,
    }
