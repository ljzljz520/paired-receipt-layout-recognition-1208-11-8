"""Recognition: turn a scanned ticket region into fixed-size digit features.

The reader is layout-driven rather than template-blind: it finds the amount
rows and digit cells by ink projection, then samples each cell on the 5x7
font lattice.  That keeps it fast (pure Python) and makes the left/right
position of a ticket irrelevant — the same strip yields the same features
wherever it is placed in the scan.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import samples

# any ink run this tall is an amount row (rows of printed digits)
MIN_ROW_INK = 40
MAX_ROW_INK = 72
MIN_CELL_INK = 16
LINE_INK = 3          # minimum dark pixels on a scanline to count as ink
FEATURE_DIM = 5 * 7 + 1


@dataclass(frozen=True)
class DigitCell:
    row: int
    col: int
    value: int            # recognised digit
    confidence: float     # probability of the recognised class
    margins: tuple[float, ...]  # per-row step margins, for the UI


@dataclass(frozen=True)
class RegionRead:
    side: int                      # 0 = left half, 1 = right half
    digits: tuple[str, ...]        # six recognised 4-digit amounts
    confidences: tuple[float, ...]  # confidence per amount
    cells: tuple[DigitCell, ...]
    total_confidence: float


class RecognitionError(Exception):
    pass


def _background(rows) -> int:
    height = len(rows)
    width = len(rows[0])
    border = []
    for x in range(0, width, 3):
        border.append(rows[0][x])
        border.append(rows[height - 1][x])
    for y in range(0, height, 3):
        border.append(rows[y][0])
        border.append(rows[y][width - 1])
    border.sort()
    return border[len(border) // 2]


def _binary(rows, background: int) -> list[bytearray]:
    threshold = background - 50
    return [bytearray(1 if v < threshold else 0 for v in row) for row in rows]


def _bands(binary) -> list[tuple[int, int]]:
    """Return ink bands (y0, y1, ink_pixels-per-scanline) merging tiny gaps."""
    height = len(binary)
    width = len(binary[0])
    profile = [0] * height
    for y in range(height):
        row = binary[y]
        count = 0
        for value in row:
            count += value
        profile[y] = count

    raw: list[tuple[int, int]] = []
    start = None
    for y in range(height + 1):
        ink = y < height and profile[y] >= LINE_INK
        if ink and start is None:
            start = y
        elif not ink and start is not None:
            raw.append((start, y))
            start = None

    merged: list[tuple[int, int]] = []
    for y0, y1 in raw:
        if merged and y0 - merged[-1][1] < 4:
            merged[-1] = (merged[-1][0], y1)
        else:
            merged.append((y0, y1))
    return merged


def _column_blobs(binary, y0: int, y1: int) -> list[tuple[int, int]]:
    width = len(binary[0])
    flags = [0] * width
    for x in range(width):
        count = 0
        for y in range(y0, y1):
            count += binary[y][x]
        flags[x] = 1 if count >= LINE_INK else 0

    raw: list[tuple[int, int]] = []
    start = None
    for x in range(width + 1):
        ink = x < width and flags[x]
        if ink and start is None:
            start = x
        elif not ink and start is not None:
            raw.append((start, x))
            start = None

    merged: list[tuple[int, int]] = []
    for x0, x1 in raw:
        if merged and x0 - merged[-1][1] < 4:
            merged[-1] = (merged[-1][0], x1)
        else:
            merged.append((x0, x1))
    return [(x0, x1) for x0, x1 in merged if x1 - x0 >= MIN_CELL_INK]


def _cell_features(rows, background: int, x0: int, y0: int) -> list[float]:
    """Sample one digit cell on the font lattice; returns normalised ink."""
    height = len(rows)
    width = len(rows[0])
    contrast = max(24.0, float(background - 40))
    inset = 1
    features: list[float] = []
    for r in range(7):
        for c in range(5):
            sx = x0 + c * samples.PITCH + inset
            sy = y0 + r * samples.PITCH + inset
            total = 0
            count = 0
            for yy in range(sy, sy + samples.DOT - 2 * inset):
                if 0 <= yy < height:
                    row = rows[yy]
                    for xx in range(sx, sx + samples.DOT - 2 * inset):
                        if 0 <= xx < width:
                            total += row[xx]
                            count += 1
            mean = total / count if count else float(background)
            features.append(min(1.0, max(0.0, (background - mean) / contrast)))
    features.append(1.0)
    return features


def recognise_region(rows, side: int, model) -> RegionRead:
    """Read the six amounts printed on one narrow ticket region."""
    if not rows or not rows[0]:
        raise RecognitionError("empty region")
    background = _background(rows)
    binary = _binary(rows, background)
    bands = [b for b in _bands(binary) if MIN_ROW_INK <= b[1] - b[0] <= MAX_ROW_INK]
    if len(bands) != samples.AMOUNT_ROWS:
        raise RecognitionError(
            f"expected {samples.AMOUNT_ROWS} amount rows, found {len(bands)}"
        )

    width = len(rows[0])
    all_cells: list[DigitCell] = []
    digit_rows: list[str] = []
    row_confidences: list[float] = []
    per_digit_conf: list[float] = []

    for row_index, (y0, y1) in enumerate(bands):
        blobs = _column_blobs(binary, y0, y1)
        if len(blobs) != samples.DIGITS_PER_AMOUNT:
            raise RecognitionError(
                f"row {row_index}: expected {samples.DIGITS_PER_AMOUNT} digits, "
                f"found {len(blobs)}"
            )
        cell_y0 = int(round((y0 + y1) / 2.0 - samples.CELL_H / 2.0))
        chars = []
        for col_index, (bx0, bx1) in enumerate(blobs):
            cell_x0 = int(round((bx0 + bx1) / 2.0 - samples.CELL_W / 2.0))
            cell_x0 = max(0, min(width - samples.CELL_W, cell_x0))
            features = _cell_features(rows, background, cell_x0, cell_y0)
            digit, confidence = model.classify(features)
            chars.append(str(digit))
            per_digit_conf.append(confidence)
            all_cells.append(
                DigitCell(row=row_index, col=col_index, value=digit,
                          confidence=confidence, margins=())
            )
        digit_rows.append("".join(chars))
        row_confidences.append(sum(per_digit_conf[-4:]) / 4.0)

    total = sum(per_digit_conf) / len(per_digit_conf)
    return RegionRead(
        side=side,
        digits=tuple(digit_rows),
        confidences=tuple(row_confidences),
        cells=tuple(all_cells),
        total_confidence=total,
    )
