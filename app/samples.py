"""Synthetic receipt tickets: generation, rendering and imposition (拼版).

Everything is deterministic: tickets, pixel noise and render jitter are derived
from fixed seeds, so the built-in validation corpus is reproducible on every
run.
"""

from __future__ import annotations

import random
import struct
import zlib
from dataclasses import dataclass

STORE_ID = "SH-014"
BUSINESS_DATE = "2026-12-12"

ITEMS_PER_TICKET = 5
DIGITS_PER_AMOUNT = 4
AMOUNT_ROWS = ITEMS_PER_TICKET + 1  # items + subtotal

VAL_PAIR_COUNT = 36
TRAIN_PAIR_COUNT = 40

# ---- receipt geometry (pixels) -------------------------------------------------
DOT = 6
GAP = 2
PITCH = DOT + GAP            # 8
CELL_W = 5 * PITCH           # 40
CELL_H = 7 * PITCH           # 56
COL_GAP = 12
ROW_GAP = 14
PAD = 12
HEADER_H = 96
GRID_Y = HEADER_H + PAD      # 108

STRIP_W = PAD * 2 + DIGITS_PER_AMOUNT * CELL_W + (DIGITS_PER_AMOUNT - 1) * COL_GAP
STRIP_H = GRID_Y + AMOUNT_ROWS * CELL_H + (AMOUNT_ROWS - 1) * ROW_GAP + PAD
GUTTER_W = 18
COMP_W = STRIP_W * 2 + GUTTER_W
COMP_H = STRIP_H

# ---- 5x7 bitmap font for the amount digits -------------------------------------
DIGIT_FONT = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "11111"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11111", "00010", "00100", "00010", "00001", "10001", "01110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}

# same cell shapes, plus the few letters used by the printed header
HEADER_FONT = {
    **DIGIT_FONT,
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "00110", "00110"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
}
HEADER_DOT = 2
HEADER_GAP = 1
HEADER_PITCH = HEADER_DOT + HEADER_GAP
HEADER_ADVANCE = 5 * HEADER_PITCH + 3
HEADER_LINE_H = 7 * HEADER_PITCH

GUTTER_SHADE = 205
PAPER_LEVELS = (226, 227, 228, 229, 230)
INK_SHADE = 30
SEPARATOR_SHADE = 150


@dataclass(frozen=True)
class Ticket:
    uid: str
    pair_id: int
    side: str            # "L" / "R" inside its generated pair
    ticket_no: int
    items: tuple[int, ...]
    subtotal: int
    render_seed: int

    @property
    def digits(self) -> tuple[str, ...]:
        """The six printed 4-digit amounts, in row order."""
        return tuple(f"{v:04d}" for v in (*self.items, self.subtotal))

    @property
    def label(self) -> str:
        return f"票对 {self.pair_id:02d} · {self.side} · NO.{self.ticket_no}"


@dataclass(frozen=True)
class Pair:
    pair_id: int
    left: Ticket
    right: Ticket

    @property
    def label(self) -> str:
        return f"票对 {self.pair_id:02d}"


def _build_pair(pair_id: int, serial: int, rng: random.Random, seed_prefix: int) -> Pair:
    tickets = []
    for offset, side in enumerate(("L", "R")):
        ticket_no = serial + offset
        items = tuple(rng.randint(1000, 1999) for _ in range(ITEMS_PER_TICKET))
        subtotal = sum(items)
        tickets.append(
            Ticket(
                uid=f"T{ticket_no}",
                pair_id=pair_id,
                side=side,
                ticket_no=ticket_no,
                items=items,
                subtotal=subtotal,
                render_seed=seed_prefix + ticket_no,
            )
        )
    return Pair(pair_id=pair_id, left=tickets[0], right=tickets[1])


def validation_pairs() -> list[Pair]:
    """The 36 built-in same-store, same-day paired samples (validation only)."""
    rng = random.Random(7717)
    return [
        _build_pair(i + 1, 1001 + 2 * i, rng, seed_prefix=50_000)
        for i in range(VAL_PAIR_COUNT)
    ]


def training_pairs() -> list[Pair]:
    """Disjoint same-format corpus used for the three training rounds."""
    rng = random.Random(9911)
    return [
        _build_pair(i + 1, 2001 + 2 * i, rng, seed_prefix=90_000)
        for i in range(TRAIN_PAIR_COUNT)
    ]


def _paper_table(level: int) -> bytes:
    return bytes(max(0, min(255, level + (i % 9) - 4)) for i in range(256))


def _stamp_header(rows: list[bytearray], text: str, x: int, y: int) -> None:
    h = len(rows)
    w = len(rows[0])
    shade = bytes([70]) * HEADER_DOT
    for ch in text:
        pattern = HEADER_FONT[ch]
        for r, bits in enumerate(pattern):
            by = y + r * HEADER_PITCH
            if by + HEADER_DOT > h:
                continue
            for c, bit in enumerate(bits):
                if bit != "1":
                    continue
                bx = x + c * HEADER_PITCH
                if bx + HEADER_DOT > w:
                    continue
                for yy in range(by, by + HEADER_DOT):
                    rows[yy][bx:bx + HEADER_DOT] = shade
        x += HEADER_ADVANCE


def _stamp_digits(rows: list[bytearray], digits: str, x0: int, y0: int, rng: random.Random) -> None:
    h = len(rows)
    w = len(rows[0])
    for di, ch in enumerate(digits):
        shade = bytes([INK_SHADE + rng.randint(-4, 4)]) * DOT
        cx = x0 + di * (CELL_W + COL_GAP)
        for r, bits in enumerate(DIGIT_FONT[ch]):
            by = y0 + r * PITCH
            if by + DOT > h:
                continue
            for c, bit in enumerate(bits):
                if bit != "1":
                    continue
                bx = cx + c * PITCH
                if bx + DOT > w:
                    continue
                for yy in range(by, by + DOT):
                    rows[yy][bx:bx + DOT] = shade


def render_ticket(ticket: Ticket) -> list[bytearray]:
    """Render one narrow ticket strip as 8-bit grayscale rows."""
    rng = random.Random(ticket.render_seed)
    level = PAPER_LEVELS[ticket.render_seed % len(PAPER_LEVELS)]
    table = _paper_table(level)
    raw = rng.randbytes(STRIP_W * STRIP_H)
    rows = [
        bytearray(raw[y * STRIP_W:(y + 1) * STRIP_W].translate(table))
        for y in range(STRIP_H)
    ]

    _stamp_header(rows, STORE_ID, PAD, 8)
    _stamp_header(rows, BUSINESS_DATE, PAD, 8 + HEADER_LINE_H + 4)
    _stamp_header(rows, f"NO.{ticket.ticket_no}", PAD, 8 + 2 * (HEADER_LINE_H + 4))
    sep_y = HEADER_H - 6
    for x in range(PAD, STRIP_W - PAD):
        rows[sep_y][x] = SEPARATOR_SHADE

    ox = rng.randint(-1, 1)
    oy = rng.randint(-1, 1)
    for ri, amount in enumerate(ticket.digits):
        y0 = GRID_Y + ri * (CELL_H + ROW_GAP) + oy
        x0 = PAD + ox
        _stamp_digits(rows, amount, x0, y0, rng)
    return rows


def compose(left_rows: list[bytearray], right_rows: list[bytearray]) -> list[bytes]:
    """Impose two strips side by side into one wide scan (left | gutter | right)."""
    gutter = bytes([GUTTER_SHADE]) * GUTTER_W
    return [bytes(l) + gutter + bytes(r) for l, r in zip(left_rows, right_rows)]


def encode_png(rows) -> bytes:
    """Encode 8-bit grayscale rows as a PNG (stdlib only)."""
    height = len(rows)
    width = len(rows[0])
    raw = bytearray()
    for row in rows:
        raw.append(0)  # filter: none
        raw.extend(row)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
