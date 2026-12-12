"""票面定位：在扫描床页面上批量找出每张票的四条裁切边。

页面有两种形态，混在同一批推理里：

* 双票拼版页 —— 两张窄条票夹一条拼缝并排躺在深色扫描床上；
* 单票单页   —— 一张窄条票躺在同一张扫描床上。

定位器是纯像素投影模型：纸面灰度落在固定区间内（扫描床太暗、裁切标线
太亮，都不会被当成纸），先按列投影切出纸面带，再在每个带内按行投影切
出上下边。每个页面的计算只依赖该页自身像素，因此：

* 单页独跑与混批推理得到的坐标逐像素相同（天然 0 偏差，远严於半像素
  容差）；
* 不使用任何“两张票取中点/平均裁分”的假设，退件纠歪后的新裁界直接由
  新页面的投影给出。

50 份画有裁切标线的原图上，四条边相对标线的误差不超过
``EDGE_TOLERANCE``（2 像素）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from . import samples

# ---- 扫描床几何（像素） -------------------------------------------------------
BED_SHADE = 18
BED_PAD = 10
GUIDE_SHADE = 255
GUIDE_INSET = 3          # 标线画在纸边外侧 3px 的床面上
PAPER_MIN = 210          # 纸面灰度下界：扫描床(18)/拼缝(205)低于此值
PAPER_MAX = 252          # 纸面上界：白色标线(255)高于此值，不会被当成纸
PROFILE_SAMPLE_TARGET = 120   # 每条投影轴上的采样行数/列数
BAND_MERGE_GAP = 4
EDGE_TOLERANCE = 2       # 实测标线验收容差（像素）
MIXED_BATCH_TOLERANCE = 0.5   # 混批 vs 独跑的坐标容差（像素）

# ---- 表头 NO. 编号的字距（复用 samples 的 5x7 字形） --------------------------
_NO_GLYPHS_SKIPPED = 3   # "N"、"O"、"." 三个字形后才是四位编号
_HEADER_INK = 120


@dataclass(frozen=True)
class TicketBox:
    """一张票在页面坐标系里的四条裁切边（左、上、右、下）。"""
    x0: int
    y0: int
    x1: int
    y1: int
    index: int = 0          # 页面内从左到右的序号

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1


@dataclass(frozen=True)
class Page:
    """一张扫描床页面：灰度行 + 每只票框的真值（编号、标线坐标）。"""
    page_id: str
    kind: str               # "double" | "single"
    rows: tuple[bytes, ...]
    tickets: tuple["PlacedTicket", ...]
    guided: bool = False

    @property
    def width(self) -> int:
        return len(self.rows[0])

    @property
    def height(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class PlacedTicket:
    uid: str
    ticket_no: int
    box: TicketBox          # 粘贴真值 / 标线位置
    applicant: str


@dataclass(frozen=True)
class LocatedTicket:
    page_id: str
    index: int
    box: TicketBox
    ticket_no: int | None = None     # 由表头解码，未解码时为 None


@dataclass(frozen=True)
class LocationResult:
    page_id: str
    boxes: tuple[TicketBox, ...]


# ---------------------------------------------------------------------------
# 页面生成（确定性：粘贴抖动来自固定种子）
# ---------------------------------------------------------------------------

def _applicant_for(ticket_no: int) -> str:
    return f"AP-{ticket_no % 97:02d}"


def render_page(page_id: str, tickets: list[samples.Ticket],
                kind: str, rng: random.Random | None = None,
                guided: bool = False,
                shifts: tuple[tuple[int, int], ...] | None = None,
                bed_width: int | None = None,
                origin_x: int = BED_PAD) -> Page:
    """把一张或两张票贴到深色扫描床上，返回带真值的页面。

    ``tickets`` 的顺序即页面上从左到右的摆放顺序。默认每张票粘贴时有
    [-2, 2] 像素的确定性平移抖动，模拟重新扫描时的纠歪位移；传入
    ``shifts`` 可显式指定每张票的 (dx, dy)（退件纠歪场景用）。

    ``bed_width`` 显式指定扫描床宽（默认按票数自适应）；退件重扫半张时
    传入与原拼版页相同的床宽，并用 ``origin_x`` 指定重贴位置，使新旧裁
    界落在同一坐标系里可直接比较。
    """
    rendered = [samples.render_ticket(t) for t in tickets]
    n = len(rendered)
    if bed_width is None:
        bed_width = (n * samples.STRIP_W + (n - 1) * samples.GUTTER_W
                     + 2 * BED_PAD)
    height = samples.STRIP_H + 2 * BED_PAD
    rows = [bytearray([BED_SHADE]) * bed_width for _ in range(height)]

    if shifts is not None and len(shifts) != n:
        raise ValueError("shifts 数量与票数不一致")
    placed: list[PlacedTicket] = []
    cursor = origin_x
    for i, (ticket, strip) in enumerate(zip(tickets, rendered)):
        dx, dy = shifts[i] if shifts is not None else (
            rng.randint(-2, 2), rng.randint(-2, 2))
        x0 = cursor + dx
        y0 = BED_PAD + dy
        for yy, srow in enumerate(strip):
            rows[y0 + yy][x0:x0 + samples.STRIP_W] = srow
        box = TicketBox(x0, y0, x0 + samples.STRIP_W, y0 + samples.STRIP_H, i)
        placed.append(PlacedTicket(
            uid=ticket.uid, ticket_no=ticket.ticket_no, box=box,
            applicant=_applicant_for(ticket.ticket_no),
        ))
        cursor += samples.STRIP_W + (samples.GUTTER_W if n == 2 else 0)

    if guided:
        for placed_ticket in placed:
            _draw_guides(rows, placed_ticket.box)

    return Page(
        page_id=page_id, kind=kind, rows=tuple(bytes(r) for r in rows),
        tickets=tuple(placed), guided=guided,
    )


def _draw_guides(rows: list[bytearray], box: TicketBox) -> None:
    """标线画在纸边外侧的床面上，不污染任何交付像素。"""
    for xx in range(box.x0, box.x1):
        rows[box.y0 - GUIDE_INSET][xx] = GUIDE_SHADE
        rows[box.y1 + GUIDE_INSET - 1][xx] = GUIDE_SHADE
    for yy in range(box.y0, box.y1):
        rows[yy][box.x0 - GUIDE_INSET] = GUIDE_SHADE
        rows[yy][box.x1 + GUIDE_INSET - 1] = GUIDE_SHADE


def double_page(pair: samples.Pair, page_id: str, rng: random.Random,
                swapped: bool = False, guided: bool = False) -> Page:
    tickets = [pair.right, pair.left] if swapped else [pair.left, pair.right]
    return render_page(page_id, tickets, "double", rng, guided)


def single_page(ticket: samples.Ticket, page_id: str, rng: random.Random,
                guided: bool = False) -> Page:
    return render_page(page_id, [ticket], "single", rng, guided)


# ---------------------------------------------------------------------------
# 定位模型
# ---------------------------------------------------------------------------

def _paper_bands(flags: list[bool], merge_gap: int) -> list[tuple[int, int]]:
    """把布尔投影里连续为真的区段合并成 (起, 止) 带。"""
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(len(flags) + 1):
        on = i < len(flags) and flags[i]
        if on and start is None:
            start = i
        elif not on and start is not None:
            if bands and start - bands[-1][1] < merge_gap:
                bands[-1] = (bands[-1][0], i)
            else:
                bands.append((start, i))
            start = None
    return bands


def _column_profile(rows) -> tuple[list[int], int]:
    height = len(rows)
    width = len(rows[0])
    step = max(1, height // PROFILE_SAMPLE_TARGET)
    profile = [0] * width
    sampled = 0
    for y in range(0, height, step):
        row = rows[y]
        sampled += 1
        for x in range(width):
            profile[x] += PAPER_MIN <= row[x] < PAPER_MAX
    return profile, sampled


def _row_profile(rows, x0: int, x1: int) -> tuple[list[int], int]:
    height = len(rows)
    step = max(1, (x1 - x0) // PROFILE_SAMPLE_TARGET)
    profile = [0] * height
    sampled = 0
    for x in range(x0, x1, step):
        sampled += 1
        for y in range(height):
            profile[y] += PAPER_MIN <= rows[y][x] < PAPER_MAX
    return profile, sampled


def locate_page(rows) -> list[TicketBox]:
    """算出页面上每张票的四条边，按从左到右返回。

    结果只由本页像素决定：同一页面无论单独推理还是夹在混批里，返回的
    坐标完全一致。
    """
    height = len(rows)
    width = len(rows[0])
    col_profile, col_sampled = _column_profile(rows)
    col_threshold = col_sampled * 0.35
    col_flags = [count >= col_threshold for count in col_profile]
    x_bands = _paper_bands(col_flags, max(BAND_MERGE_GAP, samples.GUTTER_W // 2))

    boxes: list[TicketBox] = []
    for index, (x0, x1) in enumerate(x_bands):
        row_profile, row_sampled = _row_profile(rows, x0, x1)
        row_threshold = row_sampled * 0.35
        row_flags = [count >= row_threshold for count in row_profile]
        y_bands = _paper_bands(row_flags, BAND_MERGE_GAP)
        if not y_bands:
            continue
        y0, y1 = max(y_bands, key=lambda b: b[1] - b[0])
        boxes.append(TicketBox(x0=x0, y0=y0, x1=x1, y1=y1, index=index))
    boxes.sort(key=lambda b: b.x0)
    return [TicketBox(b.x0, b.y0, b.x1, b.y1, i) for i, b in enumerate(boxes)]


def locate_pages(pages: list[Page]) -> list[LocationResult]:
    """批量定位入口：逐页独立计算，无跨页状态、无平均裁分。"""
    return [
        LocationResult(page.page_id, tuple(locate_page(page.rows)))
        for page in pages
    ]


def locate_one(page: Page) -> LocationResult:
    """单页独跑入口，与 :func:`locate_pages` 中的同页结果逐像素相同。"""
    return LocationResult(page.page_id, tuple(locate_page(page.rows)))


# ---------------------------------------------------------------------------
# 表头 NO. 编号解码：模板匹配，保证“领走的图 == 编号框选出的原票”
# ---------------------------------------------------------------------------

def _first_ink(rows, x_min: int, x_max: int, y_min: int, y_max: int):
    for y in range(y_min, y_max):
        row = rows[y]
        for x in range(x_min, x_max):
            if row[x] < _HEADER_INK:
                return x, y
    return None


def decode_ticket_no(strip_rows) -> int:
    """从切出的窄条票上解码 ``NO.`` 后的四位编号。

    按 5x7 表头字形做逐像素模板相关，取相关最高的数字；不依赖票在页面
    上的位置，单票页和拼版页切出来的同一张票结果一致。
    """
    line_y0 = 8 + 2 * (samples.HEADER_LINE_H + 4)
    origin = _first_ink(
        strip_rows, 0, len(strip_rows[0]),
        line_y0, line_y0 + samples.HEADER_LINE_H,
    )
    if origin is None:
        raise ValueError("表头编号区无字迹")
    line_x, line_y = origin
    digit_x = line_x + _NO_GLYPHS_SKIPPED * samples.HEADER_ADVANCE

    digits: list[str] = []
    for _ in range(samples.DIGITS_PER_AMOUNT):
        best_ch = None
        best_score = -1
        for ch, pattern in samples.DIGIT_FONT.items():
            score = 0
            for r, bits in enumerate(pattern):
                for c, bit in enumerate(bits):
                    sx = digit_x + c * samples.HEADER_PITCH
                    sy = line_y + r * samples.HEADER_PITCH
                    is_ink = strip_rows[sy][sx] < _HEADER_INK
                    if (bit == "1") == is_ink:
                        score += 1
            if score > best_score:
                best_score = score
                best_ch = ch
        digits.append(best_ch)
        digit_x += samples.HEADER_ADVANCE
    return int("".join(digits))


def cut_strip(rows, box: TicketBox):
    """按四条边切出窄条票，保留完整纸边（边内像素原样交付）。"""
    return [row[box.x0:box.x1] for row in rows[box.y0:box.y1]]
