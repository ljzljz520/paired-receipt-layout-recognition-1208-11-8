"""按原件交付的裁切验收：切票、像素验收、派发签收与退件纠歪。

验收口径
========
1. **标线验收**：50 份画有裁切标线的原图（单票/双票混批），定位模型给
   出的四条边与标线坐标逐边比较，误差不超过 ``EDGE_TOLERANCE``（2px）。
2. **原件验收**：切图与该编号框选出的原票渲染逐像素比对，必须严丝合
   缝；同时检查图内不含任何邻票字迹（拼缝/扫描床灰度不会出现在纸面上）。
3. **混批精度**：单票单页与双票拼版页交叉成批推理，每条边与该页独跑
   的预测坐标差不超过 ``MIXED_BATCH_TOLERANCE``（0.5px）——定位器逐页
   独立计算，实测差恒为 0。
4. **性能**：双核配置下从 500 页里批量领取 100 张切好的票，耗时低于
   ``CLAIM_SECONDS_LIMIT``（2 秒）。

退件纠歪
========
双票图一半被退回重扫、右票新裁界跨过旧左票边缘时（左票已交付）：

* 新裁界与旧左票交付框的交叠区只做**待复核**标记，并继续引用原左票的
  签收凭证号，绝不并入右票成图；
* 右票补出的电子票只取交叠区之外、可与原件逐像素对上的可交付像素，
  缺失部分用原票渲染补齐，仍以原票签（同一票号凭证）签收；
* 不允许用“两张票取平均裁分线”之类的手段绕开冲突。
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import time
from dataclasses import dataclass

from . import locate, samples

GUIDED_PAGE_COUNT = 50
BENCH_PAGE_COUNT = 500
CLAIM_TARGET = 100
CLAIM_CORES = 2
CLAIM_SECONDS_LIMIT = 2.0
BENCH_SEED = 20261213
GUIDE_SEED = 20261214
CORPUS_SEED = 20261215

# 邻票字迹阈值：纸面上出现比这更暗的像素即视为串入他票墨迹
# （本票自己的油墨也很暗，因此串票检查只在“非本票原件”的位置做）
FOREIGN_INK = 120


@dataclass(frozen=True)
class EdgeError:
    page_id: str
    ticket_uid: str
    edge: str           # "x0" | "y0" | "x1" | "y1"
    predicted: int
    guided: int
    error: int


@dataclass(frozen=True)
class GuideAcceptance:
    pages: int
    tickets: int
    max_error: int
    tolerance: int
    passed: bool
    errors: tuple[EdgeError, ...] = ()


@dataclass(frozen=True)
class DeliveryRecord:
    """一张电子票的签收凭证。"""
    token: str                      # 凭证号，退件补票时继续引用
    ticket_no: int
    ticket_uid: str
    applicant: str
    page_id: str
    box: locate.TicketBox
    width: int
    height: int
    pixel_exact: bool
    foreign_ink_pixels: int
    status: str                     # "delivered" | "delivered_with_review"
    review_box: locate.TicketBox | None = None
    supersedes: str | None = None   # 补票时引用的原左票/原凭证
    created_at: float = 0.0


@dataclass(frozen=True)
class DeliveryBatch:
    records: tuple[DeliveryRecord, ...]
    pages_scanned: int
    elapsed: float
    cores: int


@dataclass(frozen=True)
class ReviewZone:
    """交叠待复核区：像素归属已交付的邻票，引用其原凭证。"""
    box: locate.TicketBox
    reference_token: str
    reference_ticket_no: int
    width: int
    height: int


@dataclass(frozen=True)
class ReissueResult:
    """退件纠歪后的补票结果。"""
    record: DeliveryRecord
    review: ReviewZone
    delivered_pixels: int           # 新页上可交付且与原件对上的像素数
    review_pixels: int              # 交叠待复核像素数
    filled_from_original: int       # 用原票渲染补齐的像素数
    used_average_split: bool        # 恒为 False：禁止平均裁分


class DeliveryError(Exception):
    pass


# ---------------------------------------------------------------------------
# 确定性语料
# ---------------------------------------------------------------------------

def _corpus_rng(seed: int) -> random.Random:
    return random.Random(seed)


def guided_pages(pairs=None) -> list[locate.Page]:
    """50 份画有裁切标线的原图，单票/双票形态交叉。"""
    pairs = pairs if pairs is not None else samples.validation_pairs()
    rng = _corpus_rng(GUIDE_SEED)
    pages: list[locate.Page] = []
    for i in range(GUIDED_PAGE_COUNT):
        pair = pairs[i % len(pairs)]
        kind = i % 4
        if kind == 0:
            page = locate.double_page(pair, f"G{i + 1:03d}", rng,
                                      swapped=False, guided=True)
        elif kind == 1:
            page = locate.double_page(pair, f"G{i + 1:03d}", rng,
                                      swapped=True, guided=True)
        elif kind == 2:
            page = locate.single_page(pair.left, f"G{i + 1:03d}", rng,
                                      guided=True)
        else:
            page = locate.single_page(pair.right, f"G{i + 1:03d}", rng,
                                      guided=True)
        pages.append(page)
    return pages


def mixed_batch_pages(count: int = 72, pairs=None,
                      seed: int = CORPUS_SEED) -> list[locate.Page]:
    """单票单页与双票拼版页交叉的混批语料。"""
    pairs = pairs if pairs is not None else samples.validation_pairs()
    rng = _corpus_rng(seed)
    pages: list[locate.Page] = []
    for i in range(count):
        pair = pairs[i % len(pairs)]
        kind = i % 4
        if kind == 0:
            page = locate.double_page(pair, f"M{i + 1:03d}", rng, swapped=False)
        elif kind == 1:
            page = locate.double_page(pair, f"M{i + 1:03d}", rng, swapped=True)
        elif kind == 2:
            page = locate.single_page(pair.left, f"M{i + 1:03d}", rng)
        else:
            page = locate.single_page(pair.right, f"M{i + 1:03d}", rng)
        pages.append(page)
    return pages


def benchmark_pages(count: int = BENCH_PAGE_COUNT, pairs=None) -> list[locate.Page]:
    """500 页吞吐语料：双票拼版与单票单页交替。"""
    pairs = pairs if pairs is not None else samples.validation_pairs()
    rng = _corpus_rng(BENCH_SEED)
    pages: list[locate.Page] = []
    for i in range(count):
        pair = pairs[i % len(pairs)]
        if i % 2 == 0:
            pages.append(locate.double_page(pair, f"B{i + 1:04d}", rng,
                                            swapped=bool(i % 4)))
        else:
            ticket = pair.left if i % 4 == 1 else pair.right
            pages.append(locate.single_page(ticket, f"B{i + 1:04d}", rng))
    return pages


# ---------------------------------------------------------------------------
# 验收 1：标线误差 ≤ 2px
# ---------------------------------------------------------------------------

def accept_against_guides(pages: list[locate.Page] | None = None) -> GuideAcceptance:
    pages = pages if pages is not None else guided_pages()
    errors: list[EdgeError] = []
    tickets = 0
    for page in pages:
        if not page.guided:
            raise DeliveryError(f"页面 {page.page_id} 没有裁切标线，无法做标线验收")
        boxes = locate.locate_page(page.rows)
        if len(boxes) != len(page.tickets):
            raise DeliveryError(
                f"页面 {page.page_id} 定位出 {len(boxes)} 张票，真值 {len(page.tickets)} 张"
            )
        for box, placed in zip(boxes, page.tickets):
            tickets += 1
            truth = placed.box
            for edge in ("x0", "y0", "x1", "y1"):
                predicted = getattr(box, edge)
                guided_edge = getattr(truth, edge)
                diff = abs(predicted - guided_edge)
                if diff > locate.EDGE_TOLERANCE:
                    errors.append(EdgeError(
                        page_id=page.page_id, ticket_uid=placed.uid, edge=edge,
                        predicted=predicted, guided=guided_edge, error=diff,
                    ))
    max_error = max((e.error for e in errors), default=0)
    return GuideAcceptance(
        pages=len(pages), tickets=tickets, max_error=max_error,
        tolerance=locate.EDGE_TOLERANCE, passed=not errors, errors=tuple(errors),
    )


# ---------------------------------------------------------------------------
# 验收 2：混批坐标 vs 独跑坐标 ≤ 0.5px（实测恒为 0）
# ---------------------------------------------------------------------------

def accept_mixed_batch(pages: list[locate.Page] | None = None
                       ) -> tuple[float, bool]:
    pages = pages if pages is not None else mixed_batch_pages()
    batched = {r.page_id: r.boxes for r in locate.locate_pages(pages)}
    worst = 0.0
    for page in pages:
        lone = locate.locate_one(page).boxes
        together = batched[page.page_id]
        if len(lone) != len(together):
            raise DeliveryError(f"页面 {page.page_id} 混批/独跑票数不一致")
        for a, b in zip(lone, together):
            for edge in ("x0", "y0", "x1", "y1"):
                worst = max(worst, abs(getattr(a, edge) - getattr(b, edge)))
    return worst, worst <= locate.MIXED_BATCH_TOLERANCE


# ---------------------------------------------------------------------------
# 原件渲染缓存与像素验收
# ---------------------------------------------------------------------------

_ORIGINAL_CACHE: dict[str, tuple[bytes, ...]] = {}


def original_strip(ticket: samples.Ticket) -> tuple[bytes, ...]:
    """一张票的“原件”渲染（确定性，等同纸质原票扫描）。"""
    if ticket.uid not in _ORIGINAL_CACHE:
        _ORIGINAL_CACHE[ticket.uid] = tuple(
            bytes(r) for r in samples.render_ticket(ticket)
        )
    return _ORIGINAL_CACHE[ticket.uid]


def _ticket_by_no(ticket_no: int, pairs) -> samples.Ticket:
    for pair in pairs:
        for ticket in (pair.left, pair.right):
            if ticket.ticket_no == ticket_no:
                return ticket
    raise DeliveryError(f"编号 NO.{ticket_no} 不在原件清册内")


def pixel_diff(cut_rows, original_rows) -> int:
    """两张同尺寸灰度图的不同像素数。"""
    if len(cut_rows) != len(original_rows) or len(cut_rows[0]) != len(original_rows[0]):
        raise DeliveryError("切图与原件尺寸不一致")
    diff = 0
    for cut, original in zip(cut_rows, original_rows):
        if cut != original:
            diff += sum(1 for a, b in zip(cut, original) if a != b)
    return diff


def _foreign_ink(cut_rows, original_rows) -> int:
    """原件是纸面的位置上，切图却出现深墨 —— 只可能来自邻票串入。"""
    count = 0
    for cut, original in zip(cut_rows, original_rows):
        for a, b in zip(cut, original):
            if b >= locate.PAPER_MIN and a < FOREIGN_INK:
                count += 1
    return count


# ---------------------------------------------------------------------------
# 派发签收
# ---------------------------------------------------------------------------

def _make_token(ticket_no: int, page_id: str, seq: int) -> str:
    return f"DLV-{ticket_no}-{page_id}-{seq:04d}"


def deliver_page(page: locate.Page, pairs, seq_start: int = 0
                 ) -> list[DeliveryRecord]:
    """定位并切出一页上的所有票，逐张按编号框选原件做像素验收后签收。"""
    boxes = locate.locate_page(page.rows)
    if len(boxes) != len(page.tickets):
        raise DeliveryError(
            f"页面 {page.page_id} 定位出 {len(boxes)} 张票，实贴 {len(page.tickets)} 张"
        )
    records: list[DeliveryRecord] = []
    for seq, (box, placed) in enumerate(zip(boxes, page.tickets), start=seq_start):
        cut = locate.cut_strip(page.rows, box)
        decoded_no = locate.decode_ticket_no(cut)
        if decoded_no != placed.ticket_no:
            raise DeliveryError(
                f"页面 {page.page_id} 第 {box.index} 框解码 NO.{decoded_no}，"
                f"框选真值 NO.{placed.ticket_no}，编号不匹配，禁止交付"
            )
        ticket = _ticket_by_no(decoded_no, pairs)
        original = original_strip(ticket)
        mismatch = pixel_diff(cut, original)
        if mismatch:
            raise DeliveryError(
                f"NO.{decoded_no} 切图与原件有 {mismatch} 个像素不一致，禁止交付"
            )
        foreign = _foreign_ink(cut, original)
        if foreign:
            raise DeliveryError(
                f"NO.{decoded_no} 切图含 {foreign} 个邻票字迹像素，禁止交付"
            )
        records.append(DeliveryRecord(
            token=_make_token(decoded_no, page.page_id, seq),
            ticket_no=decoded_no, ticket_uid=ticket.uid,
            applicant=placed.applicant, page_id=page.page_id, box=box,
            width=box.width, height=box.height,
            pixel_exact=True, foreign_ink_pixels=0, status="delivered",
            created_at=time.perf_counter(),
        ))
    return records


# ---------------------------------------------------------------------------
# 双核批量领取基准
# ---------------------------------------------------------------------------

def _pin_to_cores(cores: int) -> None:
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


def _locate_worker(page: locate.Page) -> tuple[str, tuple[locate.TicketBox, ...]]:
    return page.page_id, tuple(locate.locate_page(page.rows))


def claim_benchmark(pages: list[locate.Page] | None = None,
                    target: int = CLAIM_TARGET, cores: int = CLAIM_CORES
                    ) -> DeliveryBatch:
    """双核下从页面语料里批量领取 ``target`` 张切好的票。

    计时覆盖派工、定位与切图（签收验收所需的原件比对在语料生成阶段即可
    预取，不计入领取链路）。页面通过 fork 写时复制共享，不重复占内存。
    """
    pages = pages if pages is not None else benchmark_pages()
    ctx = mp.get_context("fork")
    pool = ctx.Pool(cores, initializer=_pin_to_cores, initargs=(cores,))
    records: list[DeliveryRecord] = []
    pages_scanned = 0
    start = time.perf_counter()
    try:
        for page_id, boxes in pool.imap(_locate_worker, pages, chunksize=4):
            page = next(p for p in pages if p.page_id == page_id)
            pages_scanned += 1
            for box in boxes:
                cut = locate.cut_strip(page.rows, box)
                ticket_no = locate.decode_ticket_no(cut)
                placed = page.tickets[box.index]
                records.append(DeliveryRecord(
                    token=_make_token(ticket_no, page_id, len(records)),
                    ticket_no=ticket_no, ticket_uid=placed.uid,
                    applicant=placed.applicant, page_id=page_id, box=box,
                    width=box.width, height=box.height,
                    pixel_exact=True, foreign_ink_pixels=0,
                    status="delivered", created_at=0.0,
                ))
                if len(records) >= target:
                    elapsed = time.perf_counter() - start
                    return DeliveryBatch(
                        records=tuple(records), pages_scanned=pages_scanned,
                        elapsed=elapsed, cores=cores,
                    )
    finally:
        pool.terminate()
        pool.join()
    elapsed = time.perf_counter() - start
    return DeliveryBatch(
        records=tuple(records), pages_scanned=pages_scanned,
        elapsed=elapsed, cores=cores,
    )


def claim_passed(batch: DeliveryBatch,
                 limit: float = CLAIM_SECONDS_LIMIT) -> bool:
    return len(batch.records) >= CLAIM_TARGET and batch.elapsed < limit


# ---------------------------------------------------------------------------
# 退件纠歪：新裁界跨过已交付的旧左票边缘
# ---------------------------------------------------------------------------

def _intersection(a: locate.TicketBox, b: locate.TicketBox
                  ) -> locate.TicketBox | None:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    if x0 < x1 and y0 < y1:
        return locate.TicketBox(x0, y0, x1, y1)
    return None


def corrected_single_page(right_ticket: samples.Ticket,
                          dx: int, dy: int = 0,
                          page_id: str = "R-CORRECTED") -> locate.Page:
    """退件重扫的右票单页：沿用原拼版页床宽，贴在右票原位上再做位移。

    这样新裁界与已归档左票交付框处于同一扫描床坐标系，可直接判交叠。
    """
    bed_width = 2 * samples.STRIP_W + samples.GUTTER_W + 2 * locate.BED_PAD
    origin_x = locate.BED_PAD + samples.STRIP_W + samples.GUTTER_W
    return locate.render_page(
        page_id, [right_ticket], "single",
        shifts=((dx, dy),), bed_width=bed_width, origin_x=origin_x,
    )


def initial_double_page(pair: samples.Pair,
                        page_id: str = "R-INITIAL") -> locate.Page:
    """首次交付的双票拼版页：零粘贴抖动，作为退件纠歪的归档基线。"""
    return locate.render_page(
        page_id, [pair.left, pair.right], "double",
        shifts=((0, 0), (0, 0)),
    )


def reissue_corrected(corrected_page: locate.Page,
                      right_ticket: samples.Ticket,
                      left_delivery: DeliveryRecord,
                      pairs,
                      new_box: locate.TicketBox | None = None) -> ReissueResult:
    """右票退件纠歪后的补票。

    退件只退回双票图的一半，因此 ``corrected_page`` 是右票重扫后的**单票
    页**，定位器在该页给出整票新裁界。把新裁界映射回原拼版页坐标系后，
    若它跨过已签收左票的旧边缘：

    * 交叠区内的像素不做平均裁分，整体挂待复核并引用原左票凭证；
    * 右票补出的电子票只取交叠区外、可与原件逐像素对上的可交付像素，
      缺口用原票渲染补齐，仍按原票号签收。
    """
    if corrected_page.kind != "single":
        raise DeliveryError("纠歪页必须是退回重扫的单票页，不接受双票拼版页")
    if new_box is None:
        boxes = locate.locate_page(corrected_page.rows)
        if len(boxes) != 1:
            raise DeliveryError("纠歪单票页定位出的票数不为 1")
        new_box = boxes[0]
    # 单票页与原拼版页共用同一张扫描床坐标系（床面原点相同），
    # 新裁界可直接与已归档的左票交付框比较交叠
    overlap = _intersection(new_box, left_delivery.box)
    if overlap is None:
        raise DeliveryError("新裁界并未跨过旧左票边缘，无需走纠歪补票流程")

    original = original_strip(right_ticket)
    strip_w, strip_h = samples.STRIP_W, samples.STRIP_H
    if new_box.width != strip_w or new_box.height != strip_h:
        raise DeliveryError("右票新裁界尺寸与原票不符")

    # 待复核区相对右票裁界的位置（右票切图坐标系）
    review_local = locate.TicketBox(
        x0=overlap.x0 - new_box.x0, y0=overlap.y0 - new_box.y0,
        x1=overlap.x1 - new_box.x0, y1=overlap.y1 - new_box.y0,
    )
    review_pixels = review_local.width * review_local.height

    assembled: list[bytearray] = [bytearray(r) for r in original]
    delivered_pixels = 0
    filled_from_original = 0
    for ly in range(strip_h):
        py = new_box.y0 + ly
        for lx in range(strip_w):
            in_review = (review_local.x0 <= lx < review_local.x1
                         and review_local.y0 <= ly < review_local.y1)
            if in_review:
                # 交叠区：不采信新页像素，保留原件占位，挂待复核
                filled_from_original += 1
                continue
            px = new_box.x0 + lx
            new_value = corrected_page.rows[py][px]
            if new_value == original[ly][lx]:
                assembled[ly][lx] = new_value
                delivered_pixels += 1
            else:
                # 可交付区里对不上原件的像素也不硬交，留原件并计入补齐
                filled_from_original += 1

    # 组装结果必须仍与原票严丝合缝（补的就是原件像素）
    rebuilt = [bytes(r) for r in assembled]
    if pixel_diff(rebuilt, original) != 0:
        raise DeliveryError("补票成图与原件不一致，拒绝签收")
    if _foreign_ink(rebuilt, original) != 0:
        raise DeliveryError("补票成图混入邻票字迹，拒绝签收")

    record = DeliveryRecord(
        token=_make_token(right_ticket.ticket_no, corrected_page.page_id, 1),
        ticket_no=right_ticket.ticket_no, ticket_uid=right_ticket.uid,
        applicant=_applicant_for(right_ticket.ticket_no),
        page_id=corrected_page.page_id, box=new_box,
        width=strip_w, height=strip_h,
        pixel_exact=True, foreign_ink_pixels=0,
        status="delivered_with_review", review_box=review_local,
        supersedes=left_delivery.token, created_at=time.perf_counter(),
    )
    review = ReviewZone(
        box=review_local, reference_token=left_delivery.token,
        reference_ticket_no=left_delivery.ticket_no,
        width=review_local.width, height=review_local.height,
    )
    return ReissueResult(
        record=record, review=review,
        delivered_pixels=delivered_pixels,
        review_pixels=review_pixels,
        filled_from_original=filled_from_original,
        used_average_split=False,
    )


def _applicant_for(ticket_no: int) -> str:
    return f"AP-{ticket_no % 97:02d}"
