"""HTTP workbench server (stdlib only).

Endpoints
---------
GET  /                     the workbench page
GET  /api/state            corpus summary + current models
POST /api/train            run a 3-round plan ("central" or "parallel")
POST /api/read             read both halves of a composed scan
POST /api/compose          build a scan from a pair and a layout, for preview
GET  /img/pair/<id>.png    composed scan (query: layout=original|swapped)

裁切验收（按原件交付）
POST /api/crop/locate      单票/双票混批定位，返回每张票的四条裁切边
POST /api/crop/guides      50 份标线原图的逐边误差验收（容差 2px）
POST /api/crop/mixed       混批推理 vs 单页独跑的坐标偏差（容差 0.5px）
POST /api/crop/deliver     定位、切图、编号解码、逐像素验收后签收派发
POST /api/crop/reissue     退件纠歪补票：交叠区挂复核并引用原左票凭证
POST /api/crop/benchmark   双核 500 页批量领取 100 张（限时 2s）
GET  /img/page/<id>.png    扫描床页面（查询参数 guide=1 带标线）

Models are held in memory.  Two reference models are trained lazily:
``central`` (single process) and ``parallel`` (two seats).  The reader used by
the UI is the parallel one.
"""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import crop, locate
from . import model as model_mod
from . import samples, training, validation

_LOCK = threading.Lock()
_STATE: dict = {
    "central": None,
    "parallel": None,
    "runs": {},
    "swap": None,
    "throughput": None,
    "crop": {"deliveries": {}, "last_reissue": None},
}


def _pair_by_id(pair_id: int) -> samples.Pair:
    for pair in samples.validation_pairs():
        if pair.pair_id == pair_id:
            return pair
    raise KeyError(pair_id)


# ---- 裁切验收页面缓存（确定性生成，按 page_id 复用） --------------------------
_PAGE_CACHE: dict[str, locate.Page] = {}


def _crop_page(pair_id: int, kind: str, guided: bool,
               page_id: str | None = None) -> locate.Page:
    pair = _pair_by_id(pair_id)
    if page_id is None:
        page_id = f"P{pair_id:02d}-{kind}" + ("-G" if guided else "")
    if page_id not in _PAGE_CACHE:
        import random
        rng = random.Random(9000 + pair_id * 7 + hash(kind) % 101)
        if kind == "double":
            page = locate.double_page(pair, page_id, rng, guided=guided)
        elif kind == "double-swapped":
            page = locate.double_page(pair, page_id, rng,
                                      swapped=True, guided=guided)
        elif kind == "single-left":
            page = locate.single_page(pair.left, page_id, rng, guided=guided)
        elif kind == "single-right":
            page = locate.single_page(pair.right, page_id, rng, guided=guided)
        else:
            raise ValueError(f"unknown page kind: {kind}")
        _PAGE_CACHE[page_id] = page
    return _PAGE_CACHE[page_id]


def _box_payload(box: locate.TicketBox) -> dict:
    return {"x0": box.x0, "y0": box.y0, "x1": box.x1, "y1": box.y1,
            "width": box.width, "height": box.height, "index": box.index}


def _serialize_locate(page: locate.Page) -> dict:
    result = locate.locate_one(page)
    return {
        "page_id": page.page_id,
        "kind": page.kind,
        "width": page.width,
        "height": page.height,
        "guided": page.guided,
        "boxes": [_box_payload(b) for b in result.boxes],
        "truth": [
            {"uid": t.uid, "ticket_no": t.ticket_no,
             "applicant": t.applicant, "box": _box_payload(t.box)}
            for t in page.tickets
        ],
    }


def _serialize_delivery(records) -> dict:
    return {
        "records": [
            {
                "token": r.token, "ticket_no": r.ticket_no,
                "ticket_uid": r.ticket_uid, "applicant": r.applicant,
                "page_id": r.page_id, "box": _box_payload(r.box),
                "width": r.width, "height": r.height,
                "pixel_exact": r.pixel_exact,
                "foreign_ink_pixels": r.foreign_ink_pixels,
                "status": r.status,
                "review_box": _box_payload(r.review_box) if r.review_box else None,
                "supersedes": r.supersedes,
            }
            for r in records
        ],
    }


def _composed(pair: samples.Pair, layout: str):
    left = samples.render_ticket(pair.left)
    right = samples.render_ticket(pair.right)
    if layout == "swapped":
        return samples.compose(right, left), (pair.right, pair.left)
    return samples.compose(left, right), (pair.left, pair.right)


def _run_plan(plan: str) -> dict:
    result = training.run_training(plan=plan)
    _STATE[plan] = result
    _STATE["runs"][plan] = {
        "plan": plan,
        "elapsed": result.elapsed,
        "rounds": [
            {"round": r.round, "loss": r.loss, "accuracy": r.accuracy,
             "seconds": r.seconds}
            for r in result.rounds
        ],
    }
    return _STATE["runs"][plan]


def _ensure_models() -> None:
    if _STATE["central"] is None:
        _run_plan("central")
    if _STATE["parallel"] is None:
        _run_plan("parallel")


def _swap_payload() -> dict:
    check = _STATE.get("swap")
    if check is None:
        return {"ready": False}
    worst = sorted(check.scores, key=lambda s: s.delta, reverse=True)[:6]
    return {
        "ready": True,
        "tolerance": check.tolerance,
        "max_delta": check.max_delta,
        "passed": check.passed,
        "regions": check.regions,
        "tickets": len(check.scores),
        "worst": [
            {"pair_id": s.pair_id, "side": s.side_label, "ticket": s.ticket_uid,
             "layout": s.layout, "central": s.central, "parallel": s.parallel,
             "delta": s.delta}
            for s in worst
        ],
    }


def _serialize_read(pair: samples.Pair, layout: str) -> dict:
    model = model_mod.DigitModel(_STATE["parallel"].weights)
    comp, order = _composed(pair, layout)
    halves = []
    for side in (0, 1):
        region = validation.half(comp, side)
        read = model.read_region(region, side)
        truth = order[side]
        halves.append({
            "side": side,
            "label": "左半" if side == 0 else "右半",
            "digits": list(read.digits),
            "confidences": [round(c, 4) for c in read.confidences],
            "total_confidence": round(read.total_confidence, 4),
            "ticket_no": truth.ticket_no,
            "correct": read.digits == truth.digits,
            "subtotal": int(read.digits[-1]) if read.digits[-1].isdigit() else None,
            "expected_subtotal": truth.subtotal,
        })
    return {
        "pair_id": pair.pair_id,
        "layout": layout,
        "width": samples.COMP_W,
        "height": samples.COMP_H,
        "strip_width": samples.STRIP_W,
        "gutter": samples.GUTTER_W,
        "halves": halves,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "SoloWorkbench/1.0"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/" or path == "/index.html":
                body = _INDEX_HTML.encode("utf-8")
                self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
                return
            if path == "/api/state":
                with _LOCK:
                    _ensure_models()
                    pairs = samples.validation_pairs()
                    self._json(HTTPStatus.OK, {
                        "pairs": [
                            {"pair_id": p.pair_id, "left": p.left.label,
                             "right": p.right.label}
                            for p in pairs
                        ],
                        "training_pairs": len(samples.training_pairs()),
                        "validation_pairs": len(pairs),
                        "date": samples.BUSINESS_DATE,
                        "store": samples.STORE_ID,
                        "runs": _STATE["runs"],
                        "swap": _swap_payload(),
                        "throughput": _STATE["throughput"],
                        "tolerance": validation.TOLERANCE,
                        "rps_target": validation.MIN_REGIONS_PER_SEC,
                        "crop": {
                            "edge_tolerance": locate.EDGE_TOLERANCE,
                            "mixed_batch_tolerance": locate.MIXED_BATCH_TOLERANCE,
                            "guided_pages": crop.GUIDED_PAGE_COUNT,
                            "bench_pages": crop.BENCH_PAGE_COUNT,
                            "claim_target": crop.CLAIM_TARGET,
                            "claim_cores": crop.CLAIM_CORES,
                            "claim_seconds_limit": crop.CLAIM_SECONDS_LIMIT,
                        },
                    })
                return
            if path.startswith("/img/pair/"):
                name = path.rsplit("/", 1)[-1]
                pair_id = int(name.split(".")[0])
                layout = parse_qs(parsed.query).get("layout", ["original"])[0]
                pair = _pair_by_id(pair_id)
                comp, _ = _composed(pair, layout)
                png = samples.encode_png(comp)
                self._send(HTTPStatus.OK, png, "image/png")
                return
            if path.startswith("/img/page/"):
                query = parse_qs(parsed.query)
                pair_id = int(query.get("pair", ["1"])[0])
                kind = query.get("kind", ["double"])[0]
                guided = query.get("guide", ["0"])[0] == "1"
                page = _crop_page(pair_id, kind, guided)
                self._send(HTTPStatus.OK, samples.encode_png(page.rows),
                           "image/png")
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as exc:  # noqa: BLE001 - report to client
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        payload = {}
        if length:
            payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            if parsed.path == "/api/train":
                plan = payload.get("plan", "central")
                with _LOCK:
                    self._json(HTTPStatus.OK, _run_plan(plan))
                return
            if parsed.path == "/api/read":
                pair_id = int(payload["pair_id"])
                layout = payload.get("layout", "original")
                with _LOCK:
                    _ensure_models()
                    pair = _pair_by_id(pair_id)
                    self._json(HTTPStatus.OK, _serialize_read(pair, layout))
                return
            if parsed.path == "/api/validate":
                with _LOCK:
                    _ensure_models()
                    check = validation.run_swap_check(
                        _STATE["central"].weights, _STATE["parallel"].weights
                    )
                    _STATE["swap"] = check
                    self._json(HTTPStatus.OK, _swap_payload())
                return
            if parsed.path == "/api/benchmark":
                seconds = float(payload.get("seconds", 2.0))
                with _LOCK:
                    _ensure_models()
                    bench = validation.benchmark_throughput(
                        _STATE["parallel"].weights, seconds=seconds
                    )
                    _STATE["throughput"] = bench
                    self._json(HTTPStatus.OK, bench)
                return
            if parsed.path == "/api/crop/locate":
                pair_id = int(payload.get("pair_id", 1))
                kind = payload.get("kind", "double")
                guided = bool(payload.get("guided", False))
                with _LOCK:
                    page = _crop_page(pair_id, kind, guided)
                    self._json(HTTPStatus.OK, _serialize_locate(page))
                return
            if parsed.path == "/api/crop/guides":
                with _LOCK:
                    acceptance = crop.accept_against_guides()
                    self._json(HTTPStatus.OK, {
                        "pages": acceptance.pages,
                        "tickets": acceptance.tickets,
                        "max_error": acceptance.max_error,
                        "tolerance": acceptance.tolerance,
                        "passed": acceptance.passed,
                        "errors": [
                            {"page_id": e.page_id, "ticket_uid": e.ticket_uid,
                             "edge": e.edge, "predicted": e.predicted,
                             "guided": e.guided, "error": e.error}
                            for e in acceptance.errors
                        ],
                    })
                return
            if parsed.path == "/api/crop/mixed":
                with _LOCK:
                    worst, passed = crop.accept_mixed_batch()
                    self._json(HTTPStatus.OK, {
                        "max_delta": worst,
                        "tolerance": locate.MIXED_BATCH_TOLERANCE,
                        "passed": passed,
                    })
                return
            if parsed.path == "/api/crop/deliver":
                pair_id = int(payload.get("pair_id", 1))
                kind = payload.get("kind", "double")
                with _LOCK:
                    page = _crop_page(pair_id, kind, guided=False)
                    records = crop.deliver_page(
                        page, samples.validation_pairs(),
                        seq_start=len(_STATE["crop"]["deliveries"]),
                    )
                    for record in records:
                        _STATE["crop"]["deliveries"][record.token] = record
                    self._json(HTTPStatus.OK, _serialize_delivery(records))
                return
            if parsed.path == "/api/crop/reissue":
                pair_id = int(payload.get("pair_id", 1))
                dx = int(payload.get("dx", -(samples.GUTTER_W + 5)))
                with _LOCK:
                    pair = _pair_by_id(pair_id)
                    old_page = crop.initial_double_page(
                        pair, page_id=f"P{pair_id:02d}-double")
                    old_records = crop.deliver_page(
                        old_page, samples.validation_pairs(),
                        seq_start=len(_STATE["crop"]["deliveries"]),
                    )
                    left_delivery = next(
                        r for r in old_records
                        if r.ticket_no == pair.left.ticket_no
                    )
                    corrected = crop.corrected_single_page(
                        pair.right, dx=dx,
                        page_id=f"P{pair_id:02d}-corrected",
                    )
                    result = crop.reissue_corrected(
                        corrected, pair.right, left_delivery,
                        samples.validation_pairs(),
                    )
                    _STATE["crop"]["last_reissue"] = result
                    payload_out = _serialize_delivery([result.record])
                    payload_out["review"] = {
                        "box": _box_payload(result.review.box),
                        "reference_token": result.review.reference_token,
                        "reference_ticket_no": result.review.reference_ticket_no,
                        "width": result.review.width,
                        "height": result.review.height,
                    }
                    payload_out["pixel_ledger"] = {
                        "delivered": result.delivered_pixels,
                        "review": result.review_pixels,
                        "filled_from_original": result.filled_from_original,
                        "used_average_split": result.used_average_split,
                    }
                    self._json(HTTPStatus.OK, payload_out)
                return
            if parsed.path == "/api/crop/benchmark":
                with _LOCK:
                    batch = crop.claim_benchmark()
                    self._json(HTTPStatus.OK, {
                        "claimed": len(batch.records),
                        "pages_scanned": batch.pages_scanned,
                        "seconds": round(batch.elapsed, 4),
                        "cores": batch.cores,
                        "limit_seconds": crop.CLAIM_SECONDS_LIMIT,
                        "target": crop.CLAIM_TARGET,
                        "passed": crop.claim_passed(batch),
                    })
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as exc:  # noqa: BLE001
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def _index_html() -> str:
    from pathlib import Path
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


_INDEX_HTML = ""


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    global _INDEX_HTML
    _INDEX_HTML = _index_html()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"workbench listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
