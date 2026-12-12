"""HTTP workbench server (stdlib only).

Endpoints
---------
GET  /                     the workbench page
GET  /api/state            corpus summary + current models
POST /api/train            run a 3-round plan ("central" or "parallel")
POST /api/read             read both halves of a composed scan
POST /api/compose          build a scan from a pair and a layout, for preview
GET  /img/pair/<id>.png    composed scan (query: layout=original|swapped)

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

from . import model as model_mod
from . import samples, training, validation

_LOCK = threading.Lock()
_STATE: dict = {
    "central": None,
    "parallel": None,
    "runs": {},
    "swap": None,
    "throughput": None,
}


def _pair_by_id(pair_id: int) -> samples.Pair:
    for pair in samples.validation_pairs():
        if pair.pair_id == pair_id:
            return pair
    raise KeyError(pair_id)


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
