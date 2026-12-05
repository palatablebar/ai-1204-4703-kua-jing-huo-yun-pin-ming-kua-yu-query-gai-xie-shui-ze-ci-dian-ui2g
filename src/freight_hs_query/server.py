"""基于标准库 ThreadingHTTPServer 的报关改写与税则纪元 API 服务。"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import parse_qs, urlparse

from freight_hs_query.bilingual_expand.contracts import ExpansionConfig
from freight_hs_query.cli import FreightHsRuntime
from freight_hs_query.effective_epoch.contracts import (
    EpochNotFoundError,
    EpochOverlapConflictError,
    InvalidEpochWindowError,
    StaleVersionError,
)

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "服务健康检查与活跃税则纪元探针"},
    {"method": "GET", "path": "/routes", "summary": "列出全部 HTTP JSON 路由"},
    {"method": "POST", "path": "/api/rewrite", "summary": "报关品名切分、双语扩展、HS 融合排序与校准拒识（支持预填税号/重量/电压）"},
    {"method": "GET", "path": "/api/epochs", "summary": "查询全部税则纪元及版本状态"},
    {"method": "POST", "path": "/api/epochs", "summary": "登记新税则纪元并检测生效窗重叠"},
    {"method": "POST", "path": "/api/epochs/activate", "summary": "带乐观锁版本号激活税则纪元"},
    {"method": "POST", "path": "/api/epochs/rollback", "summary": "带乐观锁回滚至历史税则纪元"},
    {"method": "GET", "path": "/api/traces", "summary": "分页检索持久化报关追踪单及一致性汇总"},
    {"method": "GET", "path": "/api/traces/{trace_id}", "summary": "按追踪单号获取完整跨模块传播证明"},
    {"method": "GET", "path": "/api/cache/stats", "summary": "查询扩展词图版本化缓存命中与分布统计"},
)


def dispatch_request(
    runtime: FreightHsRuntime,
    method: str,
    raw_path: str,
    body: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """无网络依赖的纯函数路由分发器，供 ThreadingHTTPServer 与单测共用。"""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    payload = body or {}
    verb = method.upper()

    if verb == "GET" and path == "/healthz":
        active_row = runtime.vault.get_active_epoch_row()
        return HTTPStatus.OK, {
            "status": "ok",
            "journal_mode": runtime.vault.journal_mode(),
            "active_epoch_id": active_row["epoch_id"] if active_row else None,
            "active_lock_version": active_row["lock_version"] if active_row else None,
        }

    if verb == "GET" and path == "/routes":
        return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}

    if verb == "GET" and path == "/api/epochs":
        epochs = [ep.to_dict() for ep in runtime.epoch_service.list_epochs()]
        return HTTPStatus.OK, {"epochs": epochs, "count": len(epochs)}

    if verb == "POST" and path == "/api/epochs":
        required = ("epoch_id", "label", "effective_from")
        missing = [k for k in required if not payload.get(k)]
        if missing:
            return HTTPStatus.BAD_REQUEST, {"error": f"Missing required fields: {', '.join(missing)}"}
        try:
            reg = runtime.epoch_service.register_epoch(
                epoch_id=str(payload["epoch_id"]),
                label=str(payload["label"]),
                effective_from=str(payload["effective_from"]),
                effective_until=payload.get("effective_until"),
                notes=str(payload.get("notes", "")),
                initial_status=str(payload.get("initial_status", "STAGED")),
            )
            status_code = HTTPStatus.CONFLICT if reg.has_conflict else HTTPStatus.CREATED
            return status_code, reg.to_dict()
        except InvalidEpochWindowError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    if verb == "POST" and path == "/api/epochs/activate":
        if not payload.get("epoch_id") or payload.get("expected_version") is None:
            return HTTPStatus.BAD_REQUEST, {"error": "epoch_id and expected_version are required"}
        try:
            ep = runtime.epoch_service.activate_epoch(
                epoch_id=str(payload["epoch_id"]),
                expected_version=int(payload["expected_version"]),
            )
            purged = runtime.expand_service.purge_stale_caches()
            return HTTPStatus.OK, {"active_epoch": ep.to_dict(), "purged_stale_cache": purged}
        except EpochNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except (StaleVersionError, EpochOverlapConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}

    if verb == "POST" and path == "/api/epochs/rollback":
        if not payload.get("epoch_id") or payload.get("expected_version") is None:
            return HTTPStatus.BAD_REQUEST, {"error": "epoch_id and expected_version are required"}
        try:
            ep = runtime.epoch_service.rollback_to_epoch(
                target_epoch_id=str(payload["epoch_id"]),
                expected_version=int(payload["expected_version"]),
            )
            purged = runtime.expand_service.purge_stale_caches()
            return HTTPStatus.OK, {"active_epoch": ep.to_dict(), "purged_stale_cache": purged}
        except EpochNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc)}
        except (StaleVersionError, EpochOverlapConflictError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}

    if verb == "POST" and path == "/api/rewrite":
        if "query" not in payload:
            return HTTPStatus.BAD_REQUEST, {"error": "query field is required"}
        exp_cfg: ExpansionConfig | None = None
        if isinstance(payload.get("expansion_config"), dict):
            raw_cfg = payload["expansion_config"]
            exp_cfg = ExpansionConfig(
                max_synonyms_per_term=int(raw_cfg.get("max_synonyms_per_term", 8)),
                cross_lingual_decay=float(raw_cfg.get("cross_lingual_decay", 0.85)),
                abbrev_expansion_weight=float(raw_cfg.get("abbrev_expansion_weight", 0.90)),
                exact_term_weight=float(raw_cfg.get("exact_term_weight", 1.0)),
                include_sub_tokens=bool(raw_cfg.get("include_sub_tokens", True)),
            )
        try:
            prefill = payload.get("prefilled") if isinstance(payload.get("prefilled"), dict) else {}
            result = runtime.process_declaration(
                raw_query=str(payload["query"]),
                declaration_id=str(payload.get("declaration_id", "DEC-API")),
                expansion_config=exp_cfg,
                prefilled_hs_code=payload.get("prefilled_hs_code", prefill.get("hs_code")),
                prefilled_weight_kg=payload.get("weight_kg", prefill.get("weight_kg")),
                prefilled_voltage_v=payload.get("voltage_v", prefill.get("voltage_v")),
                prefilled_hs_codes=payload.get("prefilled_hs_codes", prefill.get("hs_codes")),
            )
            return HTTPStatus.OK, result
        except EpochNotFoundError as exc:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}

    if verb == "GET" and path == "/api/traces":
        epoch_id = query.get("epoch_id", [None])[0]
        decision = query.get("decision", [None])[0]
        limit = int(query.get("limit", ["50"])[0])
        traces = runtime.trace_service.list_traces(epoch_id=epoch_id, decision=decision, limit=limit)
        summary = runtime.trace_service.summarize_epoch_integrity()
        return HTTPStatus.OK, {"summary": summary, "traces": traces}

    if verb == "GET" and path.startswith("/api/traces/"):
        trace_id = path[len("/api/traces/") :]
        rec = runtime.trace_service.get_trace(trace_id)
        if rec is None:
            return HTTPStatus.NOT_FOUND, {"error": f"Trace not found: {trace_id}"}
        return HTTPStatus.OK, rec

    if verb == "GET" and path == "/api/cache/stats":
        return HTTPStatus.OK, runtime.expand_service.cache_stats()

    return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {verb} {path}"}


def create_server(
    runtime: FreightHsRuntime,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """构建绑定指定运行时的多线程标准库 HTTP 服务器。"""

    class _CustomsRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, body = dispatch_request(runtime, "GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return
            status, body = dispatch_request(runtime, "POST", self.path, parsed_body)
            self._send_json(status, body)

        def log_message(self, format_str: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _CustomsRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="跨境货运品名跨语查询改写 HTTP API 服务")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("FREIGHT_HS_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("FREIGHT_HS_DB", "data/tariff_vault.sqlite3"))
    args = parser.parse_args(argv)

    runtime = FreightHsRuntime(db_path=args.db)
    runtime.seed_from_sample_data()
    server = create_server(runtime, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
