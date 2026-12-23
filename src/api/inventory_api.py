"""Read-only HTTP API that exposes live AE stock to the QQ bot."""

from __future__ import annotations

import json
import logging
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

from src.integrations.ae_inventory import AEInventoryClient, AESourceError
from src.tools.inventory_advisor import (
    InventorySnapshot,
    build_advice,
    catalog_entity_mentions,
    lookup_stock,
    normalize_ae_state,
    search_entries,
)

LOGGER = logging.getLogger(__name__)
_MAX_BODY_BYTES = 64 * 1024


class RequestValidationError(ValueError):
    """A client request that should produce a structured 400 response."""


class InventoryService:
    """Shared in-process facade used by both HTTP and future Bot adapters."""

    def __init__(self, client: AEInventoryClient) -> None:
        self.client = client
        self._snapshot_lock = threading.Lock()
        self._snapshot_key: tuple[str, str] | None = None
        self._snapshot: InventorySnapshot | None = None

    def snapshot(self, *, refresh: bool = False) -> InventorySnapshot:
        state = self.client.get_state(force=refresh)
        cache_key = (state.fetched_at, state.source_url)
        with self._snapshot_lock:
            if self._snapshot_key != cache_key or self._snapshot is None:
                self._snapshot = normalize_ae_state(state)
                self._snapshot_key = cache_key
            return self._snapshot

    def search(
        self,
        query: str,
        *,
        kind: str = "item",
        limit: int = 20,
        refresh: bool = False,
    ) -> dict[str, Any]:
        query = _validate_query(query)
        if kind not in {"item", "fluid"}:
            raise RequestValidationError("kind must be item or fluid")
        limit = _validate_limit(limit)
        snapshot = self.snapshot(refresh=refresh)
        records = snapshot.items if kind == "item" else snapshot.fluids
        matches = search_entries(records, query, limit=limit)
        return {
            "as_of": snapshot.fetched_at,
            "source": _source_info(snapshot),
            "query": query,
            "kind": kind,
            "count": len(matches),
            f"{kind}s": [record.to_dict() for record in matches],
        }

    def advise(
        self,
        requirements: Sequence[Mapping[str, Any]],
        *,
        refresh: bool = False,
    ) -> dict[str, Any]:
        snapshot = self.snapshot(refresh=refresh)
        try:
            return build_advice(snapshot, requirements)
        except ValueError as error:
            raise RequestValidationError(str(error)) from error

    def lookup(
        self,
        query: str,
        *,
        kind: str = "auto",
        refresh: bool = False,
    ) -> dict[str, Any]:
        query = _validate_query(query)
        if kind not in {"auto", "item", "fluid"}:
            raise RequestValidationError("kind must be auto, item, or fluid")
        snapshot = self.snapshot(refresh=refresh)
        try:
            result = lookup_stock(snapshot, query, kind=kind)
        except ValueError as error:
            raise RequestValidationError(str(error)) from error
        return {
            "as_of": snapshot.fetched_at,
            "source": _source_info(snapshot),
            **result,
        }

    def extract_entity_mentions(
        self,
        text: str,
        *,
        refresh: bool = False,
    ) -> list[str]:
        snapshot = self.snapshot(refresh=refresh)
        return catalog_entity_mentions(snapshot, text)


def _source_info(snapshot: InventorySnapshot) -> dict[str, Any]:
    return {
        "url": snapshot.source_url,
        "guest": snapshot.guest,
        "read_only": snapshot.read_only,
        "cache_age_seconds": snapshot.cache_age_seconds,
        "from_cache": snapshot.from_cache,
    }


def _validate_query(query: str) -> str:
    query = str(query or "").strip()
    if not query:
        raise RequestValidationError("q cannot be empty")
    if len(query) > 200:
        raise RequestValidationError("q cannot exceed 200 characters")
    return query


def _validate_limit(limit: int) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError) as error:
        raise RequestValidationError("limit must be an integer") from error
    if not 1 <= value <= 200:
        raise RequestValidationError("limit must be between 1 and 200")
    return value


def _boolean(value: str | None) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes", "on"}


class _InventoryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: InventoryService,
    ) -> None:
        self.service = service
        super().__init__(server_address, _InventoryHandler)


class _InventoryHandler(BaseHTTPRequestHandler):
    server: _InventoryHTTPServer

    def do_GET(self) -> None:
        try:
            self._handle_get()
        except RequestValidationError as error:
            self._write_error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                str(error),
            )
        except AESourceError as error:
            self._write_error(
                HTTPStatus.BAD_GATEWAY,
                "ae_source_unavailable",
                str(error),
            )
        except Exception:
            LOGGER.exception("Unhandled inventory API error")
            self._write_error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "internal_error",
                "internal server error",
            )

    def do_POST(self) -> None:
        try:
            self._handle_post()
        except RequestValidationError as error:
            self._write_error(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                str(error),
            )
        except AESourceError as error:
            self._write_error(
                HTTPStatus.BAD_GATEWAY,
                "ae_source_unavailable",
                str(error),
            )
        except Exception:
            LOGGER.exception("Unhandled inventory API error")
            self._write_error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "internal_error",
                "internal server error",
            )

    def _handle_get(self) -> None:
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query)
        refresh = _boolean(query.get("refresh", ["false"])[0])

        if parsed.path == "/health":
            self._write_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "source_url": self.server.service.client.base_url,
                    "read_only": True,
                },
            )
            return

        if parsed.path == "/v1/ae/snapshot":
            snapshot = self.server.service.snapshot(refresh=refresh)
            include = query.get("include", ["summary"])[0]
            payload: dict[str, Any] = {
                "as_of": snapshot.fetched_at,
                "source": _source_info(snapshot),
                **snapshot.summary_dict(),
            }
            if include in {"all", "items"}:
                payload["items"] = [record.to_dict() for record in snapshot.items]
            if include in {"all", "fluids"}:
                payload["fluids"] = [record.to_dict() for record in snapshot.fluids]
            if include in {"all", "craftables"}:
                payload["craftables"] = [
                    record.to_dict() for record in snapshot.craftables
                ]
            if include in {"all", "cpus"}:
                payload["cpus"] = [cpu.to_dict() for cpu in snapshot.cpus]
            if include not in {"summary", "all", "items", "fluids", "craftables", "cpus"}:
                raise RequestValidationError(
                    "include must be summary, items, fluids, craftables, cpus, or all"
                )
            self._write_json(HTTPStatus.OK, payload)
            return

        if parsed.path == "/v1/ae/items":
            result = self.server.service.search(
                query.get("q", [""])[0],
                kind="item",
                limit=_parse_int(query.get("limit", ["20"])[0], "limit"),
                refresh=refresh,
            )
            self._write_json(HTTPStatus.OK, result)
            return

        if parsed.path == "/v1/ae/fluids":
            result = self.server.service.search(
                query.get("q", [""])[0],
                kind="fluid",
                limit=_parse_int(query.get("limit", ["20"])[0], "limit"),
                refresh=refresh,
            )
            self._write_json(HTTPStatus.OK, result)
            return

        if parsed.path == "/v1/ae/advice":
            requirement = {
                "query": query.get("q", [""])[0],
                "required": _parse_int(
                    query.get("required", [""])[0],
                    "required",
                ),
                "kind": query.get("kind", ["auto"])[0],
                "unit": query.get("unit", ["auto"])[0],
            }
            result = self.server.service.advise(
                [requirement],
                refresh=refresh,
            )
            self._write_json(HTTPStatus.OK, result)
            return

        self._write_error(
            HTTPStatus.NOT_FOUND,
            "not_found",
            "unknown endpoint",
        )

    def _handle_post(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path != "/v1/ae/advice":
            self._write_error(
                HTTPStatus.NOT_FOUND,
                "not_found",
                "unknown endpoint",
            )
            return

        content_length = _parse_int(
            self.headers.get("Content-Length", "0"),
            "Content-Length",
        )
        if content_length <= 0:
            raise RequestValidationError("request body is required")
        if content_length > _MAX_BODY_BYTES:
            raise RequestValidationError("request body exceeds 64 KiB")
        try:
            body = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RequestValidationError("request body must be valid JSON") from error
        if not isinstance(body, dict):
            raise RequestValidationError("request body must be a JSON object")
        requirements = body.get("requirements")
        if not isinstance(requirements, list):
            raise RequestValidationError("requirements must be a list")
        refresh = body.get("refresh", False)
        if not isinstance(refresh, bool):
            raise RequestValidationError("refresh must be a boolean")
        result = self.server.service.advise(requirements, refresh=refresh)
        self._write_json(HTTPStatus.OK, result)

    def _write_error(
        self,
        status: HTTPStatus,
        code: str,
        message: str,
    ) -> None:
        self._write_json(
            status,
            {"error": {"code": code, "message": message}},
        )

    def _write_json(self, status: HTTPStatus, payload: Mapping[str, Any]) -> None:
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        LOGGER.info("%s - %s", self.address_string(), format % args)


def _parse_int(value: object, field: str) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError) as error:
        raise RequestValidationError(f"{field} must be an integer") from error


def create_server(
    service: InventoryService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    return _InventoryHTTPServer((host, port), service)
