"""Start the read-only local AE inventory API."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.inventory_api import InventoryService, create_server
from src.integrations.ae_inventory import AEInventoryClient, DEFAULT_SOURCE_URL


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Expose live OC-AE inventory to the GTNH QQ bot"
    )
    parser.add_argument(
        "--source-url",
        default=os.getenv("AE_INVENTORY_BASE_URL", DEFAULT_SOURCE_URL),
        help="OC-AE Agent base URL",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("AE_API_HOST", "127.0.0.1"),
        help="local bind address",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=_env_int("AE_API_PORT", 8765),
        help="local API port",
    )
    parser.add_argument(
        "--cache-ttl",
        type=float,
        default=_env_float("AE_CACHE_TTL_SECONDS", 5.0),
        help="seconds to reuse one source response",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=_env_float("AE_HTTP_TIMEOUT_SECONDS", 45.0),
        help="source request timeout in seconds",
    )
    parser.add_argument(
        "--verify-tls",
        action="store_true",
        default=_env_bool("AE_VERIFY_TLS", False),
        help="verify the source TLS certificate",
    )
    parser.add_argument(
        "--ca-bundle",
        default=os.getenv("AE_CA_BUNDLE") or None,
        help="trusted CA bundle when --verify-tls is enabled",
    )
    parser.add_argument(
        "--log-level",
        default=os.getenv("AE_LOG_LEVEL", "INFO"),
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    client = AEInventoryClient(
        args.source_url,
        timeout_seconds=args.timeout,
        cache_ttl_seconds=args.cache_ttl,
        verify_tls=args.verify_tls,
        ca_bundle=args.ca_bundle,
    )
    server = create_server(
        InventoryService(client),
        host=args.host,
        port=args.port,
    )
    actual_host, actual_port = server.server_address[:2]
    print(
        f"AE inventory API listening on http://{actual_host}:{actual_port}",
        flush=True,
    )
    if not args.verify_tls:
        print(
            "TLS verification is disabled for the current self-signed source certificate.",
            flush=True,
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
