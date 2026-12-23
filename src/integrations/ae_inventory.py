"""Read-only client for the OC-AE Agent inventory API."""

from __future__ import annotations

import json
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

DEFAULT_SOURCE_URL = "https://frp-ice.com:29860"
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_USER_AGENT = "GTNH-QQBot-AE-Adapter/1.0"


class AESourceError(RuntimeError):
    """Raised when the live AE source cannot be read or is malformed."""


@dataclass(frozen=True)
class FetchedAEState:
    payload: Mapping[str, Any]
    fetched_at: str
    source_url: str
    cache_age_seconds: float
    from_cache: bool


class AEInventoryClient:
    """Fetch and briefly cache the public, read-only OC-AE state.

    The source currently serves a certificate that does not match its public
    hostname. TLS verification therefore defaults to off for compatibility.
    Supply a trusted CA bundle and enable verification when the server has a
    valid certificate.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_SOURCE_URL,
        *,
        timeout_seconds: float = 45.0,
        cache_ttl_seconds: float = 5.0,
        verify_tls: bool = False,
        ca_bundle: str | None = None,
        transport: Callable[[str], bytes] | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_attempts: int = 2,
        retry_backoff_seconds: float = 0.5,
    ) -> None:
        normalized = base_url.rstrip("/")
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("AE base URL must be an absolute HTTP(S) URL")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds cannot be negative")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds cannot be negative")

        self.base_url = normalized
        self.state_url = f"{normalized}/api/guest/state"
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self.verify_tls = verify_tls
        self.ca_bundle = ca_bundle
        self._transport = transport or self._download
        self.max_attempts = max_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._cached_payload: Mapping[str, Any] | None = None
        self._cached_at: str = ""
        self._cached_monotonic: float = 0.0

    def get_state(self, *, force: bool = False) -> FetchedAEState:
        """Return current source state, refreshing at most once per TTL."""
        with self._lock:
            now = self._clock()
            if (
                not force
                and self._cached_payload is not None
                and now - self._cached_monotonic <= self.cache_ttl_seconds
            ):
                return FetchedAEState(
                    payload=self._cached_payload,
                    fetched_at=self._cached_at,
                    source_url=self.base_url,
                    cache_age_seconds=round(now - self._cached_monotonic, 3),
                    from_cache=True,
                )

            raw: bytes | None = None
            last_error: AESourceError | None = None
            for attempt in range(self.max_attempts):
                try:
                    raw = self._transport(self.state_url)
                    break
                except AESourceError as error:
                    last_error = error
                except Exception as error:
                    last_error = AESourceError(
                        f"AE source request failed: {error}"
                    )
                if attempt + 1 < self.max_attempts:
                    time.sleep(self.retry_backoff_seconds)
            if raw is None:
                raise last_error or AESourceError("AE source request failed")

            payload = self._decode_payload(raw)
            self._validate_payload(payload)
            self._cached_payload = payload
            self._cached_monotonic = now
            self._cached_at = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            return FetchedAEState(
                payload=payload,
                fetched_at=self._cached_at,
                source_url=self.base_url,
                cache_age_seconds=0.0,
                from_cache=False,
            )

    def _download(self, url: str) -> bytes:
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
                "X-OCAE-User": "GTNH-QQBot",
            },
        )
        context = self._ssl_context()
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
                context=context,
            ) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as error:
            raise AESourceError(
                f"AE source returned HTTP {error.code}"
            ) from error
        except urllib.error.URLError as error:
            raise AESourceError(f"AE source is unreachable: {error.reason}") from error
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise AESourceError("AE source response exceeds the 64 MiB safety limit")
        return raw

    def _ssl_context(self) -> ssl.SSLContext | None:
        if not self.base_url.startswith("https://"):
            return None
        if self.verify_tls:
            if self.ca_bundle:
                return ssl.create_default_context(cafile=self.ca_bundle)
            return ssl.create_default_context()
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context

    @staticmethod
    def _decode_payload(raw: bytes) -> Mapping[str, Any]:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AESourceError("AE source returned invalid JSON") from error
        if not isinstance(payload, dict):
            raise AESourceError("AE source JSON root must be an object")
        return payload

    @staticmethod
    def _validate_payload(payload: Mapping[str, Any]) -> None:
        for collection in ("items", "fluids", "craftables"):
            section = payload.get(collection)
            if not isinstance(section, dict):
                raise AESourceError(
                    f"AE source payload is missing the '{collection}' object"
                )
            if not isinstance(section.get("result"), list):
                raise AESourceError(
                    f"AE source payload is missing '{collection}.result'"
                )
        if not isinstance(payload.get("cpus"), list):
            raise AESourceError("AE source payload is missing the 'cpus' list")
