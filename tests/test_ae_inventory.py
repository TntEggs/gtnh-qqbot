import json
import threading
import urllib.error
import urllib.request

import pytest

from src.api.inventory_api import InventoryService, create_server
from src.integrations.ae_inventory import (
    AEInventoryClient,
    AESourceError,
    FetchedAEState,
)
from src.tools.inventory_advisor import (
    build_advice,
    catalog_entity_mentions,
    lookup_stock,
    normalize_ae_state,
)


def sample_payload() -> dict:
    return {
        "guest": True,
        "readOnly": True,
        "items": {
            "result": [
                {
                    "id": 1,
                    "name": "test:dust_lapis",
                    "damage": 0,
                    "label": "Lapis Dust",
                    "zhLabel": "青金石粉",
                    "pinyin": "qing jin shi fen",
                    "pinyinCompact": "qingjinshifen",
                    "pinyinInitials": "qjsf",
                    "size": 32,
                    "maxSize": 64,
                    "isCraftable": True,
                    "craftableKey": "lapis-key",
                    "mappedItemKey": "test:dust_lapis:0",
                    "oreNames": ["dustLapis"],
                },
                {
                    "id": 1,
                    "name": "test:dust_lapis",
                    "damage": 0,
                    "label": "Lapis Dust",
                    "zhLabel": "青金石粉",
                    "size": 16,
                    "maxSize": 64,
                    "isCraftable": False,
                    "craftableKey": "lapis-nbt-key",
                    "mappedItemKey": "test:dust_lapis:0",
                    "oreNames": ["dustLapis"],
                },
                {
                    "id": 2,
                    "name": "test:machine",
                    "damage": 7,
                    "label": "Test Machine",
                    "zhLabel": "测试机器",
                    "size": 3,
                    "maxSize": 64,
                    "isCraftable": False,
                    "mappedItemKey": "test:machine:7",
                },
            ]
        },
        "fluids": {
            "result": [
                {
                    "name": "neon",
                    "label": "Neon",
                    "zhLabel": "氖",
                    "amount": 5000,
                }
            ]
        },
        "craftables": {
            "result": [
                {
                    "name": "test:dust_lapis",
                    "damage": 0,
                    "label": "Lapis Dust",
                    "zhLabel": "青金石粉",
                    "craftableKey": "lapis-key",
                },
                {
                    "name": "test:circuit",
                    "damage": 0,
                    "label": "Test Circuit",
                    "zhLabel": "测试电路",
                    "craftableKey": "circuit-key",
                },
            ]
        },
        "cpus": [
            {
                "id": "cpu-1",
                "name": "CPU 1",
                "busy": True,
                "status": "正在合成",
                "cpuIndex": 1,
                "storage": 1024,
                "coProcessors": 8,
                "output": {
                    "label": "Crystal",
                    "zhLabel": "晶体",
                },
                "active": {
                    "items": [
                        {
                            "label": "Dust",
                            "zhLabel": "粉末",
                            "size": 4,
                        }
                    ],
                    "count": 1,
                },
            },
            {
                "id": "cpu-2",
                "name": "CPU 2",
                "busy": False,
                "status": "空闲",
                "cpuIndex": 2,
                "storage": 1024,
                "coProcessors": 8,
            },
        ],
    }


def fetched_state(payload: dict | None = None) -> FetchedAEState:
    return FetchedAEState(
        payload=payload or sample_payload(),
        fetched_at="2026-12-02T12:00:00+00:00",
        source_url="https://example.invalid",
        cache_age_seconds=0.0,
        from_cache=False,
    )


def empty_payload() -> dict:
    return {
        "guest": True,
        "readOnly": True,
        "items": {"result": []},
        "fluids": {"result": []},
        "craftables": {"result": []},
        "cpus": [],
    }


def test_client_caches_state_until_forced_refresh() -> None:
    now = [100.0]
    calls = []

    def transport(url: str) -> bytes:
        calls.append(url)
        return json.dumps(sample_payload()).encode()

    client = AEInventoryClient(
        "https://example.invalid",
        cache_ttl_seconds=5,
        transport=transport,
        clock=lambda: now[0],
    )

    first = client.get_state()
    now[0] = 103.0
    second = client.get_state()
    now[0] = 106.0
    third = client.get_state(force=True)

    assert first.from_cache is False
    assert second.from_cache is True
    assert second.cache_age_seconds == 3.0
    assert third.from_cache is False
    assert len(calls) == 2
    assert calls[0] == "https://example.invalid/api/guest/state"


def test_client_rejects_malformed_source_payload() -> None:
    client = AEInventoryClient(
        "https://example.invalid",
        transport=lambda _url: b'{"guest": true}',
    )

    with pytest.raises(AESourceError, match="items"):
        client.get_state()


def test_client_retries_transient_transport_failure() -> None:
    calls = []

    def transport(_url: str) -> bytes:
        calls.append(1)
        if len(calls) == 1:
            raise AESourceError("temporary timeout")
        return json.dumps(sample_payload()).encode()

    client = AEInventoryClient(
        "https://example.invalid",
        transport=transport,
        max_attempts=2,
        retry_backoff_seconds=0,
    )
    state = client.get_state(force=True)

    assert state.from_cache is False
    assert len(calls) == 2


def test_normalization_aggregates_inventory_variants() -> None:
    snapshot = normalize_ae_state(fetched_state())

    lapis = next(item for item in snapshot.items if item.zh_label == "青金石粉")
    assert lapis.amount == 48
    assert lapis.is_craftable is True
    assert lapis.max_stack == 64
    assert snapshot.fluid_by_name("neon").amount == 5000


def test_advice_reports_craftable_shortfall_with_capacity() -> None:
    snapshot = normalize_ae_state(fetched_state())
    result = build_advice(
        snapshot,
        [{"query": "青金石粉", "required": 64, "unit": "item"}],
    )

    advice = result["advice"][0]
    assert advice["status"] == "insufficient"
    assert advice["available"] == 48
    assert advice["shortfall"] == 16
    assert advice["craftable"] is True
    assert "合成终端" in advice["action"]
    assert result["crafting_capacity"]["busy"] == 1
    assert result["crafting_capacity"]["free"] == 1


def test_lookup_reports_current_stock_without_required_quantity() -> None:
    snapshot = normalize_ae_state(fetched_state())
    result = lookup_stock(snapshot, "青金石粉")
    assert result["status"] == "matched"
    assert result["available"] == 48
    assert result["unit"] == "item"
    assert result["matches"][0]["display_name"] == "青金石粉"


def test_catalog_entity_mentions_handles_natural_storage_phrasing() -> None:
    payload = sample_payload()
    payload["items"]["result"].append(
        {
            "id": 3,
            "name": "test:ingot_silver",
            "damage": 0,
            "label": "Silver Ingot",
            "zhLabel": "银锭",
            "size": 12,
            "mappedItemKey": "test:ingot_silver:0",
        }
    )
    snapshot = normalize_ae_state(fetched_state(payload))
    assert catalog_entity_mentions(snapshot, "仓库那个银子还囤着多少") == ["银"]
    assert catalog_entity_mentions(snapshot, "存储的青金石粉有多少")[0] == "青金石粉"


def test_advice_uses_craftable_catalog_when_stock_is_empty() -> None:
    payload = empty_payload()
    payload["craftables"]["result"] = sample_payload()["craftables"]["result"]
    snapshot = normalize_ae_state(fetched_state(payload))
    result = build_advice(
        snapshot,
        [{"query": "测试电路", "required": 8, "unit": "item"}],
    )

    advice = result["advice"][0]
    assert advice["status"] == "insufficient"
    assert advice["available"] == 0
    assert advice["shortfall"] == 8
    assert advice["craftable"] is True
    assert advice["confidence"] == "high"


def test_advice_does_not_guess_for_unknown_items() -> None:
    snapshot = normalize_ae_state(fetched_state(empty_payload()))
    result = build_advice(
        snapshot,
        [{"query": "不存在的东西", "required": 1, "unit": "item"}],
    )

    advice = result["advice"][0]
    assert advice["status"] == "missing"
    assert advice["action"].startswith("库存中没有匹配项")
    assert advice["craftable"] is False


def test_advice_handles_ambiguous_names() -> None:
    payload = sample_payload()
    payload["items"]["result"].append(
        {
            "name": "test:other_dust",
            "damage": 0,
            "label": "Lapis Dust",
            "zhLabel": "青金石粉末",
            "size": 4,
            "mappedItemKey": "test:other_dust:0",
        }
    )
    snapshot = normalize_ae_state(fetched_state(payload))
    result = build_advice(
        snapshot,
        [{"query": "Lapis", "required": 1, "unit": "item"}],
    )

    advice = result["advice"][0]
    assert advice["status"] == "ambiguous"
    assert len(advice["candidates"]) >= 2
    assert "更精确" in advice["action"]


def test_http_api_exposes_inventory_and_recommendation() -> None:
    client = AEInventoryClient(
        "https://example.invalid",
        transport=lambda _url: json.dumps(sample_payload()).encode(),
    )
    service = InventoryService(client)
    server = create_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/v1/ae/items?q=qjsf&limit=5",
            timeout=5,
        ) as response:
            items_payload = json.load(response)

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/v1/ae/advice"
            "?q=%E9%9D%92%E9%87%91%E7%9F%B3%E7%B2%89&required=64",
            timeout=5,
        ) as response:
            advice_payload = json.load(response)

        assert items_payload["items"][0]["zh_label"] == "青金石粉"
        assert advice_payload["advice"][0]["status"] == "insufficient"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_api_returns_structured_errors() -> None:
    client = AEInventoryClient(
        "https://example.invalid",
        transport=lambda _url: json.dumps(empty_payload()).encode(),
    )
    service = InventoryService(client)
    server = create_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]

    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/ae/advice?q=test&required=0",
                timeout=5,
            )
        body = json.load(exc_info.value)
        assert exc_info.value.code == 400
        assert body["error"]["code"] == "invalid_request"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
