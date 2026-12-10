"""Integration test running Night_Watch_Night_0.json end-to-end against the ASGI app."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.main import app


def _run(coro):
    return asyncio.run(coro)


def test_night_0_exact_match() -> None:
    night0_path = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"
    data = json.loads(night0_path.read_text(encoding="utf-8"))
    deliveries = data["deliveries"]
    waves = data.get("waves", [])

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            health_res = await client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json() == {"status": "ok"}

            i = 0
            while i < len(deliveries):
                d = deliveries[i]
                if d["wave"] == "ooo":
                    # Group contiguous ooo wave with same block and honor waves[block].order
                    block_id = d["block"]
                    wave_items = []
                    while i < len(deliveries) and deliveries[i]["wave"] == "ooo" and deliveries[i]["block"] == block_id:
                        wave_items.append(deliveries[i])
                        i += 1

                    if block_id < len(waves) and waves[block_id].get("order"):
                        by_seq = {item["event"]["seq"]: item for item in wave_items}
                        ordered_items = [by_seq[s] for s in waves[block_id]["order"]]
                    else:
                        ordered_items = wave_items

                    sent_order: list[int] = []

                    async def send_staggered(idx: int, item: dict) -> tuple[dict, httpx.Response]:
                        await asyncio.sleep(idx * 0.03)
                        sent_order.append(item["event"]["seq"])
                        res = await client.post("/decide", json=item["event"])
                        return item, res

                    results = await asyncio.gather(
                        *(send_staggered(idx, item) for idx, item in enumerate(ordered_items))
                    )
                    if block_id < len(waves) and waves[block_id].get("order"):
                        assert sent_order == waves[block_id]["order"]
                    for item, res in results:
                        _assert_delivery(item, res)
                else:
                    res = await client.post("/decide", json=d["event"])
                    _assert_delivery(d, res)
                    i += 1

    _run(execute())


def _assert_delivery(expected_delivery: dict, res: httpx.Response) -> None:
    assert res.status_code == expected_delivery["status"]
    actual = res.json()
    expected_body = expected_delivery["body"]

    for field in ("decision", "reason_codes", "matched_rules", "actions"):
        assert actual[field] == expected_body[field], (
            f"seq={expected_delivery['event']['seq']} field={field}: "
            f"got {actual[field]} != expected {expected_body[field]}"
        )

    if "balance_after" in expected_body:
        assert actual["balance_after"] == expected_body["balance_after"]
    if "facts" in expected_body:
        assert actual["facts"] == expected_body["facts"]
    if "explanation" in expected_body:
        assert isinstance(actual["explanation"], str) and len(actual["explanation"]) > 0
