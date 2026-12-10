"""Comprehensive tests for validation, ordering, concurrency, ledger, idempotency, and isolation."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app.main import app


def _run(coro):
    return asyncio.run(coro)


def _cust(cid: str = "C-1", segment: str = "SALARIED", avg: int = 20000, home_geo: str = "Dhaka") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": segment,
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 2,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def _start_event(
    session_id: str,
    rules: list[dict[str, Any]] | None = None,
    accounts: list[dict[str, Any]] | None = None,
    hold_cap: int = 2,
    gap_ms: int = 150,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules if rules is not None else [],
            },
        },
    }


def _transfer(
    session_id: str,
    seq: int,
    ts: str = "2026-12-10T22:05:00+06:00",
    account_id: str = "A-1",
    cid: str = "C-1",
    amount: int = 1000,
    rail: str = "NPSB",
    cp_acc: str = "X-99",
    first_seen: str | None = None,
    memo: str | None = None,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "type": "TRANSFER",
        "ts": ts,
        "received_at": ts,
        "customer": _cust(cid=cid),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {
            "account_id": cp_acc,
            "bank": "BRAC",
            "name": "Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def test_validation_errors_and_no_seq_consumption() -> None:
    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            # 1. MALFORMED_JSON
            r = await c.post("/decide", content=b"{bad json")
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            r = await c.post("/decide", json=[1, 2, 3])
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            r = await c.post("/decide", content=b'{"amount": NaN}')
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            # 2. UNKNOWN_SESSION
            r = await c.post("/decide", json=_transfer("S-NOPE", 2))
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

            # Start valid session
            r = await c.post("/decide", json=_start_event("S-VAL"))
            assert r.status_code == 200

            # 3. UNKNOWN_TYPE
            bad_type = _transfer("S-VAL", 2)
            bad_type["type"] = "MAGIC_EVENT"
            r = await c.post("/decide", json=bad_type)
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

            # 4. MISSING_FIELD (first_seen key absent)
            missing_fs = _transfer("S-VAL", 2)
            del missing_fs["counterparty"]["first_seen"]
            r = await c.post("/decide", json=missing_fs)
            assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

            # 5. INVALID_FIELD (bool amount, negative amount, unknown rail, bad ts)
            bool_amt = _transfer("S-VAL", 2)
            bool_amt["amount"] = True
            r = await c.post("/decide", json=bool_amt)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            zero_amt = _transfer("S-VAL", 2, amount=0)
            r = await c.post("/decide", json=zero_amt)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            bad_rail = _transfer("S-VAL", 2, rail="SWIFT")
            r = await c.post("/decide", json=bad_rail)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            bad_ts = _transfer("S-VAL", 2, ts="2026-12-10T22:05:00Z")
            r = await c.post("/decide", json=bad_ts)
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # 6. UNKNOWN_ACCOUNT (source and INTERNAL receiver)
            r = await c.post("/decide", json=_transfer("S-VAL", 2, account_id="A-999"))
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

            r = await c.post("/decide", json=_transfer("S-VAL", 2, rail="INTERNAL", cp_acc="A-999"))
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

            # 7. All 400s above MUST NOT consume seq=2! Now send valid seq=2:
            r = await c.post("/decide", json=_transfer("S-VAL", 2, amount=1000))
            assert r.status_code == 200
            assert r.json()["decision"] == "APPROVE"
            assert r.json()["balance_after"] == 9000

    _run(execute())


def test_gap_timeout_stale_seq_idempotency_and_payload_mismatch() -> None:
    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            r = await c.post("/decide", json=_start_event("S-GAP", gap_ms=120))
            assert r.status_code == 200

            # seq=2 is dropped; send seq=3 -> waits ~120ms, skips seq=2, processes seq=3
            ev3 = _transfer("S-GAP", 3, amount=500)
            r3 = await c.post("/decide", json=ev3)
            assert r3.status_code == 200
            assert r3.json()["balance_after"] == 9500

            # Late arrival of dropped seq=2 -> 409 STALE_SEQ
            ev2 = _transfer("S-GAP", 2, amount=500)
            r2 = await c.post("/decide", json=ev2)
            assert r2.status_code == 409 and r2.json() == {"error": "STALE_SEQ"}

            # Update rules to decline everything, then resend duplicate seq=3 -> must get original APPROVE
            upd = {
                "session_id": "S-GAP",
                "seq": 4,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:06:00+06:00",
                "received_at": "2026-12-10T22:06:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "DECLINE", "reason": "NONE"},
                    "rules": [],
                },
            }
            assert (await c.post("/decide", json=upd)).status_code == 200

            r3_dup = await c.post("/decide", json=ev3)
            assert r3_dup.status_code == 200
            assert r3_dup.json() == r3.json()

            # Duplicate with different received_at must STILL return original cached response
            ev3_diff_recv = dict(ev3)
            ev3_diff_recv["received_at"] = "2026-12-10T22:09:45+06:00"
            r3_dup_recv = await c.post("/decide", json=ev3_diff_recv)
            assert r3_dup_recv.status_code == 200
            assert r3_dup_recv.json() == r3.json()

            # Different payload on seq=3 -> 409 PAYLOAD_MISMATCH
            ev3_diff = _transfer("S-GAP", 3, amount=600)
            r3_mis = await c.post("/decide", json=ev3_diff)
            assert r3_mis.status_code == 409 and r3_mis.json() == {"error": "PAYLOAD_MISMATCH"}

    _run(execute())


def test_rush_hour_concurrency_and_ledger_consistency() -> None:
    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            # Balance = 10000. Send 30 concurrent transfers of 1000 each (seqs 2..31)
            # Only first 10 should APPROVE; remaining 20 must DECLINE with INSUFFICIENT_FUNDS!
            await c.post("/decide", json=_start_event("S-RUSH", gap_ms=300))

            events = [
                _transfer(
                    "S-RUSH",
                    seq=i,
                    ts=f"2026-12-10T22:05:{i:02d}+06:00",
                    amount=1000,
                )
                for i in range(2, 32)
            ]
            # Send reversed/jumbled order concurrently
            jumbled = list(reversed(events))
            responses = await asyncio.gather(*(c.post("/decide", json=ev) for ev in jumbled))

            by_seq = {ev["seq"]: res.json() for ev, res in zip(jumbled, responses)}
            for seq in range(2, 12):
                assert by_seq[seq]["decision"] == "APPROVE"
                assert by_seq[seq]["balance_after"] == 10000 - (seq - 1) * 1000
            for seq in range(12, 32):
                assert by_seq[seq]["decision"] == "DECLINE"
                assert by_seq[seq]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert by_seq[seq]["balance_after"] == 0

    _run(execute())


def test_hold_capacity_internal_transfer_freeze_and_analyst_verdicts() -> None:
    rules = [
        {
            "id": "R-HOLD",
            "priority": 20,
            "enabled": True,
            "text": "If the amount is 2000 Taka or more, then hold it for the analysts as mule activity, and keep checking the rest.",
        },
        {
            "id": "R-FREEZE",
            "priority": 10,
            "enabled": True,
            "text": "If the payee has been confirmed as a fraudster, then decline it as an account takeover, freeze the account, and don't check any further rules.",
        },
    ]

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            await c.post("/decide", json=_start_event("S-BANK", rules=rules, hold_cap=1))

            # seq=2: INTERNAL transfer 3000 -> HOLD (uses 1/1 capacity for hour 22). A-1: 10000->7000, A-2 still 5000!
            r2 = await c.post("/decide", json=_transfer("S-BANK", 2, amount=3000, rail="INTERNAL", cp_acc="A-2"))
            assert r2.json()["decision"] == "HOLD"
            assert r2.json()["balance_after"] == 7000

            # seq=3: another 2000 INTERNAL transfer in same hour -> capacity exceeded -> APPROVE with HOLD_CAPACITY_EXCEEDED!
            # Credits A-2 immediately (5000 + 2000 = 7000), A-1: 7000 -> 5000
            r3 = await c.post("/decide", json=_transfer("S-BANK", 3, amount=2000, rail="INTERNAL", cp_acc="A-2"))
            b3 = r3.json()
            assert b3["decision"] == "APPROVE"
            assert b3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert b3["matched_rules"] == ["R-HOLD"]
            assert b3["balance_after"] == 5000

            # seq=4: ANALYST_VERDICT LEGIT on seq=2 -> captures hold & credits A-2 (7000 + 3000 = 10000)
            v4 = {
                "session_id": "S-BANK",
                "seq": 4,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "ref_seq": 2,
                "verdict": "LEGIT",
            }
            assert (await c.post("/decide", json=v4)).json()["decision"] == "ACK"

            # Verify A-2 now has 10000 via a transfer from A-2 to X-1 (1000, in next hour 23 -> HOLD, balance_after=9000)
            r5 = await c.post("/decide", json=_transfer("S-BANK", 5, ts="2026-12-10T23:00:00+06:00", account_id="A-2", cid="C-2", amount=1000, cp_acc="X-BAD"))
            assert r5.json()["decision"] == "APPROVE"
            assert r5.json()["balance_after"] == 9000

            # seq=6: ANALYST_VERDICT FRAUD on seq=5 (even though seq=5 was APPROVE!) -> marks X-BAD confirmed_fraud!
            v6 = {
                "session_id": "S-BANK",
                "seq": 6,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T23:01:00+06:00",
                "received_at": "2026-12-10T23:01:00+06:00",
                "ref_seq": 5,
                "verdict": "FRAUD",
            }
            assert (await c.post("/decide", json=v6)).status_code == 200

            # seq=7: A-1 sends 500 to X-BAD -> R-FREEZE triggers DECLINE + FREEZE!
            r7 = await c.post("/decide", json=_transfer("S-BANK", 7, ts="2026-12-10T23:02:00+06:00", account_id="A-1", cid="C-1", amount=500, cp_acc="X-BAD"))
            b7 = r7.json()
            assert b7["decision"] == "DECLINE"
            assert b7["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert b7["facts"]["counterparty.confirmed_fraud"] is True
            assert b7["balance_after"] == 5000

            # seq=8: SALARY_CREDIT into frozen A-1 still credits! (5000 + 4000 = 9000)
            sal8 = {
                "session_id": "S-BANK",
                "seq": 8,
                "type": "SALARY_CREDIT",
                "ts": "2026-12-10T23:03:00+06:00",
                "received_at": "2026-12-10T23:03:00+06:00",
                "customer": _cust("C-1"),
                "account_id": "A-1",
                "amount": 4000,
                "source": "ACME Corp",
            }
            r8 = await c.post("/decide", json=sal8)
            assert r8.json()["decision"] == "APPROVE"
            assert r8.json()["balance_after"] == 9000

            # seq=9: Later money-out from frozen A-1 -> DECLINE ACCOUNT_FROZEN at step 2
            r9 = await c.post("/decide", json=_transfer("S-BANK", 9, ts="2026-12-10T23:04:00+06:00", account_id="A-1", cid="C-1", amount=100, cp_acc="X-OK"))
            b9 = r9.json()
            assert b9["decision"] == "DECLINE"
            assert b9["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert b9["matched_rules"] == []
            assert b9["actions"] == []
            assert b9["balance_after"] == 9000

    _run(execute())


def test_compilation_failed_422_semantics() -> None:
    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            bad_start = _start_event(
                "S-BADRULE",
                rules=[{"id": "R-BAD", "priority": 1, "enabled": True, "text": "gibberish without outcome"}],
            )
            bad_start["config"]["rules"]["default"] = {"decision": "HOLD", "reason": "MULE_ACTIVITY"}

            r1 = await c.post("/decide", json=bad_start)
            assert r1.status_code == 422 and r1.json() == {"error": "COMPILATION_FAILED"}

            # Duplicate of failed SESSION_START returns same 422
            r1_dup = await c.post("/decide", json=bad_start)
            assert r1_dup.status_code == 422 and r1_dup.json() == {"error": "COMPILATION_FAILED"}

            # Night exists with config/accounts and uses ruleset's default!
            r2 = await c.post("/decide", json=_transfer("S-BADRULE", 2, amount=1000))
            assert r2.status_code == 200
            assert r2.json()["decision"] == "HOLD"
            assert r2.json()["reason_codes"] == ["MULE_ACTIVITY"]

    _run(execute())


def test_features_computation_and_windows() -> None:
    rules = [
        {
            "id": "R-FEAT",
            "priority": 10,
            "enabled": True,
            "text": (
                "If all of these: "
                "full minutes since the customer last added this payee as a beneficiary is 10 or less, "
                "how many days ago the customer first paid this payee is 5 or less, "
                "the number of different sender accounts among the earlier transfers of the same payee account in the 15 minutes before this event current event also counts is 2 or more, "
                "the sum of amounts over earlier transfers, MFS cash-outs, card payments or bill payments of the same account in the 30 minutes before this event including this one is 3000 or more, "
                "the hour in Dhaka is 22 or more, "
                "the amount as a percentage of the customer's average monthly outgoing is 10 or more, "
                "and the transfer was made from the customer's home city, "
                "then hold it for the analysts as mule activity, and don't check any further rules."
            ),
        },
        {
            "id": "R-DISABLED",
            "priority": 20,
            "enabled": False,
            "text": "If the available balance is less than 100, then decline it as card testing, and don't check any further rules.",
        },
    ]

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            await c.post("/decide", json=_start_event("S-FEAT", rules=rules, hold_cap=5))

            # seq=2: BENEFICIARY_ADD at 22:00:00
            b2 = {
                "session_id": "S-FEAT",
                "seq": 2,
                "type": "BENEFICIARY_ADD",
                "ts": "2026-12-10T22:00:00+06:00",
                "received_at": "2026-12-10T22:00:00+06:00",
                "customer": _cust("C-1"),
                "beneficiary": {"account_id": "X-77", "bank": "EBL", "name": "B"},
            }
            assert (await c.post("/decide", json=b2)).status_code == 200

            # seq=3: A-2 sends 1000 to X-77 at 22:02:00
            r3 = await c.post("/decide", json=_transfer("S-FEAT", 3, ts="2026-12-10T22:02:00+06:00", account_id="A-2", cid="C-2", amount=1000, cp_acc="X-77"))
            assert r3.status_code == 200
            assert r3.json()["decision"] == "APPROVE"

            # seq=4: A-1 sends 3000 to X-77 at 22:05:30 (5 full mins since beneficiary add, 5 days since 2026-12-05, 2 senders in 15m inc)
            r4 = await c.post("/decide", json=_transfer("S-FEAT", 4, ts="2026-12-10T22:05:30+06:00", account_id="A-1", cid="C-1", amount=3000, cp_acc="X-77", first_seen="2026-12-05"))
            b4 = r4.json()
            assert b4["decision"] == "HOLD"
            assert b4["facts"] == {
                "counterparty.first_seen_days": 5,
                "counterparty.mins_since_beneficiary_add": 5,
                "f.out_sum_30m_inc": 3000,
                "f.senders_15m": 2,
                "txn.amount_pct_of_monthly_avg": 15,
                "txn.geo_is_home": True,
                "txn.hour": 22,
            }
            # Disabled rule's account.balance MUST NOT be in facts!
            assert "account.balance" not in b4["facts"]

    _run(execute())


def test_regression_boundary_decisions_small_card_dev_big_and_merchant_fields() -> None:
    rules = [
        {
            "id": "R-SMALL-CARD",
            "priority": 10,
            "enabled": True,
            "text": (
                "If the number of earlier card payments on the same card of 100 Taka or less "
                "in the 10 minutes before this one is at least 2, "
                "then decline it as card testing, and don't check any further rules."
            ),
        },
        {
            "id": "R-DEV-BIG",
            "priority": 20,
            "enabled": True,
            "text": (
                "If the number of earlier transfers or MFS cash-outs on the same device of 10000 Taka or more "
                "in the 60 minutes before this one is at least 2, "
                "then hold it for the analysts as mule activity, and keep checking the rest."
            ),
        },
        {
            "id": "R-MERCH",
            "priority": 30,
            "enabled": True,
            "text": (
                'If both the merchant country for this card payment is "BD" '
                'and the merchant category for this card payment is "GAMBLING", '
                "then decline it as card testing, and don't check any further rules."
            ),
        },
    ]

    def _card(seq: int, ts: str, amount: int, category: str = "GROCERY", country: str = "BD") -> dict[str, Any]:
        return {
            "session_id": "S-REG",
            "seq": seq,
            "type": "CARD_TXN",
            "ts": ts,
            "received_at": ts,
            "customer": _cust("C-1"),
            "account_id": "A-1",
            "amount": amount,
            "card_id": "CARD-99",
            "merchant": {"id": "M-1", "category": category, "country": country},
            "entry_mode": "ONLINE",
        }

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            await c.post(
                "/decide",
                json=_start_event(
                    "S-REG",
                    rules=rules,
                    accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}],
                    hold_cap=5,
                ),
            )

            # 2 small card payments of 100 and 50 (boundary: 100 counts, 101 does not)
            r2 = await c.post("/decide", json=_card(2, "2026-12-10T22:00:00+06:00", 100))
            assert r2.json()["decision"] == "APPROVE"
            assert r2.json()["facts"]["f.small_card_10m"] == 0

            r3 = await c.post("/decide", json=_card(3, "2026-12-10T22:05:00+06:00", 101))
            assert r3.json()["decision"] == "APPROVE"
            assert r3.json()["facts"]["f.small_card_10m"] == 1

            r4 = await c.post("/decide", json=_card(4, "2026-12-10T22:06:00+06:00", 100))
            assert r4.json()["decision"] == "APPROVE"
            assert r4.json()["facts"]["f.small_card_10m"] == 1

            # seq=5 at +10m (22:10:00): both seq=2 (22:00:00, inclusive!) and seq=4 (22:06:00) count -> 2 -> DECLINE
            r5 = await c.post("/decide", json=_card(5, "2026-12-10T22:10:00+06:00", 5000))
            b5 = r5.json()
            assert b5["decision"] == "DECLINE"
            assert b5["matched_rules"] == ["R-SMALL-CARD"]
            assert b5["reason_codes"] == ["CARD_TESTING"]
            assert b5["facts"]["f.small_card_10m"] == 2

            # Merchant country "BD" + category "GAMBLING" (when small_card_10m < 2 at 22:25:00) -> DECLINE by R-MERCH
            r6 = await c.post("/decide", json=_card(6, "2026-12-10T22:25:00+06:00", 500, category="GAMBLING", country="BD"))
            b6 = r6.json()
            assert b6["decision"] == "DECLINE"
            assert b6["matched_rules"] == ["R-MERCH"]

            # 2 device events >= 10000 (10000 boundary + MFS_CASHOUT 15000) -> 3rd triggers R-DEV-BIG HOLD
            r7 = await c.post("/decide", json=_transfer("S-REG", 7, ts="2026-12-10T22:30:00+06:00", amount=10000))
            assert r7.json()["decision"] == "APPROVE"
            assert r7.json()["facts"]["f.dev_big_60m"] == 0

            # 9999 should NOT count
            r8 = await c.post("/decide", json=_transfer("S-REG", 8, ts="2026-12-10T22:35:00+06:00", amount=9999))
            assert r8.json()["decision"] == "APPROVE"
            assert r8.json()["facts"]["f.dev_big_60m"] == 1

            r9 = await c.post("/decide", json=_transfer("S-REG", 9, ts="2026-12-10T22:40:00+06:00", amount=12000))
            assert r9.json()["decision"] == "APPROVE"
            assert r9.json()["facts"]["f.dev_big_60m"] == 1

            r10 = await c.post("/decide", json=_transfer("S-REG", 10, ts="2026-12-10T22:50:00+06:00", amount=500))
            b10 = r10.json()
            assert b10["decision"] == "HOLD"
            assert b10["matched_rules"] == ["R-DEV-BIG"]
            assert b10["reason_codes"] == ["MULE_ACTIVITY"]
            assert b10["facts"]["f.dev_big_60m"] == 2

    _run(execute())


def test_regression_4_issues_end_to_end() -> None:
    def _login(session_id: str, seq: int, ts: str, success: bool) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "seq": seq,
            "type": "LOGIN",
            "ts": ts,
            "received_at": ts,
            "customer": _cust("C-1"),
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": success,
        }

    # 1 & 2: device risk score is missing or null (true) + failed logins during previous 45m >= 2
    rules_login = [
        {
            "id": "R-DEV-RISK",
            "priority": 10,
            "enabled": True,
            "text": (
                "If all of these: "
                "the device risk score is missing or null, "
                "and the number of failed logins by this customer during the previous 45 minutes is at least 2, "
                "then decline it as an account takeover, and don\u2019t check any further rules."
            ),
        },
    ]

    # 3 & 4: event type in ["TRANSFER", "CARD_TXN"] + curly apostrophe inside quoted literal
    rules_types = [
        {
            "id": "R-TYPES",
            "priority": 10,
            "enabled": True,
            "text": (
                "If the event type is one of these: a transfer or a card payment, "
                "then hold it for the analysts as card testing, and don\u2019t check any further rules."
            ),
        },
    ]

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            # Session A: 1 login outside 45m window (22:00), 2 logins inside 45m window (22:20, 22:40) before 23:00
            await c.post(
                "/decide",
                json=_start_event(
                    "S-REG4-A",
                    rules=rules_login,
                    accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                ),
            )
            await c.post("/decide", json=_login("S-REG4-A", 2, "2026-12-10T22:00:00+06:00", False))
            await c.post("/decide", json=_login("S-REG4-A", 3, "2026-12-10T22:20:00+06:00", False))

            # At 22:40:00 -> 2 failed logins in previous 45m (22:00 and 22:20) -> DECLINE
            r4 = await c.post("/decide", json=_transfer("S-REG4-A", 4, ts="2026-12-10T22:40:00+06:00", amount=500))
            b4 = r4.json()
            assert b4["decision"] == "DECLINE"
            assert b4["facts"] == {"f.failed_logins_45m": 2}

            # At 23:00:00 (after adding another failed login at 22:50:00, while 22:00 is outside [22:15, 23:00]) -> still 2 -> DECLINE
            await c.post("/decide", json=_login("S-REG4-A", 5, "2026-12-10T22:50:00+06:00", False))
            r6 = await c.post("/decide", json=_transfer("S-REG4-A", 6, ts="2026-12-10T23:00:00+06:00", amount=500))
            b6 = r6.json()
            assert b6["decision"] == "DECLINE"
            assert b6["facts"] == {"f.failed_logins_45m": 2}

            # At 23:06:00 -> only 22:50:00 is inside [22:21, 23:06] (1 inside, 2 outside) -> APPROVE
            r7 = await c.post("/decide", json=_transfer("S-REG4-A", 7, ts="2026-12-10T23:06:00+06:00", amount=500))
            b7 = r7.json()
            assert b7["decision"] == "APPROVE"
            assert b7["facts"] == {"f.failed_logins_45m": 1}

            # Session B: TRANSFER -> HOLD, CARD_TXN -> HOLD, BILL_PAY -> APPROVE
            await c.post(
                "/decide",
                json=_start_event(
                    "S-REG4-B",
                    rules=rules_types,
                    accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                    hold_cap=5,
                ),
            )
            rt = await c.post("/decide", json=_transfer("S-REG4-B", 2, amount=500))
            assert rt.json()["decision"] == "HOLD"

            rc = await c.post("/decide", json={
                "session_id": "S-REG4-B", "seq": 3, "type": "CARD_TXN",
                "ts": "2026-12-10T22:06:00+06:00", "received_at": "2026-12-10T22:06:00+06:00",
                "customer": _cust("C-1"), "account_id": "A-1", "amount": 500, "card_id": "CARD-1",
                "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"}, "entry_mode": "ONLINE",
            })
            assert rc.json()["decision"] == "HOLD"

            rb = await c.post("/decide", json={
                "session_id": "S-REG4-B", "seq": 4, "type": "BILL_PAY",
                "ts": "2026-12-10T22:07:00+06:00", "received_at": "2026-12-10T22:07:00+06:00",
                "customer": _cust("C-1"), "account_id": "A-1", "amount": 500, "biller_category": "ELECTRICITY",
            })
            assert rb.json()["decision"] == "APPROVE"

    _run(execute())


def test_card_inner_cutoff_decisions_100_200_1000() -> None:
    def _card(session_id: str, seq: int, ts: str, amount: int) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "seq": seq,
            "type": "CARD_TXN",
            "ts": ts,
            "received_at": ts,
            "customer": _cust("C-1"),
            "account_id": "A-1",
            "amount": amount,
            "card_id": "CARD-CUT",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            "entry_mode": "ONLINE",
        }

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            for cutoff in (100, 200, 1000):
                sid = f"S-CUTOFF-{cutoff}"
                rules = [
                    {
                        "id": f"R-CUT-{cutoff}",
                        "priority": 10,
                        "enabled": True,
                        "text": (
                            f"If the number of earlier card payments on the same card of {cutoff} Taka or less "
                            "in the 10 minutes before this one is at least 2, "
                            "then decline it as card testing, and keep checking the rest."
                        ),
                    }
                ]
                await c.post(
                    "/decide",
                    json=_start_event(
                        sid,
                        rules=rules,
                        accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                    ),
                )

                # With zero prior payments, all three cutoffs must APPROVE
                r2 = await c.post("/decide", json=_card(sid, 2, "2026-12-10T22:00:00+06:00", cutoff))
                b2 = r2.json()
                assert b2["decision"] == "APPROVE", (cutoff, b2)
                assert b2["matched_rules"] == []

                # Second qualifying payment (only 1 prior) -> APPROVE
                r3 = await c.post("/decide", json=_card(sid, 3, "2026-12-10T22:02:00+06:00", cutoff))
                assert r3.json()["decision"] == "APPROVE"

                # Third payment (2 qualifying prior payments): only 100-Taka rule DECLINEs; 200 and 1000 APPROVE
                r4 = await c.post("/decide", json=_card(sid, 4, "2026-12-10T22:04:00+06:00", 500))
                b4 = r4.json()
                if cutoff == 100:
                    assert b4["decision"] == "DECLINE"
                    assert b4["reason_codes"] == ["CARD_TESTING"]
                    assert b4["matched_rules"] == ["R-CUT-100"]
                    assert b4["facts"] == {"f.small_card_10m": 2}
                else:
                    assert b4["decision"] == "APPROVE"
                    assert b4["reason_codes"] == ["NONE"]
                    assert b4["matched_rules"] == []
                    assert b4["facts"] == {}

    _run(execute())


def test_reason_codes_only_from_winning_decision_rules() -> None:
    rules = [
        {
            "id": "R-HOLD-MULE",
            "priority": 10,
            "enabled": True,
            "text": "If the amount is 1000 Taka or more, then hold it for the analysts as mule activity, and keep checking the rest.",
        },
        {
            "id": "R-DEC-ATO",
            "priority": 20,
            "enabled": True,
            "text": "If the amount is 2000 Taka or more, then decline it as an account takeover, and keep checking the rest.",
        },
        {
            "id": "R-DEC-SCAM",
            "priority": 30,
            "enabled": True,
            "text": "If the amount is 3000 Taka or more, then decline it as a social engineering scam, and keep checking the rest.",
        },
    ]

    async def execute() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
            await c.post(
                "/decide",
                json=_start_event(
                    "S-WIN-REASONS",
                    rules=rules,
                    accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
                ),
            )
            r = await c.post("/decide", json=_transfer("S-WIN-REASONS", 2, amount=3500))
            b = r.json()
            assert b["decision"] == "DECLINE"
            assert b["matched_rules"] == ["R-HOLD-MULE", "R-DEC-ATO", "R-DEC-SCAM"]
            # Must include reasons ONLY from winning DECLINE rules, NOT R-HOLD-MULE!
            assert b["reason_codes"] == ["ACCOUNT_TAKEOVER", "SOCIAL_ENGINEERING_SCAM"]

    _run(execute())
