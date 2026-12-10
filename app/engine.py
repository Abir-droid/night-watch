"""Night Watch session state, out-of-order sequencing, idempotency, and bank pipeline."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.compiler import CompilationError, CompiledRule, CompiledRuleset, compile_ruleset
from app.features import (
    ALL_KNOWN_KEYWORDS,
    HistoryEntry,
    collect_referenced_facts,
    compute_fact,
    eval_condition,
)
from app.models import (
    MONEY_IN_TYPES,
    MONEY_OUT_TYPES,
    MONEY_TYPES,
    ValidationError,
    validate_envelope,
    validate_event_body,
)

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


def _reject_json_constant(arg: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {arg}")


def canonical_payload(obj: dict[str, Any]) -> str:
    # A duplicate delivery may have a different received_at timestamp
    normalized = {k: v for k, v in obj.items() if k != "received_at"}
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass
class AccountState:
    account_id: str
    customer_id: str
    available: int


@dataclass
class OpenHold:
    seq: int
    sender_account_id: str
    amount: int
    is_internal: bool
    receiver_account_id: str | None


@dataclass
class BufferedEvent:
    seq: int
    payload_str: str
    event: dict[str, Any]
    ev_type: str
    ts_dt: datetime
    ts_epoch: int
    future: asyncio.Future[tuple[int, dict[str, Any]]]


@dataclass
class SessionState:
    session_id: str
    hold_capacity_per_hour: int
    gap_timeout_ms: int
    accounts: dict[str, AccountState]
    ruleset: CompiledRuleset
    next_seq: int = 2
    frozen_accounts: set[str] = field(default_factory=set)
    holds_by_hour: dict[str, int] = field(default_factory=dict)
    open_holds: dict[int, OpenHold] = field(default_factory=dict)
    processed_transfers: dict[int, str] = field(default_factory=dict)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    beneficiary_adds: dict[tuple[str, str], int] = field(default_factory=dict)
    history: list[HistoryEntry] = field(default_factory=list)
    payloads: dict[int, str] = field(default_factory=dict)
    responses: dict[int, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    buffered: dict[int, BufferedEvent] = field(default_factory=dict)
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    pump_task: asyncio.Task[None] | None = None


def _collect_all_rule_facts(rules: list[CompiledRule]) -> set[str]:
    out: set[str] = set()

    def walk(cond: dict[str, Any]) -> None:
        if "all" in cond:
            for c in cond["all"]:
                walk(c)
        elif "any" in cond:
            for c in cond["any"]:
                walk(c)
        elif "not" in cond:
            walk(cond["not"])
        elif "fact" in cond:
            f = cond["fact"]
            if f in ALL_KNOWN_KEYWORDS:
                out.add(f)

    for r in rules:
        walk(r.when)
    return out


class NightWatchEngine:
    """Thread/async-safe multi-session rule engine and banking ledger."""

    def __init__(self) -> None:
        self.sessions: dict[str, SessionState] = {}

    def _ensure_pump(self, session: SessionState) -> None:
        if session.pump_task is None or session.pump_task.done():
            session.pump_task = asyncio.create_task(self._pump_loop(session))

    async def _pump_loop(self, session: SessionState) -> None:
        loop = asyncio.get_running_loop()
        gap_sec = session.gap_timeout_ms / 1000.0
        gap_deadline: float | None = None

        while session.buffered:
            if session.next_seq in session.buffered:
                gap_deadline = None
                item = session.buffered.pop(session.next_seq)
                try:
                    result = self._process_in_order(
                        session, item.seq, item.event, item.ev_type, item.ts_dt, item.ts_epoch
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    if not item.future.done():
                        item.future.set_exception(exc)
                else:
                    session.payloads[item.seq] = item.payload_str
                    session.responses[item.seq] = result
                    if not item.future.done():
                        item.future.set_result(result)
                session.next_seq += 1
                continue

            # Waiting for missing next_seq while higher seqs are buffered
            now = loop.time()
            if gap_deadline is None:
                gap_deadline = now + gap_sec
            remaining = gap_deadline - now
            if remaining <= 0:
                # Give up on missing slot(s) and jump to earliest buffered seq
                session.next_seq = min(session.buffered.keys())
                gap_deadline = None
                continue

            session.wake_event.clear()
            if session.next_seq in session.buffered:
                continue
            try:
                await asyncio.wait_for(session.wake_event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass

    async def handle_event(self, raw_body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            event = json.loads(raw_body, parse_constant=_reject_json_constant)
        except Exception as exc:
            raise ValidationError(400, "MALFORMED_JSON") from exc

        session_id, seq, ev_type, ts_dt = validate_envelope(event)
        validate_event_body(event, ev_type)
        payload_str = canonical_payload(event)

        if ev_type == "SESSION_START":
            return self._handle_session_start(session_id, seq, event, ts_dt, payload_str)

        session = self.sessions.get(session_id)
        if session is None:
            raise ValidationError(400, "UNKNOWN_SESSION")

        if ev_type in MONEY_TYPES:
            acc_id = event["account_id"]
            if acc_id not in session.accounts:
                raise ValidationError(400, "UNKNOWN_ACCOUNT")
            if ev_type == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_acc = event["counterparty"]["account_id"]
                if cp_acc not in session.accounts:
                    raise ValidationError(400, "UNKNOWN_ACCOUNT")

        # Idempotency check on already processed seqs
        if seq in session.responses:
            if session.payloads[seq] == payload_str:
                return session.responses[seq]
            return 409, {"error": "PAYLOAD_MISMATCH"}

        # Duplicate / mismatch check on currently buffered seqs
        if seq in session.buffered:
            existing = session.buffered[seq]
            if existing.payload_str == payload_str:
                return await existing.future
            return 409, {"error": "PAYLOAD_MISMATCH"}

        # Stale seq check (slot skipped after gap timeout)
        if seq < session.next_seq:
            return 409, {"error": "STALE_SEQ"}

        ts_epoch = int(ts_dt.timestamp())

        # Fast path: seq == session.next_seq and nothing else buffered ahead of it
        if seq == session.next_seq and not session.buffered:
            result = self._process_in_order(session, seq, event, ev_type, ts_dt, ts_epoch)
            session.payloads[seq] = payload_str
            session.responses[seq] = result
            session.next_seq += 1
            return result

        # Buffer for ordering (or ahead of buffered items)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
        session.buffered[seq] = BufferedEvent(
            seq=seq,
            payload_str=payload_str,
            event=event,
            ev_type=ev_type,
            ts_dt=ts_dt,
            ts_epoch=ts_epoch,
            future=fut,
        )
        session.wake_event.set()
        self._ensure_pump(session)
        return await fut

    def _handle_session_start(
        self,
        session_id: str,
        seq: int,
        event: dict[str, Any],
        ts_dt: datetime,
        payload_str: str,
    ) -> tuple[int, dict[str, Any]]:
        if session_id in self.sessions:
            session = self.sessions[session_id]
            if seq in session.responses:
                if session.payloads[seq] == payload_str:
                    return session.responses[seq]
                return 409, {"error": "PAYLOAD_MISMATCH"}
            return 409, {"error": "PAYLOAD_MISMATCH"}

        cfg = event["config"]
        accounts = {
            acc["account_id"]: AccountState(
                account_id=acc["account_id"],
                customer_id=acc["customer_id"],
                available=acc["balance"],
            )
            for acc in cfg["accounts"]
        }

        raw_rules = cfg["rules"]
        try:
            compiled = compile_ruleset(raw_rules)
            resp: tuple[int, dict[str, Any]] = (200, dict(ACK_BODY))
        except CompilationError:
            default_obj = raw_rules.get("default", {}) if isinstance(raw_rules, dict) else {}
            compiled = CompiledRuleset(
                version=raw_rules.get("version", "FAILED") if isinstance(raw_rules, dict) else "FAILED",
                default_decision=default_obj.get("decision", "APPROVE"),
                default_reason=default_obj.get("reason", "NONE"),
                rules=[],
                referenced_facts=[],
            )
            resp = (422, {"error": "COMPILATION_FAILED"})

        session = SessionState(
            session_id=session_id,
            hold_capacity_per_hour=cfg["hold_capacity_per_hour"],
            gap_timeout_ms=cfg["gap_timeout_ms"],
            accounts=accounts,
            ruleset=compiled,
            next_seq=2,
        )
        session.history.append(
            HistoryEntry(
                seq=seq,
                ev_type="SESSION_START",
                ts_dt=ts_dt,
                ts_epoch=int(ts_dt.timestamp()),
                event=event,
            )
        )
        session.payloads[seq] = payload_str
        session.responses[seq] = resp
        self.sessions[session_id] = session
        return resp

    def _process_in_order(
        self,
        session: SessionState,
        seq: int,
        event: dict[str, Any],
        ev_type: str,
        ts_dt: datetime,
        ts_epoch: int,
    ) -> tuple[int, dict[str, Any]]:
        if ev_type == "RULES_UPDATE":
            try:
                compiled = compile_ruleset(event["rules"])
                session.ruleset = compiled
                resp: tuple[int, dict[str, Any]] = (200, dict(ACK_BODY))
            except CompilationError:
                resp = (422, {"error": "COMPILATION_FAILED"})
            session.history.append(
                HistoryEntry(seq=seq, ev_type=ev_type, ts_dt=ts_dt, ts_epoch=ts_epoch, event=event)
            )
            return resp

        if ev_type == "BENEFICIARY_ADD":
            cid = event["customer"]["id"]
            cp_acc = event["beneficiary"]["account_id"]
            session.beneficiary_adds[(cid, cp_acc)] = ts_epoch
            session.history.append(
                HistoryEntry(seq=seq, ev_type=ev_type, ts_dt=ts_dt, ts_epoch=ts_epoch, event=event)
            )
            return 200, dict(ACK_BODY)

        if ev_type == "ANALYST_VERDICT":
            self._apply_analyst_verdict(session, event)
            session.history.append(
                HistoryEntry(seq=seq, ev_type=ev_type, ts_dt=ts_dt, ts_epoch=ts_epoch, event=event)
            )
            return 200, dict(ACK_BODY)

        if ev_type not in MONEY_TYPES:
            # LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, SESSION_END
            session.history.append(
                HistoryEntry(seq=seq, ev_type=ev_type, ts_dt=ts_dt, ts_epoch=ts_epoch, event=event)
            )
            return 200, dict(ACK_BODY)

        # Money events (Pipeline steps 1-7)
        body = self._run_money_pipeline(session, seq, event, ev_type, ts_dt, ts_epoch)
        session.history.append(
            HistoryEntry(seq=seq, ev_type=ev_type, ts_dt=ts_dt, ts_epoch=ts_epoch, event=event)
        )
        return 200, body

    def _apply_analyst_verdict(self, session: SessionState, event: dict[str, Any]) -> None:
        ref_seq = event["ref_seq"]
        verdict = event["verdict"]

        if verdict == "FRAUD" and ref_seq in session.processed_transfers:
            session.confirmed_fraud_payees.add(session.processed_transfers[ref_seq])

        open_hold = session.open_holds.pop(ref_seq, None)
        if open_hold is None:
            return

        if verdict == "FRAUD":
            # Release reserved funds back to sender
            session.accounts[open_hold.sender_account_id].available += open_hold.amount
        elif verdict == "LEGIT":
            # Capture: sender already had reserved deduction; credit INTERNAL receiver if applicable
            if open_hold.is_internal and open_hold.receiver_account_id is not None:
                session.accounts[open_hold.receiver_account_id].available += open_hold.amount

    def _run_money_pipeline(
        self,
        session: SessionState,
        seq: int,
        event: dict[str, Any],
        ev_type: str,
        ts_dt: datetime,
        ts_epoch: int,
    ) -> dict[str, Any]:
        acc_id = event["account_id"]
        amount = event["amount"]
        acc = session.accounts[acc_id]

        # Step 1: Money coming in
        if ev_type in MONEY_IN_TYPES:
            acc.available += amount
            return {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.available,
                "explanation": f"APPROVE incoming {ev_type} of {amount} Taka.",
            }

        # Record transfer counterparty for future ANALYST_VERDICT fraud confirmation
        if ev_type == "TRANSFER":
            session.processed_transfers[seq] = event["counterparty"]["account_id"]

        # Step 2: Frozen account
        if acc_id in session.frozen_accounts:
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.available,
                "explanation": f"DECLINE: account {acc_id} is frozen.",
            }

        # Step 3: Funds
        if acc.available < amount:
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": acc.available,
                "explanation": f"DECLINE: available balance {acc.available} is lower than {amount}.",
            }

        # Step 4: Rule engine
        ruleset = session.ruleset
        all_needed_facts = _collect_all_rule_facts(ruleset.rules)
        all_fact_values: dict[str, Any] = {}
        for fname in all_needed_facts:
            all_fact_values[fname] = compute_fact(
                fname,
                event,
                ev_type,
                ts_dt,
                ts_epoch,
                acc.available,
                session.confirmed_fraud_payees,
                session.beneficiary_adds,
                session.history,
            )

        # Build graded `facts` object: only built-in facts and f.* features referenced by enabled rules
        response_facts: dict[str, Any] = {
            fname: all_fact_values.get(fname)
            for fname in ruleset.referenced_facts
        }

        matched_list: list[CompiledRule] = []
        for rule in ruleset.rules:
            if eval_condition(rule.when, all_fact_values):
                matched_list.append(rule)
                if rule.stop:
                    break

        matched_ids = [r.id for r in matched_list]

        if not matched_list:
            decision = ruleset.default_decision
            reason_codes = [ruleset.default_reason]
        else:
            # Highest severity among matched rules: DECLINE > HOLD > APPROVE
            decisions_set = {r.decision for r in matched_list}
            if "DECLINE" in decisions_set:
                decision = "DECLINE"
            elif "HOLD" in decisions_set:
                decision = "HOLD"
            else:
                decision = "APPROVE"

            reasons: list[str] = []
            for r in matched_list:
                if r.decision == decision and r.reason != "NONE" and r.reason not in reasons:
                    reasons.append(r.reason)
            reason_codes = reasons if reasons else ["NONE"]

        # Step 5: Hold capacity
        if decision == "HOLD":
            hour_key = ts_dt.strftime("%Y-%m-%dT%H")
            used = session.holds_by_hour.get(hour_key, 0)
            if used >= session.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                session.holds_by_hour[hour_key] = used + 1

        # Step 6: Freeze
        actions: list[dict[str, str]] = []
        if decision == "DECLINE" and any(r.decision == "DECLINE" and r.freeze for r in matched_list):
            actions = [{"type": "FREEZE", "account_id": acc_id}]
            session.frozen_accounts.add(acc_id)

        # Step 7: Apply money effect & balance_after
        if decision == "APPROVE":
            acc.available -= amount
            if ev_type == "TRANSFER" and event["rail"] == "INTERNAL":
                cp_acc = event["counterparty"]["account_id"]
                session.accounts[cp_acc].available += amount
        elif decision == "HOLD":
            acc.available -= amount
            is_internal = ev_type == "TRANSFER" and event["rail"] == "INTERNAL"
            cp_acc = event["counterparty"]["account_id"] if is_internal else None
            session.open_holds[seq] = OpenHold(
                seq=seq,
                sender_account_id=acc_id,
                amount=amount,
                is_internal=is_internal,
                receiver_account_id=cp_acc,
            )

        facts_str = ", ".join(
            f"{k}={json.dumps(v)}" for k, v in response_facts.items()
        )
        rules_str = ", ".join(matched_ids) if matched_ids else "default"
        reasons_str = ", ".join(reason_codes)
        explanation = f"{decision} by {rules_str} ({reasons_str})" + (
            f"; facts: {facts_str}." if facts_str else "."
        )

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_ids,
            "actions": actions,
            "balance_after": acc.available,
            "facts": response_facts,
            "explanation": explanation,
        }
