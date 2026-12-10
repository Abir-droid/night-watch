"""Validation, schemas, constants, and error types for Night Watch."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

EVENT_TYPES = frozenset({
    "ANALYST_VERDICT",
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "RULES_UPDATE",
    "SALARY_CREDIT",
    "SESSION_END",
    "SESSION_START",
    "SIM_SWAP",
    "TRANSFER",
})

MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

SEGMENTS = frozenset({"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"})
AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})
RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
ENTRY_MODES = frozenset({"ONLINE", "POS"})
VERDICTS = frozenset({"FRAUD", "LEGIT"})

DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE"})
FRAUD_REASONS = frozenset({
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
})

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    """Raised when an incoming request fails validation and must return 4xx."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and len(val) > 0


def parse_ts(val: Any) -> datetime:
    if not isinstance(val, str) or not TS_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return datetime.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def parse_date(val: Any) -> date:
    if not isinstance(val, str) or not DATE_RE.match(val):
        raise ValidationError(400, "INVALID_FIELD")
    try:
        return date.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError(400, "INVALID_FIELD") from exc


def require_field(obj: dict[str, Any], key: str) -> Any:
    if key not in obj or obj[key] is None:
        raise ValidationError(400, "MISSING_FIELD")
    return obj[key]


def require_str(obj: dict[str, Any], key: str, allow_empty: bool = True) -> str:
    val = require_field(obj, key)
    if not isinstance(val, str) or (not allow_empty and len(val) == 0):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def require_int(obj: dict[str, Any], key: str, min_val: int | None = None) -> int:
    val = require_field(obj, key)
    if not is_strict_int(val):
        raise ValidationError(400, "INVALID_FIELD")
    if min_val is not None and val < min_val:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def require_bool(obj: dict[str, Any], key: str) -> bool:
    val = require_field(obj, key)
    if not isinstance(val, bool):
        raise ValidationError(400, "INVALID_FIELD")
    return val


def require_enum(obj: dict[str, Any], key: str, allowed: frozenset[str]) -> str:
    val = require_str(obj, key)
    if val not in allowed:
        raise ValidationError(400, "INVALID_FIELD")
    return val


def validate_customer(obj: dict[str, Any]) -> None:
    cust = require_field(obj, "customer")
    if not isinstance(cust, dict):
        raise ValidationError(400, "INVALID_FIELD")
    require_str(cust, "id", allow_empty=False)
    require_enum(cust, "segment", SEGMENTS)
    require_enum(cust, "age_band", AGE_BANDS)
    require_int(cust, "account_age_days", min_val=0)
    require_int(cust, "last_active_days", min_val=0)
    require_int(cust, "avg_monthly_out", min_val=0)
    require_str(cust, "home_geo", allow_empty=False)


def validate_envelope(event: Any) -> tuple[str, int, str, datetime]:
    if not isinstance(event, dict):
        raise ValidationError(400, "MALFORMED_JSON")

    session_id = require_str(event, "session_id", allow_empty=False)
    seq = require_int(event, "seq", min_val=1)
    ev_type = require_field(event, "type")
    if not isinstance(ev_type, str):
        raise ValidationError(400, "INVALID_FIELD")
    if ev_type not in EVENT_TYPES:
        raise ValidationError(400, "UNKNOWN_TYPE")

    ts_raw = require_field(event, "ts")
    ts_dt = parse_ts(ts_raw)
    recv_raw = require_field(event, "received_at")
    parse_ts(recv_raw)

    return session_id, seq, ev_type, ts_dt


def validate_event_body(event: dict[str, Any], ev_type: str) -> None:
    """Validate type-specific fields (excluding session existence and account membership)."""
    if ev_type == "SESSION_START":
        if event["seq"] != 1:
            raise ValidationError(400, "INVALID_FIELD")
        cfg = require_field(event, "config")
        if not isinstance(cfg, dict):
            raise ValidationError(400, "INVALID_FIELD")
        parse_ts(require_field(cfg, "night_start"))
        parse_ts(require_field(cfg, "night_end"))
        require_int(cfg, "hold_capacity_per_hour", min_val=0)
        require_int(cfg, "gap_timeout_ms", min_val=0)
        accounts = require_field(cfg, "accounts")
        if not isinstance(accounts, list):
            raise ValidationError(400, "INVALID_FIELD")
        for acc in accounts:
            if not isinstance(acc, dict):
                raise ValidationError(400, "INVALID_FIELD")
            require_str(acc, "account_id", allow_empty=False)
            require_str(acc, "customer_id", allow_empty=False)
            require_int(acc, "balance", min_val=0)
        rules = require_field(cfg, "rules")
        if not isinstance(rules, dict):
            raise ValidationError(400, "INVALID_FIELD")
        return

    if ev_type == "SESSION_END":
        return

    if ev_type == "RULES_UPDATE":
        rules = require_field(event, "rules")
        if not isinstance(rules, dict):
            raise ValidationError(400, "INVALID_FIELD")
        return

    if ev_type == "ANALYST_VERDICT":
        require_int(event, "ref_seq", min_val=1)
        require_enum(event, "verdict", VERDICTS)
        return

    # All remaining events require customer block
    validate_customer(event)

    if ev_type == "LOGIN":
        require_str(event, "device_id", allow_empty=False)
        require_str(event, "geo", allow_empty=False)
        require_bool(event, "success")
    elif ev_type == "DEVICE_CHANGE":
        require_str(event, "old_device_id", allow_empty=False)
        require_str(event, "new_device_id", allow_empty=False)
    elif ev_type == "SIM_SWAP":
        pass
    elif ev_type == "PASSWORD_RESET":
        require_str(event, "device_id", allow_empty=False)
        require_str(event, "method", allow_empty=False)
    elif ev_type == "BENEFICIARY_ADD":
        ben = require_field(event, "beneficiary")
        if not isinstance(ben, dict):
            raise ValidationError(400, "INVALID_FIELD")
        require_str(ben, "account_id", allow_empty=False)
        require_str(ben, "bank", allow_empty=False)
        require_str(ben, "name", allow_empty=False)
    elif ev_type == "TRANSFER":
        require_str(event, "account_id", allow_empty=False)
        require_int(event, "amount", min_val=1)
        require_enum(event, "rail", RAILS)
        require_str(event, "device_id", allow_empty=False)
        require_str(event, "geo", allow_empty=False)
        cp = require_field(event, "counterparty")
        if not isinstance(cp, dict):
            raise ValidationError(400, "INVALID_FIELD")
        require_str(cp, "account_id", allow_empty=False)
        require_str(cp, "bank", allow_empty=False)
        require_str(cp, "name", allow_empty=False)
        if "first_seen" not in cp:
            raise ValidationError(400, "MISSING_FIELD")
        if cp["first_seen"] is not None:
            parse_date(cp["first_seen"])
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")
    elif ev_type == "MFS_CASHOUT":
        require_str(event, "account_id", allow_empty=False)
        require_int(event, "amount", min_val=1)
        require_str(event, "agent_id", allow_empty=False)
        require_str(event, "geo", allow_empty=False)
        if "memo" in event and event["memo"] is not None and not isinstance(event["memo"], str):
            raise ValidationError(400, "INVALID_FIELD")
    elif ev_type == "CARD_TXN":
        require_str(event, "account_id", allow_empty=False)
        require_int(event, "amount", min_val=1)
        require_str(event, "card_id", allow_empty=False)
        merch = require_field(event, "merchant")
        if not isinstance(merch, dict):
            raise ValidationError(400, "INVALID_FIELD")
        require_str(merch, "id", allow_empty=False)
        require_str(merch, "category", allow_empty=False)
        require_str(merch, "country", allow_empty=False)
        require_enum(event, "entry_mode", ENTRY_MODES)
    elif ev_type == "BILL_PAY":
        require_str(event, "account_id", allow_empty=False)
        require_int(event, "amount", min_val=1)
        require_str(event, "biller_category", allow_empty=False)
    elif ev_type == "SALARY_CREDIT":
        require_str(event, "account_id", allow_empty=False)
        require_int(event, "amount", min_val=1)
        require_str(event, "source", allow_empty=False)
    elif ev_type == "REMITTANCE_IN":
        require_str(event, "account_id", allow_empty=False)
        require_int(event, "amount", min_val=1)
        require_str(event, "source_country", allow_empty=False)
