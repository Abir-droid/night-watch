"""Built-in facts, historical features, and strict rule-leaf evaluation."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable

from app.models import MONEY_OUT_TYPES

EVENT_FIELD_KEYWORDS = frozenset({
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
})

BUILTIN_FACT_KEYWORDS = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})


def _get_nested(obj: dict[str, Any], dotted: str) -> Any:
    cur: Any = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
        if cur is None:
            return None
    if isinstance(cur, (dict, list)):
        return None
    return cur


def _key_account(ev: dict[str, Any]) -> Any:
    return ev.get("account_id")


def _key_customer(ev: dict[str, Any]) -> Any:
    cust = ev.get("customer")
    return cust.get("id") if isinstance(cust, dict) else None


def _key_card(ev: dict[str, Any]) -> Any:
    return ev.get("card_id")


def _key_device(ev: dict[str, Any]) -> Any:
    return ev.get("device_id")


def _key_counterparty(ev: dict[str, Any]) -> Any:
    cp = ev.get("counterparty")
    return cp.get("account_id") if isinstance(cp, dict) else None


@dataclass(frozen=True)
class HistoryEntry:
    seq: int
    ev_type: str
    ts_dt: datetime
    ts_epoch: int
    event: dict[str, Any]


@dataclass(frozen=True)
class FeatureSpec:
    kind: str  # count, sum, max, distinct, mins_since, latest_val
    event_types: frozenset[str]
    key_fn: Callable[[dict[str, Any]], Any]
    window_mins: int | None = None
    include_current: bool = False
    default: Any = 0
    filter_fn: Callable[[dict[str, Any]], bool] | None = None
    value_fn: Callable[[dict[str, Any]], Any] | None = None


def _val_amount(ev: dict[str, Any]) -> Any:
    v = ev.get("amount")
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _val_agent(ev: dict[str, Any]) -> Any:
    return ev.get("agent_id")


def _val_account(ev: dict[str, Any]) -> Any:
    return ev.get("account_id")


def _val_customer_id(ev: dict[str, Any]) -> Any:
    cust = ev.get("customer")
    return cust.get("id") if isinstance(cust, dict) else None


def _val_device(ev: dict[str, Any]) -> Any:
    return ev.get("device_id")


def _val_memo(ev: dict[str, Any]) -> Any:
    return ev.get("memo")


def _val_method(ev: dict[str, Any]) -> Any:
    return ev.get("method")


def _val_new_device(ev: dict[str, Any]) -> Any:
    return ev.get("new_device_id")


def _filt_login_fail(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _filt_login_ok(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _filt_amount_ge_10000(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt >= 10000


def _filt_amount_le_100(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return isinstance(amt, int) and not isinstance(amt, bool) and amt <= 100


def _filt_new_cp(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    return isinstance(cp, dict) and cp.get("first_seen") is None


OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
OUT_MEMO_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT"})

FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        kind="distinct", event_types=frozenset({"MFS_CASHOUT"}),
        key_fn=_key_account, window_mins=90, include_current=True, default=0,
        value_fn=_val_agent,
    ),
    "f.bills_20m": FeatureSpec(
        kind="count", event_types=frozenset({"BILL_PAY"}),
        key_fn=_key_account, window_mins=20, include_current=False, default=0,
    ),
    "f.card_30m": FeatureSpec(
        kind="count", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=30, include_current=False, default=0,
    ),
    "f.card_cnt_5m": FeatureSpec(
        kind="count", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=5, include_current=False, default=0,
    ),
    "f.card_count_10m": FeatureSpec(
        kind="count", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=10, include_current=False, default=0,
    ),
    "f.card_max_120m": FeatureSpec(
        kind="max", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=120, include_current=True, default=None,
        value_fn=_val_amount,
    ),
    "f.card_max_30m": FeatureSpec(
        kind="max", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=30, include_current=False, default=None,
        value_fn=_val_amount,
    ),
    "f.card_txn_15m": FeatureSpec(
        kind="count", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=15, include_current=False, default=0,
    ),
    "f.cash_count_60m": FeatureSpec(
        kind="count", event_types=frozenset({"MFS_CASHOUT"}),
        key_fn=_key_customer, window_mins=60, include_current=False, default=0,
    ),
    "f.cash_max_45m": FeatureSpec(
        kind="max", event_types=frozenset({"MFS_CASHOUT"}),
        key_fn=_key_account, window_mins=45, include_current=False, default=None,
        value_fn=_val_amount,
    ),
    "f.cashouts_10m": FeatureSpec(
        kind="count", event_types=frozenset({"MFS_CASHOUT"}),
        key_fn=_key_account, window_mins=10, include_current=False, default=0,
    ),
    "f.cp_senders_30m": FeatureSpec(
        kind="distinct", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_counterparty, window_mins=30, include_current=True, default=0,
        value_fn=_val_account,
    ),
    "f.cust_amt_60m": FeatureSpec(
        kind="sum", event_types=frozenset({"TRANSFER", "LOGIN"}),
        key_fn=_key_customer, window_mins=60, include_current=False, default=0,
        value_fn=_val_amount,
    ),
    "f.dev_big_60m": FeatureSpec(
        kind="count", event_types=OUT_MEMO_TYPES,
        key_fn=_key_device, window_mins=60, include_current=False, default=0,
        filter_fn=_filt_amount_ge_10000,
    ),
    "f.dev_fail_30m": FeatureSpec(
        kind="count", event_types=frozenset({"LOGIN"}),
        key_fn=_key_device, window_mins=30, include_current=False, default=0,
        filter_fn=_filt_login_fail,
    ),
    "f.dev_people_60m": FeatureSpec(
        kind="distinct", event_types=frozenset({"LOGIN", "TRANSFER"}),
        key_fn=_key_device, window_mins=60, include_current=False, default=0,
        value_fn=_val_customer_id,
    ),
    "f.devices_60m": FeatureSpec(
        kind="distinct", event_types=frozenset({"LOGIN"}),
        key_fn=_key_customer, window_mins=60, include_current=False, default=0,
        value_fn=_val_device,
    ),
    "f.failed_25m": FeatureSpec(
        kind="count", event_types=frozenset({"LOGIN"}),
        key_fn=_key_customer, window_mins=25, include_current=False, default=0,
        filter_fn=_filt_login_fail,
    ),
    "f.last_memo": FeatureSpec(
        kind="latest_val", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_account, default=None, value_fn=_val_memo,
    ),
    "f.last_out_memo": FeatureSpec(
        kind="latest_val", event_types=OUT_MEMO_TYPES,
        key_fn=_key_account, default=None, value_fn=_val_memo,
    ),
    "f.last_reset_method": FeatureSpec(
        kind="latest_val", event_types=frozenset({"PASSWORD_RESET"}),
        key_fn=_key_customer, default=None, value_fn=_val_method,
    ),
    "f.mins_since_device_change": FeatureSpec(
        kind="mins_since", event_types=frozenset({"DEVICE_CHANGE"}),
        key_fn=_key_customer, default=None,
    ),
    "f.mins_since_fail": FeatureSpec(
        kind="mins_since", event_types=frozenset({"LOGIN"}),
        key_fn=_key_customer, default=None, filter_fn=_filt_login_fail,
    ),
    "f.mins_since_login": FeatureSpec(
        kind="mins_since", event_types=frozenset({"LOGIN"}),
        key_fn=_key_customer, default=None, filter_fn=_filt_login_ok,
    ),
    "f.mins_since_out": FeatureSpec(
        kind="mins_since", event_types=OUT_TYPES,
        key_fn=_key_account, default=None,
    ),
    "f.mins_since_reset": FeatureSpec(
        kind="mins_since", event_types=frozenset({"PASSWORD_RESET"}),
        key_fn=_key_customer, default=None,
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        kind="mins_since", event_types=frozenset({"SIM_SWAP"}),
        key_fn=_key_customer, default=None,
    ),
    "f.new_device": FeatureSpec(
        kind="latest_val", event_types=frozenset({"DEVICE_CHANGE"}),
        key_fn=_key_customer, default=None, value_fn=_val_new_device,
    ),
    "f.out_cnt_60m": FeatureSpec(
        kind="count", event_types=OUT_TYPES,
        key_fn=_key_account, window_mins=60, include_current=False, default=0,
    ),
    "f.out_new_sum_90m": FeatureSpec(
        kind="sum", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_account, window_mins=90, include_current=False, default=0,
        filter_fn=_filt_new_cp, value_fn=_val_amount,
    ),
    "f.out_sum_30m_inc": FeatureSpec(
        kind="sum", event_types=OUT_TYPES,
        key_fn=_key_account, window_mins=30, include_current=True, default=0,
        value_fn=_val_amount,
    ),
    "f.payers_60m": FeatureSpec(
        kind="distinct", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_counterparty, window_mins=60, include_current=False, default=0,
        value_fn=_val_account,
    ),
    "f.senders_15m": FeatureSpec(
        kind="distinct", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_counterparty, window_mins=15, include_current=True, default=0,
        value_fn=_val_account,
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        kind="distinct", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_counterparty, window_mins=60, include_current=True, default=0,
        value_fn=_val_account,
    ),
    "f.small_card_10m": FeatureSpec(
        kind="count", event_types=frozenset({"CARD_TXN"}),
        key_fn=_key_card, window_mins=10, include_current=False, default=0,
        filter_fn=_filt_amount_le_100,
    ),
    "f.tr_max_60m": FeatureSpec(
        kind="max", event_types=frozenset({"TRANSFER"}),
        key_fn=_key_account, window_mins=60, include_current=False, default=None,
        value_fn=_val_amount,
    ),
}

for _n in (20, 30, 45, 60):
    FEATURE_SPECS[f"f.failed_logins_{_n}m"] = FeatureSpec(
        kind="count", event_types=frozenset({"LOGIN"}),
        key_fn=_key_customer, window_mins=_n, include_current=False, default=0,
        filter_fn=_filt_login_fail,
    )

for _n in (10, 15, 20, 25, 30):
    FEATURE_SPECS[f"f.out_count_{_n}m"] = FeatureSpec(
        kind="count", event_types=OUT_TYPES,
        key_fn=_key_account, window_mins=_n, include_current=False, default=0,
    )

for _n in (15, 30, 60, 90):
    FEATURE_SPECS[f"f.out_sum_{_n}m"] = FeatureSpec(
        kind="sum", event_types=OUT_TYPES,
        key_fn=_key_account, window_mins=_n, include_current=False, default=0,
        value_fn=_val_amount,
    )

ALL_KNOWN_KEYWORDS = EVENT_FIELD_KEYWORDS | BUILTIN_FACT_KEYWORDS | frozenset(FEATURE_SPECS.keys())


def _typed_value_key(v: Any) -> tuple[str, Any]:
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, int):
        return ("int", v)
    if isinstance(v, str):
        return ("str", v)
    return (type(v).__name__, v)


def strict_type(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, str):
        return "str"
    if isinstance(v, list):
        return "list"
    return type(v).__name__


def strict_eq(a: Any, b: Any) -> bool:
    return strict_type(a) == strict_type(b) and a == b


def compute_builtin_fact(
    name: str,
    event: dict[str, Any],
    ev_type: str,
    ts_dt: datetime,
    ts_epoch: int,
    available_balance: int | None,
    confirmed_fraud_payees: set[str],
    beneficiary_adds: dict[tuple[str, str], int],
) -> Any:
    if name == "account.balance":
        return available_balance if ev_type in MONEY_OUT_TYPES else None

    if name == "txn.hour":
        return ts_dt.hour if ev_type in MONEY_OUT_TYPES else None

    if name == "txn.geo_is_home":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        geo = event.get("geo")
        cust = event.get("customer")
        if geo is None or not isinstance(cust, dict) or cust.get("home_geo") is None:
            return None
        return geo == cust["home_geo"]

    if name == "txn.amount_pct_of_monthly_avg":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        amt = event.get("amount")
        cust = event.get("customer")
        if not isinstance(amt, int) or isinstance(amt, bool) or not isinstance(cust, dict):
            return None
        avg = cust.get("avg_monthly_out")
        if not isinstance(avg, int) or isinstance(avg, bool):
            return None
        return (amt * 100) // max(1, avg)

    if name == "counterparty.is_new":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict):
            return None
        return cp.get("first_seen") is None

    if name == "counterparty.first_seen_days":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict) or cp.get("first_seen") is None:
            return None
        fs_date = date.fromisoformat(cp["first_seen"])
        return (ts_dt.date() - fs_date).days

    if name == "counterparty.confirmed_fraud":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict) or cp.get("account_id") is None:
            return None
        return cp["account_id"] in confirmed_fraud_payees

    if name == "counterparty.mins_since_beneficiary_add":
        if ev_type != "TRANSFER":
            return None
        cust = event.get("customer")
        cp = event.get("counterparty")
        if not isinstance(cust, dict) or not isinstance(cp, dict):
            return None
        cid = cust.get("id")
        cp_acc = cp.get("account_id")
        if cid is None or cp_acc is None:
            return None
        added_epoch = beneficiary_adds.get((cid, cp_acc))
        if added_epoch is None:
            return None
        return (ts_epoch - added_epoch) // 60

    return None


def compute_feature(
    name: str,
    event: dict[str, Any],
    ev_type: str,
    ts_epoch: int,
    history: list[HistoryEntry],
) -> Any:
    spec = FEATURE_SPECS.get(name)
    if spec is None:
        return None

    cur_key = spec.key_fn(event)
    if cur_key is None:
        return None

    min_epoch = ts_epoch - spec.window_mins * 60 if spec.window_mins is not None else None

    if spec.kind in ("mins_since", "latest_val"):
        # Scan backward for latest earlier event
        for entry in reversed(history):
            if entry.ev_type not in spec.event_types:
                continue
            past_key = spec.key_fn(entry.event)
            if past_key is None or not strict_eq(past_key, cur_key):
                continue
            if spec.filter_fn is not None and not spec.filter_fn(entry.event):
                continue
            if spec.kind == "mins_since":
                return (ts_epoch - entry.ts_epoch) // 60
            return spec.value_fn(entry.event) if spec.value_fn else None
        return spec.default

    # Windowed aggregations: count, sum, max, distinct
    candidates: list[dict[str, Any]] = []
    for entry in reversed(history):
        if min_epoch is not None and entry.ts_epoch < min_epoch:
            break
        if entry.ts_epoch > ts_epoch:
            continue
        if entry.ev_type not in spec.event_types:
            continue
        past_key = spec.key_fn(entry.event)
        if past_key is None or not strict_eq(past_key, cur_key):
            continue
        if spec.filter_fn is not None and not spec.filter_fn(entry.event):
            continue
        candidates.append(entry.event)

    if spec.include_current:
        if ev_type in spec.event_types and (spec.filter_fn is None or spec.filter_fn(event)):
            candidates.append(event)

    if spec.kind == "count":
        return len(candidates)

    if spec.kind == "sum":
        total = 0
        for ev in candidates:
            v = spec.value_fn(ev) if spec.value_fn else None
            if v is not None:
                total += v
        return total

    if spec.kind == "max":
        best: int | None = None
        for ev in candidates:
            v = spec.value_fn(ev) if spec.value_fn else None
            if v is not None and (best is None or v > best):
                best = v
        return best

    if spec.kind == "distinct":
        seen: set[tuple[str, Any]] = set()
        for ev in candidates:
            v = spec.value_fn(ev) if spec.value_fn else None
            if v is not None:
                seen.add(_typed_value_key(v))
        return len(seen)

    return None


def compute_fact(
    name: str,
    event: dict[str, Any],
    ev_type: str,
    ts_dt: datetime,
    ts_epoch: int,
    available_balance: int | None,
    confirmed_fraud_payees: set[str],
    beneficiary_adds: dict[tuple[str, str], int],
    history: list[HistoryEntry],
) -> Any:
    if name in EVENT_FIELD_KEYWORDS:
        return _get_nested(event, name[len("event."):])
    if name in BUILTIN_FACT_KEYWORDS:
        return compute_builtin_fact(
            name, event, ev_type, ts_dt, ts_epoch,
            available_balance, confirmed_fraud_payees, beneficiary_adds,
        )
    if name in FEATURE_SPECS:
        return compute_feature(name, event, ev_type, ts_epoch, history)
    return None


def eval_leaf(fact_val: Any, op: str, target: Any) -> bool:
    if op == "is_missing":
        return fact_val is None

    if fact_val is None:
        return False

    ft = strict_type(fact_val)

    if op == "eq":
        return strict_type(target) == ft and fact_val == target

    if op == "neq":
        return strict_type(target) == ft and fact_val != target

    if op in ("gt", "gte", "lt", "lte"):
        if ft != "int" or strict_type(target) != "int":
            return False
        if op == "gt":
            return fact_val > target
        if op == "gte":
            return fact_val >= target
        if op == "lt":
            return fact_val < target
        return fact_val <= target

    if op == "in":
        if not isinstance(target, list):
            return False
        return any(strict_type(el) == ft and fact_val == el for el in target)

    if op == "not_in":
        if not isinstance(target, list):
            return False
        return not any(strict_type(el) == ft and fact_val == el for el in target)

    if op == "contains_any":
        if ft != "str" or not isinstance(target, list):
            return False
        norm_fact = unicodedata.normalize("NFC", fact_val).lower()
        for el in target:
            if isinstance(el, str):
                norm_el = unicodedata.normalize("NFC", el).lower()
                if norm_el in norm_fact:
                    return True
        return False

    return False


def eval_condition(cond: dict[str, Any], fact_values: dict[str, Any]) -> bool:
    if "all" in cond:
        return all(eval_condition(c, fact_values) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, fact_values) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], fact_values)
    fact_name = cond["fact"]
    return eval_leaf(fact_values.get(fact_name), cond["op"], cond.get("value"))


def collect_referenced_facts(cond: dict[str, Any], out: set[str]) -> None:
    if "all" in cond:
        for c in cond["all"]:
            collect_referenced_facts(c, out)
    elif "any" in cond:
        for c in cond["any"]:
            collect_referenced_facts(c, out)
    elif "not" in cond:
        collect_referenced_facts(cond["not"], out)
    elif "fact" in cond:
        f = cond["fact"]
        if f in BUILTIN_FACT_KEYWORDS or f in FEATURE_SPECS:
            out.add(f)
