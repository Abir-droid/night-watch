"""Comprehensive tests for Night Watch rule compiler and strict evaluation."""

from __future__ import annotations

import pytest

from app.compiler import CompilationError, compile_rule_text, compile_ruleset
from app.features import eval_condition, eval_leaf


def _rule(text: str, rid: str = "R-1", priority: int = 10, enabled: bool = True) -> dict:
    return {"id": rid, "priority": priority, "enabled": enabled, "text": text}


def test_grouping_and_outcome_positions() -> None:
    # Outcome at front, stop in second sentence, colon list with nested either/or
    r = compile_rule_text(_rule(
        "Decline it as an account takeover and freeze the account when three things come together: "
        "the customer's latest SIM swap was 60 minutes ago or less, "
        "it's a transfer to a payee this customer has never paid before, "
        "and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment "
        "(a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. "
        "Once that matches, don't check any further rules."
    ))
    assert r.decision == "DECLINE"
    assert r.reason == "ACCOUNT_TAKEOVER"
    assert r.freeze is True
    assert r.stop is True
    assert r.when == {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.is_new", "op": "eq", "value": True},
            {"any": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "f.out_count_10m", "op": "gte", "value": 1},
            ]},
        ]
    }


def test_not_both_either_empty_all_and_empty_lists() -> None:
    r1 = compile_rule_text(_rule(
        "If it is not the case that both the customer's segment is \"STUDENT\" and the amount is more than 5000 Taka, "
        "then approve it with no fraud reason, and keep checking the rest."
    ))
    assert r1.decision == "APPROVE"
    assert r1.reason == "NONE"
    assert r1.freeze is False
    assert r1.stop is False
    assert r1.when == {
        "not": {
            "all": [
                {"fact": "event.customer.segment", "op": "eq", "value": "STUDENT"},
                {"fact": "event.amount", "op": "gt", "value": 5000},
            ]
        }
    }

    r2 = compile_rule_text(_rule(
        "If all of an empty list of conditions are met, which is always true, "
        "then hold it for the analysts as mule activity, and don't check any further rules."
    ))
    assert r2.when == {"all": []}
    assert eval_condition(r2.when, {}) is True

    r3 = compile_rule_text(_rule(
        "If the rail is one of an empty list of values, which is never true, "
        "then decline it as card testing, and don't check any further rules."
    ))
    assert r3.when == {"fact": "event.rail", "op": "in", "value": []}
    assert eval_condition(r3.when, {"event.rail": "NPSB"}) is False


def test_lists_contains_any_and_one_element_list() -> None:
    r1 = compile_rule_text(_rule(
        'If the merchant\'s country is none of these: "BD", '
        'and the memo contains any of these, ignoring case: "Invest", "Loan", '
        'then hold it for the analysts as a social engineering scam, and keep checking the rest.'
    ))
    assert r1.when == {
        "all": [
            {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]},
            {"fact": "event.memo", "op": "contains_any", "value": ["Invest", "Loan"]},
        ]
    }
    assert eval_condition(r1.when, {"event.merchant.country": "US", "event.memo": "URGENT LOAN"}) is True
    assert eval_condition(r1.when, {"event.merchant.country": "BD", "event.memo": "URGENT LOAN"}) is False
    assert eval_condition(r1.when, {"event.merchant.country": "US", "event.memo": None}) is False

    # Greedy list protection: "is one of ... and SIM was swapped ..."
    r2 = compile_rule_text(_rule(
        'If the payee\'s bank is one of "DBBL", "EBL" and the customer\'s SIM was swapped 30 minutes ago or less, '
        'then decline it as an account takeover, and don\'t check any further rules.'
    ))
    assert r2.when == {
        "all": [
            {"fact": "event.counterparty.bank", "op": "in", "value": ["DBBL", "EBL"]},
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 30},
        ]
    }


def test_strict_types_and_missing_semantics() -> None:
    r = compile_rule_text(_rule(
        'If whether the payee is new equals the number 1, '
        'then decline it as mule activity, and don\'t check any further rules.'
    ))
    assert r.when == {"fact": "counterparty.is_new", "op": "eq", "value": 1}
    assert eval_condition(r.when, {"counterparty.is_new": True}) is False

    r_str = compile_rule_text(_rule(
        'If the amount equals the string "7000", '
        'then decline it as card testing, and don\'t check any further rules.'
    ))
    assert r_str.when == {"fact": "event.amount", "op": "eq", "value": "7000"}
    assert eval_condition(r_str.when, {"event.amount": 7000}) is False

    # Missing fact with neq / not_in must evaluate to False; surrounding not makes it True
    assert eval_leaf(None, "neq", "BD") is False
    assert eval_leaf(None, "not_in", ["BD"]) is False
    assert eval_leaf(None, "is_missing", None) is True
    assert eval_leaf("", "is_missing", None) is False
    assert eval_leaf("", "contains_any", [""]) is True
    assert eval_leaf(123, "contains_any", ["12"]) is False


def test_enum_shorthands_and_aged_60_plus() -> None:
    r = compile_rule_text(_rule(
        "If the customer is aged 60 or more and the transfer was sent by RTGS, "
        "then hold it for the analysts as a social engineering scam, and keep checking the rest."
    ))
    assert r.when == {
        "all": [
            {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
            {"fact": "event.rail", "op": "eq", "value": "RTGS"},
        ]
    }

    r2 = compile_rule_text(_rule(
        "If whether the payee is new equals false, "
        "then approve it with no fraud reason, and keep checking the rest."
    ))
    assert r2.when == {"fact": "counterparty.is_new", "op": "eq", "value": False}


def test_unknown_facts_and_undefined_windows() -> None:
    rs = compile_ruleset({
        "version": "R-X",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            _rule(
                "If the customer's risk score is more than 80, "
                "then decline it as an account takeover, and don't check any further rules.",
                rid="R-UNK-1", priority=10,
            ),
            _rule(
                "If the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
                "from the same account in the 45 minutes before this one is 3 or more, "
                "then hold it for the analysts as mule activity, and keep checking the rest.",
                rid="R-UNK-2", priority=20,
            ),
            _rule(
                "If the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
                "from the same account in the 25 minutes before this one is 3 or more, "
                "then hold it for the analysts as mule activity, and keep checking the rest.",
                rid="R-KNOWN-25", priority=30,
            ),
        ],
    })
    assert rs.rules[0].when["fact"] == "__unknown__"
    assert rs.rules[1].when["fact"] == "__unknown__"
    assert rs.rules[2].when["fact"] == "f.out_count_25m"
    # Unknown facts must NOT appear in referenced_facts
    assert rs.referenced_facts == ["f.out_count_25m"]


def test_various_features_mapping() -> None:
    cases = [
        ("the number of different MFS agents among the earlier MFS cash-outs of the same account in the 90 minutes before this event including this one is 3 or more", "f.agents_90m"),
        ("the number of earlier bill payments of the same account in the 20 minutes before this event is 2 or more", "f.bills_20m"),
        ("the number of earlier card payments of the same card in the 5 minutes before this event is 3 or more", "f.card_cnt_5m"),
        ("the number of earlier card payments of the same card in the 10 minutes before this event is 3 or more", "f.card_count_10m"),
        ("the number of earlier card payments of the same card in the 15 minutes before this event is 3 or more", "f.card_txn_15m"),
        ("the number of earlier card payments of the same card in the 30 minutes before this event is 3 or more", "f.card_30m"),
        ("the largest amount among the earlier card payments of the same card in the 120 minutes before this event including this one is 10000 or more", "f.card_max_120m"),
        ("the largest amount among the earlier card payments of the same card in the 30 minutes before this event is 10000 or more", "f.card_max_30m"),
        ("the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is 3 or more", "f.small_card_10m"),
        ("the number of different sender accounts among the earlier transfers of the same payee account in the 60 minutes before this event does not count current event is 3 or more", "f.payers_60m"),
        ("the number of different sender accounts among the earlier transfers of the same payee account in the 60 minutes before this event current event also counts is 3 or more", "f.senders_to_cp_60m"),
        ("the number of different sender accounts among the earlier transfers of the same payee account in the 15 minutes before this event current event also counts is 2 or more", "f.senders_15m"),
        ("the number of different sender accounts among the earlier transfers of the same payee account in the 30 minutes before this event current event also counts is 2 or more", "f.cp_senders_30m"),
        ("the sum of amounts over earlier transfers, MFS cash-outs, card payments or bill payments of the same account in the 30 minutes before this event including this one is 50000 or more", "f.out_sum_30m_inc"),
        ("the sum of amounts over earlier transfers, MFS cash-outs, card payments or bill payments of the same account in the 90 minutes before this event is 50000 or more", "f.out_sum_90m"),
        ("the sum of amounts over earlier transfers of the same account to a payee they have never paid before in the 90 minutes before this event is 40000 or more", "f.out_new_sum_90m"),
        ("the number of earlier logins of the same customer whose login failed in the 25 minutes before this event is 2 or more", "f.failed_25m"),
        ("the number of earlier logins of the same device whose login failed in the 30 minutes before this event is 2 or more", "f.dev_fail_30m"),
        ("the number of different customers among the earlier logins or transfers of the same device in the 60 minutes before this event is 2 or more", "f.dev_people_60m"),
        ("the number of different devices among the earlier logins of the same customer in the 60 minutes before this event is 2 or more", "f.devices_60m"),
        ("the memo of the latest earlier transfer of the same account is missing or null", "f.last_memo"),
        ("the memo of the latest earlier transfer or MFS cash-out of the same account is missing or null", "f.last_out_memo"),
        ("the customer's latest password reset method is \"CALL_CENTER\"", "f.last_reset_method"),
        ("the new device from the latest earlier device change of the same customer is missing or null", "f.new_device"),
        ("full minutes since the customer last added this payee as a beneficiary is 30 or less", "counterparty.mins_since_beneficiary_add"),
        ("the customer's password was reset 15 minutes ago or less", "f.mins_since_reset"),
        ("the customer's device was changed 15 minutes ago or less", "f.mins_since_device_change"),
        ("the account's latest outgoing payment was 10 minutes ago or less", "f.mins_since_out"),
        ("the hour in Dhaka is 2 or more", "txn.hour"),
        ("the amount as a percentage of the customer's average monthly outgoing is 200 or more", "txn.amount_pct_of_monthly_avg"),
        ("the available balance is less than 1000", "account.balance"),
        ("how many days ago the customer first paid this payee is 7 or less", "counterparty.first_seen_days"),
    ]
    for phrase, expected_fact in cases:
        r = compile_rule_text(_rule(f"If {phrase}, then hold it for the analysts as card testing, and keep checking the rest."))
        assert r.when["fact"] == expected_fact, f"Failed for phrase: {phrase} -> got {r.when}"


def test_compilation_failure_returns_error() -> None:
    with pytest.raises(CompilationError):
        compile_rule_text(_rule("This is not a valid outcome rule."))


def test_hidden_wording_edge_cases() -> None:
    # 1. `not both A and B, and C` must NOT swallow C inside `not`
    r1 = compile_rule_text(_rule(
        'If it is not the case that both the customer\'s segment is "STUDENT" and the amount is more than 5000 Taka, '
        'and it\'s a card payment, '
        'then hold it for the analysts as card testing. Once matched, don\'t check any further rules.'
    ))
    assert r1.stop is True
    assert r1.when == {
        "all": [
            {
                "not": {
                    "all": [
                        {"fact": "event.customer.segment", "op": "eq", "value": "STUDENT"},
                        {"fact": "event.amount", "op": "gt", "value": 5000},
                    ]
                }
            },
            {"fact": "event.type", "op": "eq", "value": "CARD_TXN"},
        ]
    }

    # 2. Inner feature filters with outer "at least N" / "N or more"
    r2 = compile_rule_text(_rule(
        "If the number of earlier card payments of the same card whose amount is at most 100 "
        "in the 10 minutes before this event is at least 3, "
        "and the number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 "
        "in the 60 minutes before this event is 2 or more, "
        "then decline it as card testing, and keep checking the rest."
    ))
    assert r2.when == {
        "all": [
            {"fact": "f.small_card_10m", "op": "gte", "value": 3},
            {"fact": "f.dev_big_60m", "op": "gte", "value": 2},
        ]
    }

    # 3. Plain-word enum shorthands & negation guards
    r3 = compile_rule_text(_rule(
        "If all of these: the customer is a student, the card was used online, "
        "whether the event was made in the customer's home city equals false, "
        "and the rail it was sent over is not equal to RTGS, "
        "then hold it for the analysts as social engineering scam, and keep checking the rest."
    ))
    assert r3.when == {
        "all": [
            {"fact": "event.customer.segment", "op": "eq", "value": "STUDENT"},
            {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"},
            {"fact": "txn.geo_is_home", "op": "eq", "value": False},
            {"fact": "event.rail", "op": "neq", "value": "RTGS"},
        ]
    }

    # 4. Oxford comma in outgoing payments & case-sensitive enum list + lowercase next clause
    r4 = compile_rule_text(_rule(
        'If the rail is one of these: RTGS, NPSB and the number of outgoing payments '
        '(transfers, MFS cash-outs, card payments, or bill payments) from the same account '
        'in the 10 minutes before this one is 2 or more, '
        'then decline it as mule activity, and don\'t check any further rules.'
    ))
    assert r4.when == {
        "all": [
            {"fact": "event.rail", "op": "in", "value": ["RTGS", "NPSB"]},
            {"fact": "f.out_count_10m", "op": "gte", "value": 2},
        ]
    }

    # 5. Empty contains_any & days since first paid & log in phrases
    r5 = compile_rule_text(_rule(
        "If the memo contains any of an empty list of values, which is never true, "
        "or the customer failed to log in 10 minutes ago or less, "
        "or how many days since the customer first paid this payee is 3 or less, "
        "then approve it with no fraud reason, and keep checking the rest."
    ))
    assert r5.when == {
        "any": [
            {"fact": "event.memo", "op": "contains_any", "value": []},
            {"fact": "f.mins_since_fail", "op": "lte", "value": 10},
            {"fact": "counterparty.first_seen_days", "op": "lte", "value": 3},
        ]
    }


def test_beneficiary_entry_mode_and_plain_enum_lists() -> None:
    r = compile_rule_text(_rule(
        "If all of these: "
        'the saved payee\'s bank is "DBBL", '
        "the account saved as a payee is not equal to \"A-1\", "
        "how the card was used is ONLINE, "
        "the reset method is \"CALL_CENTER\", "
        "and the customer's segment is one of elderly customers, students, "
        "then hold it for the analysts as mule activity, and keep checking the rest."
    ))
    assert r.when == {
        "all": [
            {"fact": "event.beneficiary.bank", "op": "eq", "value": "DBBL"},
            {"fact": "event.beneficiary.account_id", "op": "neq", "value": "A-1"},
            {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"},
            {"fact": "event.method", "op": "eq", "value": "CALL_CENTER"},
            {"fact": "event.customer.segment", "op": "in", "value": ["ELDERLY", "STUDENT"]},
        ]
    }


def test_inner_feature_filters_without_whose_and_card_payment_fields() -> None:
    r1 = compile_rule_text(_rule(
        "The number of earlier card payments on the same card of 100 Taka or less "
        "in the 10 minutes before this one is at least 2, so decline it as card testing, "
        "and don't check any further rules."
    ))
    assert r1.when == {"fact": "f.small_card_10m", "op": "gte", "value": 2}
    assert r1.decision == "DECLINE"
    assert r1.reason == "CARD_TESTING"
    assert r1.stop is True

    r2 = compile_rule_text(_rule(
        "The number of earlier transfers or MFS cash-outs on the same device of 10000 Taka or more "
        "in the 60 minutes before this one is at least 2, so hold it for the analysts as mule activity, "
        "and keep checking the rest."
    ))
    assert r2.when == {"fact": "f.dev_big_60m", "op": "gte", "value": 2}
    assert r2.decision == "HOLD"
    assert r2.reason == "MULE_ACTIVITY"
    assert r2.stop is False

    r3 = compile_rule_text(_rule(
        'If both the merchant country for this card payment is "BD" '
        'and the merchant category for this card payment is "GAMBLING", '
        "then decline it as card testing, and don't check any further rules."
    ))
    assert r3.when == {
        "all": [
            {"fact": "event.merchant.country", "op": "eq", "value": "BD"},
            {"fact": "event.merchant.category", "op": "eq", "value": "GAMBLING"},
        ]
    }

    # Ensure standalone event.amount rules with 100 / 10000 still compile normally
    r4 = compile_rule_text(_rule(
        "If the amount is 100 Taka or less or the amount is 10000 Taka or more, "
        "then hold it for the analysts as card testing, and keep checking the rest."
    ))
    assert r4.when == {
        "any": [
            {"fact": "event.amount", "op": "lte", "value": 100},
            {"fact": "event.amount", "op": "gte", "value": 10000},
        ]
    }


def test_unknown_device_risk_score_is_missing() -> None:
    r = compile_rule_text(_rule(
        "If the device risk score is missing or null, "
        "then hold it for the analysts as an account takeover, and keep checking the rest."
    ))
    assert r.when["fact"] not in ("event.device_id", "event.old_device_id", "event.new_device_id")
    assert r.when == {"fact": "__unknown__", "op": "is_missing", "value": None}
    assert eval_condition(r.when, {}) is True
    assert eval_condition(r.when, {"event.device_id": "D-1"}) is True


def test_during_previous_45_minutes_failed_logins() -> None:
    r = compile_rule_text(_rule(
        "If the number of failed logins by this customer during the previous 45 minutes is at least 2, "
        "then hold it for the analysts as an account takeover, and keep checking the rest."
    ))
    assert r.when == {"fact": "f.failed_logins_45m", "op": "gte", "value": 2}


def test_event_type_plain_list_transfer_or_card_payment() -> None:
    r = compile_rule_text(_rule(
        "If the event type is one of these: a transfer or a card payment, "
        "then hold it for the analysts as card testing, and keep checking the rest."
    ))
    assert r.when == {"fact": "event.type", "op": "in", "value": ["TRANSFER", "CARD_TXN"]}


def test_curly_apostrophe_stop_and_preserve_quoted_literals() -> None:
    r = compile_rule_text(_rule(
        'If the memo equals "don\u2019t touch \u2018this\u2019", '
        "then decline it as a social engineering scam, and don\u2019t check any further rules."
    ))
    assert r.stop is True
    assert r.when == {"fact": "event.memo", "op": "eq", "value": "don\u2019t touch \u2018this\u2019"}
    assert eval_condition(r.when, {"event.memo": "don\u2019t touch \u2018this\u2019"}) is True
    assert eval_condition(r.when, {"event.memo": "don't touch 'this'"}) is False


def test_card_inner_amount_cutoff_100_vs_200_vs_1000() -> None:
    r100 = compile_rule_text(_rule(
        "If the number of earlier card payments on the same card of 100 Taka or less "
        "in the 10 minutes before this one is at least 2, "
        "then decline it as card testing, and keep checking the rest."
    ))
    assert r100.when == {"fact": "f.small_card_10m", "op": "gte", "value": 2}

    for cutoff in (200, 1000):
        r_unsup = compile_rule_text(_rule(
            f"If the number of earlier card payments on the same card of {cutoff} Taka or less "
            "in the 10 minutes before this one is at least 2, "
            "then decline it as card testing, and keep checking the rest."
        ))
        assert r_unsup.when == {"fact": "__unknown__", "op": "gte", "value": 2}
        assert eval_condition(r_unsup.when, {"f.card_count_10m": 5, "f.small_card_10m": 5}) is False


def test_plain_verb_shorthands_pos_remittance_rail_salary() -> None:
    r = compile_rule_text(_rule(
        'If all of these: the card payment was at a point of sale, '
        'the incoming remittance came from "UAE", '
        'the salary was paid by "ACME", '
        'the merchant sells "GROCERY", '
        'and the transfer is INTERNAL, '
        'then approve it with no fraud reason, and keep checking the rest.'
    ))
    assert r.when == {
        "all": [
            {"fact": "event.entry_mode", "op": "eq", "value": "POS"},
            {"fact": "event.source_country", "op": "eq", "value": "UAE"},
            {"fact": "event.source", "op": "eq", "value": "ACME"},
            {"fact": "event.merchant.category", "op": "eq", "value": "GROCERY"},
            {"fact": "event.rail", "op": "eq", "value": "INTERNAL"},
        ]
    }
