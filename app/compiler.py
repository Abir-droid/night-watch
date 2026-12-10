"""Natural English rule compiler following Night Watch Rule Language §1.7 and §2."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.features import ALL_KNOWN_KEYWORDS


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (triggers 422 COMPILATION_FAILED)."""


@dataclass(frozen=True)
class CompiledRule:
    id: str
    priority: int
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass(frozen=True)
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: list[CompiledRule]
    referenced_facts: list[str]


_REASON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bas\s+(?:an?\s+)?account\s+takeover\b", re.I), "ACCOUNT_TAKEOVER"),
    (re.compile(r"\bas\s+(?:a\s+)?mule\s+activity\b", re.I), "MULE_ACTIVITY"),
    (re.compile(r"\bas\s+(?:a\s+)?social\s+engineering\s+scam\b", re.I), "SOCIAL_ENGINEERING_SCAM"),
    (re.compile(r"\bas\s+(?:a\s+)?card\s+testing\b", re.I), "CARD_TESTING"),
    (re.compile(r"\bas\s+(?:a\s+)?dormant\s+reactivation\b", re.I), "DORMANT_REACTIVATION"),
    (re.compile(r"\bwith\s+no\s+fraud\s+reason\b", re.I), "NONE"),
]

_DECISION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bapprove(?:\s+it)?\b", re.I), "APPROVE"),
    (re.compile(r"\bhold(?:\s+it)?(?:\s+for\s+the\s+analysts)?\b", re.I), "HOLD"),
    (re.compile(r"\bdecline(?:\s+it)?\b", re.I), "DECLINE"),
]

_SPOKEN_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def _mask_quotes_and_parens(text: str) -> tuple[str, list[str], list[str]]:
    """Replace double-quoted strings and parenthesized clauses with placeholders."""
    strings: list[str] = []
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    break
                else:
                    buf.append(text[j])
                    j += 1
            if j >= n:
                raise CompilationError("Unterminated string literal")
            idx = len(strings)
            strings.append("".join(buf))
            out.append(f"__STR_{idx}__")
            i = j + 1
        else:
            out.append(text[i])
            i += 1

    masked_str = "".join(out)
    parens: list[str] = []
    out2: list[str] = []
    i = 0
    n2 = len(masked_str)
    while i < n2:
        if masked_str[i] == "(":
            depth = 1
            j = i + 1
            while j < n2 and depth > 0:
                if masked_str[j] == "(":
                    depth += 1
                elif masked_str[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                raise CompilationError("Unbalanced parentheses")
            idx = len(parens)
            parens.append(masked_str[i + 1 : j - 1])
            out2.append(f"__PAREN_{idx}__")
            i = j
        else:
            out2.append(masked_str[i])
            i += 1
    return "".join(out2), strings, parens


def _extract_outcome_and_condition(masked: str) -> tuple[str, str, bool, bool, str]:
    """Extract decision, reason, freeze, stop, and the remaining condition text."""
    s = masked.strip()

    # Stop flag
    stop_true_re = re.compile(
        r"(?:,?\s*\band\s+|\.\s*(?:(?:once|when|if)\s+(?:that|it)\s+matches,?\s*|(?:once|when)\s+matched,?\s*)?|,?\s*)(?:don't|do\s+not)\s+check\s+any\s+further\s+rules\.?",
        re.I,
    )
    stop_false_re = re.compile(
        r"(?:,?\s*\band\s+|\.\s*(?:(?:once|when|if)\s+(?:that|it)\s+matches,?\s*|(?:once|when)\s+matched,?\s*)?|,?\s*)keep\s+checking\s+the\s+rest\.?",
        re.I,
    )

    if stop_true_re.search(s):
        stop = True
        s = stop_true_re.sub("", s)
    elif stop_false_re.search(s):
        stop = False
        s = stop_false_re.sub("", s)
    else:
        raise CompilationError("Missing stop instruction in rule text")

    # Freeze flag
    freeze_re = re.compile(r",?\s*(?:\band\s+)?freeze\s+the\s+account\b", re.I)
    freeze = bool(freeze_re.search(s))
    if freeze:
        s = freeze_re.sub("", s)

    # Reason
    reason: str | None = None
    for pat, code in _REASON_PATTERNS:
        if pat.search(s):
            reason = code
            s = pat.sub("", s)
            break
    if reason is None:
        raise CompilationError("Missing fraud reason in rule text")

    # Decision
    decision: str | None = None
    dec_match_span: tuple[int, int] | None = None
    for pat, dec in _DECISION_PATTERNS:
        m = pat.search(s)
        if m:
            decision = dec
            dec_match_span = m.span()
            break
    if decision is None or dec_match_span is None:
        raise CompilationError("Missing decision in rule text")

    if freeze and decision != "DECLINE":
        freeze = False

    # Now isolate the condition text by removing the outcome clause cleanly
    # Handle:
    # 1) "If <cond>, then <outcome>" / "When <cond>, <outcome>"
    # 2) "<outcome> when/if <cond>"
    # 3) Multi-sentence where one sentence is outcome and another is condition
    before = s[: dec_match_span[0]].strip()
    after = s[dec_match_span[1] :].strip()

    # Clean trailing/leading punctuation and connectors around the removed outcome
    before_clean = re.sub(r"[,.\s]+$", "", before)
    before_clean = re.sub(r"(?:,?\s*\bthen\b|\bin\s+that\s+case\b)$", "", before_clean, flags=re.I).strip(" ,.")

    after_clean = re.sub(r"^[,.\s]+", "", after)
    after_clean = re.sub(r"^(?:and|with)\b", "", after_clean, flags=re.I).strip(" ,.")

    cond_text = ""
    if re.match(r"^(?:when|if)\b", after_clean, re.I):
        cond_text = re.sub(r"^(?:when|if)\b\s*", "", after_clean, flags=re.I).strip()
        if before_clean:
            # e.g. shouldn't usually happen unless extra prefix
            cond_text = f"{before_clean} {cond_text}".strip()
    elif before_clean:
        cond_text = re.sub(r"^(?:if|when)\b\s*", "", before_clean, flags=re.I).strip()
        # What if there was a leftover trailing sentence after outcome?
        if after_clean:
            after_no_lead = re.sub(r"^(?:if|when)\b\s*", "", after_clean, flags=re.I).strip()
            if after_no_lead:
                cond_text = f"{cond_text} {after_no_lead}".strip()
    elif after_clean:
        cond_text = re.sub(r"^(?:if|when)\b\s*", "", after_clean, flags=re.I).strip()

    cond_text = cond_text.strip(" .")
    if not cond_text:
        raise CompilationError("Empty condition in rule text")

    return decision, reason, freeze, stop, cond_text


def _protect_intra_leaf(s: str) -> tuple[str, dict[str, str]]:
    """Protect non-boolean occurrences of 'or', 'and', ',' inside leaf clauses."""
    protections: dict[str, str] = {}
    counter = 0

    def stash(text: str) -> str:
        nonlocal counter
        key = f"__LEAFPROT_{counter}__"
        counter += 1
        protections[key] = text
        return key

    # Protect list operators that span up to a boolean boundary or end
    # Only match strict list element tokens so we don't greedily swallow the next boolean clause
    enum_alt = (
        r"(?-i:"
        r"NPSB|BEFTN|RTGS|INTERNAL|ONLINE|POS|FRAUD|LEGIT|"
        r"STUDENT|SALARIED|BUSINESS|ELDERLY|EXPAT_FAMILY|GENERAL|"
        r"18-25|26-35|36-45|46-59|60\+|"
        r"LOGIN|DEVICE_CHANGE|SIM_SWAP|PASSWORD_RESET|BENEFICIARY_ADD|"
        r"TRANSFER|MFS_CASHOUT|CARD_TXN|BILL_PAY|SALARY_CREDIT|REMITTANCE_IN|ANALYST_VERDICT"
        r")"
    )
    plain_enum_alt = (
        r"elderly\s+customers?|expat\s+family|students?|salaried(?:\s+customers?)?|"
        r"business(?:\s+customers?)?|general(?:\s+customers?)?|"
        r"online|point\s+of\s+sale|60\s+or\s+(?:more|older)|"
        r"device\s+changes?|sim\s+swaps?|password\s+resets?|beneficiary\s+adds?|"
        r"transfers?|logins?|mfs\s+cash-?outs?|card\s+payments?|bill\s+payments?|"
        r"salary\s+credits?|incoming\s+remittances?|analyst\s+verdicts?"
    )
    list_item_pat = rf"(?:(?:(?:the\s+)?(?:string|number)\s+)?(?:__STR_\d+__|-?\d+)|true|false|null|{enum_alt}|(?:(?:a|an|the)\s+)?(?:{plain_enum_alt}))"
    list_seq_pat = rf"{list_item_pat}(?:\s*(?:,|\bor\b|\band\b)\s*{list_item_pat})*"

    s = re.sub(
        r"\b(?:is\s+)?(?:one|none)\s+of\s+an\s+empty\s+list\s+of\s+values(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?",
        lambda m: stash(m.group(0)),
        s,
        flags=re.I,
    )
    s = re.sub(
        r"\bcontains\s+any\s+of\s+an\s+empty\s+list(?:\s+of\s+values)?(?:\s*,\s*which\s+is\s+never\s+true)?",
        lambda m: stash(m.group(0)),
        s,
        flags=re.I,
    )
    s = re.sub(
        r"\bcontains\s+any\s+of\s+these\s*,?\s*ignoring\s+case\s*:\s*(?:an\s+empty\s+list(?:\s+of\s+values)?(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?|__STR_\d+__(?:\s*(?:,|\bor\b|\band\b)\s*__STR_\d+__)*)",
        lambda m: stash(m.group(0)),
        s,
        flags=re.I,
    )
    s = re.sub(
        rf"\b(?:is\s+)?(?:one|none)\s+of(?:\s+these)?\s*:?\s*{list_seq_pat}",
        lambda m: stash(m.group(0)),
        s,
        flags=re.I,
    )

    # Protect "missing or null" / "null or missing"
    s = re.sub(r"\b(?:missing\s+or\s+null|null\s+or\s+missing)\b", lambda m: stash(m.group(0)), s, flags=re.I)

    # Protect numeric boundary "X [units] [ago] or more/less [ago]"
    s = re.sub(
        r"-?\d+(?:\s+(?:Taka|BDT|minutes?|mins?|days?|hours?|times?))?(?:\s+ago)?\s+or\s+(?:more|less)(?:\s+ago)?\b",
        lambda m: stash(m.group(0)),
        s,
        flags=re.I,
    )
    # Also "aged 60 or more" / "60 or older"
    s = re.sub(r"\b60\s+or\s+(?:more|older)\b", lambda m: stash(m.group(0)), s, flags=re.I)

    # Protect event-type combinations and window clauses inside feature descriptions when unparenthesized
    for phrase in (
        r"(?:a\s+)?transfers?\s*,\s*(?:an?\s+)?MFS\s+cash-?outs?\s*,\s*(?:a\s+)?card\s+payments?\s*,?\s+or\s+(?:a\s+)?bill\s+payments?",
        r"(?:a\s+)?transfers?\s+or\s+(?:an?\s+)?MFS\s+cash-?outs?",
        r"(?:a\s+)?transfers?\s+or\s+(?:a\s+)?logins?",
        r"(?:a\s+)?logins?\s+or\s+(?:a\s+)?transfers?",
        r"online\s+or\s+(?:at\s+a\s+)?(?:point\s+of\s+sale|POS)",
        r"city\s+or\s+district",
        r"(?:with\s+)?both\s+ends\s+of\s+the\s+window\s+included",
    ):
        s = re.sub(rf"\b{phrase}\b", lambda m: stash(m.group(0)), s, flags=re.I)

    # Protect optional trailing window-inclusion note with comma if unparenthesized
    s = re.sub(
        r",\s*(?:(?:with\s+)?both\s+ends\s+of\s+the\s+window\s+included|(?:the\s+)?current\s+event\s+(?:also\s+counts|does\s+not\s+count))\b",
        lambda m: stash(m.group(0)),
        s,
        flags=re.I,
    )

    return s, protections


def _unprotect(s: str, protections: dict[str, str]) -> str:
    for k, v in protections.items():
        s = s.replace(k, v)
    return s


def _restore_strings_and_parens(s: str, strings: list[str], parens: list[str]) -> str:
    def rep_paren(m: re.Match[str]) -> str:
        inner = parens[int(m.group(1))]
        return f"({_restore_strings_and_parens(inner, strings, parens)})"

    s = re.sub(r"__PAREN_(\d+)__", rep_paren, s)
    s = re.sub(r"__STR_(\d+)__", lambda m: f'"{strings[int(m.group(1))]}"', s)
    return s


def _tokenize_cond(s: str) -> list[tuple[str, str]]:
    """Tokenize protected condition string into combinator tokens and text chunks."""
    # Order matters: longer phrases first!
    token_specs = [
        ("NOT", r"\bit\s+is\s+not\s+the\s+case\s+that\b"),
        ("EMPTY_ALL", r"\ball\s+of\s+an\s+empty\s+list\s+of\s+conditions(?:\s+(?:are|is)\s+met)?(?:\s*,\s*which\s+is\s+always\s+true)?"),
        ("EMPTY_ANY", r"\bany\s+(?:one\s+)?of\s+an\s+empty\s+list\s+of\s+conditions(?:\s+(?:are|is)\s+met)?(?:\s*,\s*which\s+is\s+(?:never|always)\s+true)?"),
        ("ALL_HEADER", r"\ball\s+of\s+(?:these|the\s+following)\s*:"),
        ("ANY_HEADER", r"\bany\s+(?:one\s+)?of\s+(?:these|the\s+following)\s*:"),
        ("ANY_HEADER", r"\bat\s+least\s+one\s+of\s+(?:these|the\s+following)\s*:"),
        ("ALL_HEADER", r"\b(?:\d+|two|three|four|five|six|seven|eight|nine|ten)\s+things(?:\s+come\s+together|\s+hold|\s+are\s+true)?\s*:"),
        ("BOTH", r"\bboth\b"),
        ("EITHER", r"\beither\b"),
        ("AND_TOP", r",?\s*\band\s+on\s+top\s+of\s+(?:both|all)\s+of\s+those\b"),
        ("AND", r",?\s*\band\b"),
        ("OR", r",?\s*\bor\b"),
        ("COMMA", r","),
    ]
    combined = "|".join(f"(?P<T{i}_{name}>{pat})" for i, (name, pat) in enumerate(token_specs))
    regex = re.compile(combined, re.I)

    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in regex.finditer(s):
        if m.start() > pos:
            chunk = s[pos : m.start()].strip()
            if chunk:
                tokens.append(("TEXT", chunk))
        for i, (name, _) in enumerate(token_specs):
            if m.group(f"T{i}_{name}") is not None:
                tokens.append((name, m.group(0).strip()))
                break
        pos = m.end()
    if pos < len(s):
        chunk = s[pos:].strip()
        if chunk:
            tokens.append(("TEXT", chunk))
    return tokens


class _CondParser:
    def __init__(self, tokens: list[tuple[str, str]], protections: dict[str, str], strings: list[str], parens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.protections = protections
        self.strings = strings
        self.parens = parens

    def peek(self, offset: int = 0) -> tuple[str, str] | None:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_top(self) -> dict[str, Any]:
        node = self.parse_and_seq()
        if self.pos < len(self.tokens):
            # If stray trailing OR at top-level
            if self.peek() and self.peek()[0] == "OR":
                items = [node]
                while self.peek() and self.peek()[0] == "OR":
                    self.consume()
                    items.append(self.parse_and_seq())
                return {"any": items}
        return node

    def parse_and_seq(self) -> dict[str, Any]:
        items = [self.parse_unit()]
        while self.peek() and self.peek()[0] in ("AND", "AND_TOP"):
            self.consume()
            items.append(self.parse_unit())
        if len(items) == 1:
            return items[0]
        return {"all": items}

    def parse_unit(self) -> dict[str, Any]:
        tok = self.peek()
        if tok is None:
            raise CompilationError("Unexpected end of condition")

        kind, _ = tok
        if kind == "EMPTY_ALL":
            self.consume()
            return {"all": []}
        if kind == "EMPTY_ANY":
            self.consume()
            return {"any": []}
        if kind == "NOT":
            self.consume()
            return {"not": self.parse_unit()}
        if kind == "BOTH":
            self.consume()
            first = self.parse_unit()
            if not self.peek() or self.peek()[0] not in ("AND", "COMMA"):
                raise CompilationError("Expected 'and' inside 'both ... and ...'")
            items = [first]
            while self.peek() and self.peek()[0] in ("AND", "COMMA"):
                sep = self.consume()[0]
                items.append(self.parse_unit())
                if sep == "AND":
                    break
            return {"all": items}
        if kind == "EITHER":
            self.consume()
            first = self.parse_unit()
            if not self.peek() or self.peek()[0] not in ("OR", "COMMA"):
                raise CompilationError("Expected 'or' inside 'either ... or ...'")
            items = [first]
            while self.peek() and self.peek()[0] in ("OR", "COMMA"):
                sep = self.consume()[0]
                items.append(self.parse_unit())
                if sep == "OR" and (not self.peek() or self.peek()[0] != "OR"):
                    break
            return {"any": items}
        if kind == "ALL_HEADER":
            self.consume()
            return self._parse_colon_list("all", "AND")
        if kind == "ANY_HEADER":
            self.consume()
            return self._parse_colon_list("any", "OR")

        # Leaf text (could span multiple TEXT tokens if any)
        parts: list[str] = []
        while self.peek() and self.peek()[0] == "TEXT":
            parts.append(self.consume()[1])
        if not parts:
            raise CompilationError(f"Unexpected token in condition: {tok}")
        raw_leaf = " ".join(parts)
        return self._compile_leaf(raw_leaf)

    def _parse_colon_list(self, op_key: str, main_sep: str) -> dict[str, Any]:
        items = [self.parse_unit()]
        while self.peek() and self.peek()[0] in ("COMMA", main_sep):
            sep = self.consume()[0]
            if self.peek() and self.peek()[0] in ("AND_TOP",):
                break
            items.append(self.parse_unit())
            if sep == main_sep:
                # End of natural English list ("A, B, and C")
                break
        return {op_key: items}

    def _compile_leaf(self, raw_leaf: str) -> dict[str, Any]:
        restored = _unprotect(raw_leaf, self.protections)
        return compile_leaf(restored, self.strings, self.parens)


def _parse_typed_value(raw: str, strings: list[str]) -> Any:
    s = raw.strip().rstrip(".")
    # Explicit type wrapper: "the number 1", "the string __STR_0__"
    m_num = re.match(r"^(?:the\s+)?number\s+(-?\d+)$", s, re.I)
    if m_num:
        return int(m_num.group(1))
    m_str = re.match(r"^(?:the\s+)?string\s+__STR_(\d+)__$", s, re.I)
    if m_str:
        return strings[int(m_str.group(1))]
    m_plain_str = re.match(r"^__STR_(\d+)__$", s)
    if m_plain_str:
        return strings[int(m_plain_str.group(1))]
    if re.match(r"^-?\d+$", s):
        return int(s)
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null":
        return None
    # Enum values or plain words
    low = re.sub(r"^(?:a|an|the)\s+", "", s.lower()).strip()
    enum_map = {
        "rtgs": "RTGS", "npsb": "NPSB", "beftn": "BEFTN", "internal": "INTERNAL",
        "online": "ONLINE", "pos": "POS", "point of sale": "POS",
        "fraud": "FRAUD", "legit": "LEGIT",
        "student": "STUDENT", "students": "STUDENT",
        "salaried": "SALARIED", "salaried customer": "SALARIED", "salaried customers": "SALARIED",
        "business": "BUSINESS", "business customer": "BUSINESS", "business customers": "BUSINESS",
        "elderly": "ELDERLY", "elderly customer": "ELDERLY", "elderly customers": "ELDERLY",
        "expat_family": "EXPAT_FAMILY", "expat family": "EXPAT_FAMILY",
        "general": "GENERAL", "general customer": "GENERAL", "general customers": "GENERAL",
        "login": "LOGIN", "device change": "DEVICE_CHANGE", "sim swap": "SIM_SWAP",
        "password reset": "PASSWORD_RESET", "beneficiary add": "BENEFICIARY_ADD",
        "transfer": "TRANSFER", "mfs cash-out": "MFS_CASHOUT", "card payment": "CARD_TXN",
        "bill payment": "BILL_PAY", "salary credit": "SALARY_CREDIT",
        "incoming remittance": "REMITTANCE_IN", "analyst verdict": "ANALYST_VERDICT",
        "18-25": "18-25", "26-35": "26-35", "36-45": "36-45", "46-59": "46-59", "60+": "60+",
    }
    if low in enum_map:
        return enum_map[low]
    # Direct uppercase token like RTGS, BD, GROCERY
    return s


def _parse_list_items(raw: str, strings: list[str]) -> list[Any]:
    s = raw.strip().rstrip(".")
    if re.search(r"\ban\s+empty\s+list\b", s, re.I):
        return []
    parts = re.split(r"\s*(?:,|\bor\b|\band\b)\s*", s)
    return [_parse_typed_value(p, strings) for p in parts if p.strip()]


def _extract_window_mins(s: str) -> int | None:
    m = re.search(
        r"\b(?:in|during|over|for|within)\s+the\s+(?:(?:last|past|previous|preceding)\s+)?(\d+)\s+minutes?(?:\s+(?:before|prior))?\b",
        s,
        re.I,
    )
    if m:
        return int(m.group(1))
    return None


def _extract_inner_amount_filter(s: str) -> tuple[str, int] | None:
    """Extract an inner amount comparison (op, value) from a feature phrase, if present."""
    # Strip the window phrase first so its minute count cannot interfere
    cleaned = re.sub(
        r"\b(?:in|during|over|for|within)\s+the\s+(?:(?:last|past|previous|preceding)\s+)?\d+\s+minutes?(?:\s+(?:before|prior))?\b",
        " ",
        s,
        flags=re.I,
    )
    prefix = r"(?:whose\s+(?:event\.)?amount\s+is|of|with\s+(?:an?\s+)?amount(?:\s+of|\s+is)?)"
    # Form A: prefixed ("whose amount is ...", "of ...", "with amount ...")
    m = re.search(
        rf"\b{prefix}\s+(?:(at\s+most|no\s+more\s+than|at\s+least|more\s+than|greater\s+than|less\s+than)\s+(-?\d+)(?:\s+(?:taka|bdt))?|(-?\d+)(?:\s+(?:taka|bdt))?\s+or\s+(more|less))\b",
        cleaned,
        re.I,
    )
    if m:
        if m.group(1) is not None:
            phrase = re.sub(r"\s+", " ", m.group(1).lower())
            op_map = {
                "at most": "lte",
                "no more than": "lte",
                "at least": "gte",
                "more than": "gt",
                "greater than": "gt",
                "less than": "lt",
            }
            return op_map[phrase], int(m.group(2))
        op = "gte" if m.group(4).lower() == "more" else "lte"
        return op, int(m.group(3))

    # Form B: unprefixed with explicit currency ("100 Taka or less", "at least 10000 Taka")
    m2 = re.search(
        r"\b(?:(at\s+most|no\s+more\s+than|at\s+least|more\s+than|greater\s+than|less\s+than)\s+(-?\d+)\s+(?:taka|bdt)|(-?\d+)\s+(?:taka|bdt)\s+or\s+(more|less))\b",
        cleaned,
        re.I,
    )
    if m2:
        if m2.group(1) is not None:
            phrase = re.sub(r"\s+", " ", m2.group(1).lower())
            op_map = {
                "at most": "lte",
                "no more than": "lte",
                "at least": "gte",
                "more than": "gt",
                "greater than": "gt",
                "less than": "lt",
            }
            return op_map[phrase], int(m2.group(2))
        op = "gte" if m2.group(4).lower() == "more" else "lte"
        return op, int(m2.group(3))
    return None


def _resolve_fact(subject_raw: str, strings: list[str], parens: list[str]) -> str:
    """Map a subject English phrase to an exact keyword from §2, or '__unknown__'."""
    s = _restore_strings_and_parens(subject_raw, strings, parens).strip().lower()
    s = re.sub(r"\s+", " ", s)

    # Check if a window is mentioned for a windowed feature
    win = _extract_window_mins(s)
    inc_current = bool(re.search(
        r"including\s+(?:this\s+one|the\s+current(?:\s+event)?|this\s+(?:event|transfer|payment|cash-?out))"
        r"|(?:current|this)\s+(?:event|transfer|payment|cash-?out)\s+also\s+counts"
        r"|also\s+count(?:s|ing)\s+(?:this|the\s+current)",
        s,
    ))

    # 1. "minutes since ..." features & built-in
    if "beneficiary" in s and ("minute" in s or "ago" in s or "since" in s):
        return "counterparty.mins_since_beneficiary_add"
    if "sim" in s and ("swap" in s or "replaced" in s) and ("minute" in s or "ago" in s or "since" in s):
        return "f.mins_since_sim_swap"
    if ("device" in s and ("change" in s or "changed" in s or "moved" in s)) and ("minute" in s or "ago" in s or "since" in s):
        return "f.mins_since_device_change"
    if ("password" in s and "reset" in s) or "reset method" in s or ("method" in s and "reset" in s):
        if "method" in s or "how" in s:
            return "f.last_reset_method" if ("latest" in s or "last" in s or "earlier" in s or "recent" in s) else "event.method"
        if "minute" in s or "ago" in s or "since" in s:
            return "f.mins_since_reset"
    if "minute" in s and ("since" in s or "ago" in s):
        is_fail_login = ("failed" in s or "unsuccessful" in s or "did not succeed" in s or "did not work" in s or "equals false" in s)
        if is_fail_login and ("login" in s or "log in" in s or "logging in" in s):
            return "f.mins_since_fail"
        if "login" in s or "log in" in s or "logged in" in s or "logging in" in s:
            return "f.mins_since_login"
        if "outgoing" in s or "transfers, mfs" in s or ("transfer" in s and "mfs" in s and "card" in s and "bill" in s):
            return "f.mins_since_out"
        return "__unknown__"

    # 2. Features with windows or distinct/sum/max/count
    if win is not None:
        # Distinct values
        if "different" in s or "distinct" in s:
            if "agent" in s and "mfs" in s:
                return "f.agents_90m" if win == 90 else "__unknown__"
            if ("different customer" in s or "distinct customer" in s or "different people" in s or "same device" in s) and ("login" in s or "transfer" in s):
                return "f.dev_people_60m" if win == 60 else "__unknown__"
            if ("different device" in s or "distinct device" in s or "same customer" in s) and "login" in s:
                return "f.devices_60m" if win == 60 else "__unknown__"
            if ("account" in s or "sender" in s or "payer" in s) and ("payee" in s or "transfer" in s):
                if win == 15:
                    return "f.senders_15m"
                if win == 30:
                    return "f.cp_senders_30m"
                if win == 60:
                    return "f.senders_to_cp_60m" if inc_current else "f.payers_60m"
                return "__unknown__"
            return "__unknown__"

        # Max amount
        if "largest" in s or "highest" in s or "maximum" in s or "max " in s:
            if "card" in s:
                if win == 120:
                    return "f.card_max_120m"
                if win == 30:
                    return "f.card_max_30m"
                return "__unknown__"
            if "mfs" in s or "cash-out" in s or "cashout" in s or "cash out" in s:
                return "f.cash_max_45m" if win == 45 else "__unknown__"
            if "transfer" in s:
                return "f.tr_max_60m" if win == 60 else "__unknown__"
            return "__unknown__"

        # Sum of amount
        if "sum" in s or "total amount" in s:
            if ("transfers or logins" in s or ("transfer" in s and "login" in s)) and "customer" in s:
                return "f.cust_amt_60m" if win == 60 else "__unknown__"
            if "never paid before" in s or "new payee" in s or "first_seen" in s or "first paid" in s:
                return "f.out_new_sum_90m" if win == 90 else "__unknown__"
            if "outgoing" in s or "bill payment" in s:
                if inc_current and win == 30:
                    return "f.out_sum_30m_inc"
                if not inc_current and win in (15, 30, 60, 90):
                    return f"f.out_sum_{win}m"
                return "__unknown__"
            return "__unknown__"

        # Counts
        amt_filt = _extract_inner_amount_filter(s)
        is_fail_login = ("failed" in s or "unsuccessful" in s or "did not succeed" in s or "did not work" in s or "equals false" in s)
        if is_fail_login and ("login" in s or "log in" in s or "logging in" in s):
            if amt_filt is not None:
                return "__unknown__"
            if "same device" in s:
                return "f.dev_fail_30m" if win == 30 else "__unknown__"
            if win == 25:
                return "f.failed_25m"
            if win in (20, 30, 45, 60):
                return f"f.failed_logins_{win}m"
            return "__unknown__"

        if "bill payment" in s and "outgoing" not in s and "mfs" not in s:
            if amt_filt is not None:
                return "__unknown__"
            return "f.bills_20m" if win == 20 else "__unknown__"

        if "card payment" in s and "outgoing" not in s:
            if amt_filt is not None:
                if amt_filt == ("lte", 100) and win == 10:
                    return "f.small_card_10m"
                return "__unknown__"
            if win == 5:
                return "f.card_cnt_5m"
            if win == 10:
                return "f.card_count_10m"
            if win == 15:
                return "f.card_txn_15m"
            if win == 30:
                return "f.card_30m"
            return "__unknown__"

        if "device" in s and amt_filt is not None:
            if amt_filt == ("gte", 10000) and win == 60:
                return "f.dev_big_60m"
            return "__unknown__"

        if ("mfs cash-out" in s or "cash-out" in s or "cashout" in s or "cash out" in s) and "outgoing" not in s and "same device" not in s:
            if amt_filt is not None:
                return "__unknown__"
            if "same customer" in s:
                return "f.cash_count_60m" if win == 60 else "__unknown__"
            if "same account" in s:
                return "f.cashouts_10m" if win == 10 else "__unknown__"
            return "__unknown__"

        if "outgoing" in s or ("transfer" in s and "mfs" in s and "card" in s and "bill" in s):
            if amt_filt is not None:
                return "__unknown__"
            if win == 60:
                return "f.out_cnt_60m"
            if win in (10, 15, 20, 25, 30):
                return f"f.out_count_{win}m"
            return "__unknown__"

        return "__unknown__"

    # 3. Latest earlier value features (no window)
    if "memo" in s:
        if "latest" in s or "last" in s or "earlier" in s or "previous" in s or "recent" in s:
            if "mfs" in s or "cash-out" in s or "cashout" in s or "cash out" in s or "outgoing" in s:
                return "f.last_out_memo"
            return "f.last_memo"
        return "event.memo"
    if ("latest" in s or "last" in s or "earlier" in s or "recent" in s) and "device" in s and ("new" in s or "after" in s):
        return "f.new_device"

    # 4. Built-in facts
    if "available balance" in s or "could still spend" in s or "account balance" in s or s in ("balance", "the balance"):
        return "account.balance"
    if "hour" in s and ("dhaka" in s or "clock" in s or "event happened" in s or "transaction" in s):
        return "txn.hour"
    if ("home" in s and ("geo" in s or "city" in s or "district" in s)) and ("whether" in s or "matches" in s or "same as" in s or "made in" in s or "from the customer's home" in s):
        return "txn.geo_is_home"
    if ("percent" in s or "%" in s) and "monthly" in s:
        return "txn.amount_pct_of_monthly_avg"
    if "never paid before" in s or "payee is new" in s or "new payee" in s or "whether the payee is new" in s:
        return "counterparty.is_new"
    if ("days ago" in s or "days since" in s) and "first paid" in s:
        return "counterparty.first_seen_days"
    if "confirmed" in s and "fraud" in s:
        return "counterparty.confirmed_fraud"

    # 5. Event fields
    # Reject undefined/unknown metric nouns (never map "device risk score", "card brand", etc. to IDs)
    if re.search(r"\b(?:risk|score|trust|reputation|velocity|anomaly|ip\s+address|fingerprint|model|brand|tier|rating)\b", s):
        return "__unknown__"
    if "event type" in s or "type of event" in s or "type of the event" in s:
        return "event.type"
    # Strip contextual event-type qualifiers (e.g. "... for this card payment") so
    # specific field names like merchant/country/account don't collide with "card"/"salary"/etc.
    s = re.sub(
        r"\b(?:for|of|on|in)\s+(?:this|the)\s+(?:"
        r"card\s+payment|mfs\s+cash-?out|transfer|bill\s+payment|"
        r"salary\s+credit|incoming\s+remittance|login|password\s+reset|"
        r"device\s+change|beneficiary\s+add|analyst\s+verdict"
        r")\b",
        "",
        s,
    ).strip()
    s = re.sub(r"\s+", " ", s)

    if "average monthly" in s or "monthly average" in s:
        return "event.customer.avg_monthly_out"
    if "account age" in s or "days since the account was opened" in s or "account was opened" in s:
        return "event.customer.account_age_days"
    if "last active" in s or "days since the customer was last active" in s:
        return "event.customer.last_active_days"
    if "age band" in s or "age group" in s or "customer's age" in s:
        return "event.customer.age_band"
    if "segment" in s:
        return "event.customer.segment"
    if "home city" in s or "home district" in s or "usual city" in s or "usual district" in s or "home geo" in s:
        return "event.customer.home_geo"
    if "customer's id" in s or "customer id" in s or s in ("customer", "the customer"):
        return "event.customer.id"
    if "amount" in s:
        return "event.amount"
    if "rail" in s:
        return "event.rail"
    if "old device" in s or "device before the change" in s:
        return "event.old_device_id"
    if "new device" in s or "device after the change" in s:
        return "event.new_device_id"
    if (
        "device id" in s
        or "device used" in s
        or "used device" in s
        or "device from which" in s
        or "device on which" in s
        or re.fullmatch(r"(?:the\s+|this\s+|customer(?:'s)?\s+)?device(?:'s\s+id)?", s)
    ):
        return "event.device_id"
    if "city" in s or "district" in s or "geo" in s or "location" in s or "where this event" in s:
        return "event.geo"
    if "first paid" in s or "first_seen" in s:
        return "event.counterparty.first_seen"
    if "beneficiary" in s or "saved payee" in s or "saved as a payee" in s:
        if "bank" in s:
            return "event.beneficiary.bank"
        if "name" in s:
            return "event.beneficiary.name"
        if "account" in s:
            return "event.beneficiary.account_id"
    if "payee" in s or "counterparty" in s:
        if "bank" in s:
            return "event.counterparty.bank"
        if "name" in s:
            return "event.counterparty.name"
        if "account" in s:
            return "event.counterparty.account_id"
    if "merchant" in s:
        if "category" in s or "sells" in s:
            return "event.merchant.category"
        if "country" in s:
            return "event.merchant.country"
        return "event.merchant.id"
    if "entry mode" in s or "how the card was used" in s:
        return "event.entry_mode"
    if "biller" in s or "kind of bill" in s or "type of bill" in s:
        return "event.biller_category"
    if "source country" in s or "remittance came from" in s:
        return "event.source_country"
    if "own account" in s or "account id" in s or "source account" in s or s in ("account", "the account", "customer's account", "the customer's account"):
        return "event.account_id"
    if "agent" in s:
        return "event.agent_id"
    if (
        "card id" in s
        or "card used" in s
        or "used card" in s
        or "card from which" in s
        or "card on which" in s
        or re.fullmatch(r"(?:the\s+|this\s+|customer(?:'s)?\s+)?card(?:'s\s+id)?", s)
    ):
        return "event.card_id"
    if "salary" in s or "who paid the salary" in s or s in ("source", "the source"):
        return "event.source"
    if "login worked" in s or "login succeeded" in s or "whether the login" in s:
        return "event.success"
    if "verdict" in s:
        return "event.verdict"
    if "ref_seq" in s or "referenced" in s:
        return "event.ref_seq"

    return "__unknown__"


def compile_leaf(leaf_raw: str, strings: list[str], parens: list[str]) -> dict[str, Any]:
    s = leaf_raw.strip().rstrip(".")
    # Expand leading contractions like "it's" / "that's"
    s = re.sub(r"^(it|that)'s\b", r"\1 is", s, flags=re.I)

    # 0. Plain-English published enum/boolean shorthands (must run BEFORE numeric boundary regexes
    # so "aged 60 or more" is not misparsed as >= 60!)
    low = s.lower()
    has_explicit_op = any(
        w in low
        for w in (
            "is not equal",
            "something other",
            "is one of",
            "is none of",
            "missing",
            "equals",
            "is equal",
            "true",
            "false",
            "number",
            "string",
        )
    )
    if not has_explicit_op:
        if re.search(r"\baged\s+60\s+or\s+more\b|\b60\s+or\s+older\b", low):
            return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}
        m_age = re.search(r"\baged\s+(18-25|26-35|36-45|46-59)\b", low)
        if m_age:
            return {"fact": "event.customer.age_band", "op": "eq", "value": m_age.group(1)}

        if "sum" not in low and "minute" not in low:
            for seg_pat, seg_val in (
                (r"\b(?:is|are)\s+(?:an?\s+)?elderly(?:\s+customers?)?\b|\belderly\s+customers?\b", "ELDERLY"),
                (r"\b(?:is|are)\s+(?:a\s+)?students?\b|\bstudent\s+customers?\b", "STUDENT"),
                (r"\b(?:is|are)\s+salaried(?:\s+customers?)?\b|\bsalaried\s+customers?\b", "SALARIED"),
                (r"\b(?:is|are)\s+(?:a\s+)?business\s+customers?\b|\bcustomer\s+(?:is|are)\s+(?:a\s+)?business\b", "BUSINESS"),
                (r"\b(?:is|are)\s+(?:an?\s+)?expat[\s_]family(?:\s+customers?)?\b", "EXPAT_FAMILY"),
                (r"\b(?:is|are)\s+(?:a\s+)?general\s+customers?\b", "GENERAL"),
            ):
                if re.search(seg_pat, low):
                    return {"fact": "event.customer.segment", "op": "eq", "value": seg_val}

            if re.search(
                r"\bcard\s+(?:was\s+|is\s+)?used\s+online\b|\bonline\s+card\s+payment\b"
                r"|\bcard\s+payment\s+(?:was\s+|is\s+)?(?:made\s+)?online\b",
                low,
            ):
                return {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE"}
            if re.search(
                r"\bcard\s+(?:was\s+|is\s+)?used\s+(?:at\s+)?(?:a\s+)?(?:point\s+of\s+sale|pos)\b"
                r"|\b(?:at\s+a\s+)?point\s+of\s+sale\s+card\s+payment\b"
                r"|\bcard\s+payment\s+(?:was\s+|is\s+)?(?:made\s+)?(?:at\s+)?(?:a\s+)?(?:point\s+of\s+sale|pos)\b",
                low,
            ):
                return {"fact": "event.entry_mode", "op": "eq", "value": "POS"}

        if ("never paid before" in low or "payee is new" in low or "new payee" in low) and "sum" not in low and "minute" not in low and "first_seen" not in low:
            return {"fact": "counterparty.is_new", "op": "eq", "value": True}
        if "confirmed" in low and "fraud" in low:
            return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}
        if (
            "sent by" in low
            or "over" in low
            or "via" in low
            or re.search(r"\b(?:transfer|it|this(?:\s+event)?)\s+(?:is|was)\s+(?:an?\s+)?(?:rtgs|npsb|beftn|internal)\b", low)
        ) and any(r in low for r in ("rtgs", "npsb", "beftn", "internal")):
            for rail in ("RTGS", "NPSB", "BEFTN", "INTERNAL"):
                if re.search(rf"\b{rail.lower()}\b", low):
                    return {"fact": "event.rail", "op": "eq", "value": rail}
        if "from the customer's home" in low or "in the customer's home" in low:
            return {"fact": "txn.geo_is_home", "op": "eq", "value": True}

    # 1. is_missing: "<fact> is missing or null"
    m = re.match(r"^(.*?)\s+is\s+(?:missing\s+or\s+null|null\s+or\s+missing|missing|null)$", s, re.I)
    if m:
        fact = _resolve_fact(m.group(1), strings, parens)
        return {"fact": fact, "op": "is_missing", "value": None}

    # 2. contains_any: "<fact> contains any of these, ignoring case: <list>" (or empty list)
    m = re.match(r"^(.*?)\s+contains\s+any\s+of\s+an\s+empty\s+list(?:\s+of\s+values)?(?:\s*,\s*which\s+is\s+never\s+true)?$", s, re.I)
    if m:
        fact = _resolve_fact(m.group(1), strings, parens)
        return {"fact": fact, "op": "contains_any", "value": []}

    m = re.match(r"^(.*?)\s+contains\s+any\s+of\s+these\s*,?\s*ignoring\s+case\s*:\s*(.*)$", s, re.I)
    if m:
        fact = _resolve_fact(m.group(1), strings, parens)
        vals = _parse_list_items(m.group(2), strings)
        vals = [v for v in vals if isinstance(v, str)]
        return {"fact": fact, "op": "contains_any", "value": vals}

    # 3. in / not_in
    m = re.match(r"^(.*?)\s+(?:is\s+)?(one|none)\s+of(?:\s+these)?\s*:?\s*(.*)$", s, re.I)
    if m:
        fact = _resolve_fact(m.group(1), strings, parens)
        op = "in" if m.group(2).lower() == "one" else "not_in"
        vals = _parse_list_items(m.group(3), strings)
        return {"fact": fact, "op": op, "value": vals}

    # 4. Numeric boundary operators (protect inner feature filters like "whose amount is at most 100")
    inner_filters: list[str] = []

    def _stash_inner(match: re.Match[str]) -> str:
        idx = len(inner_filters)
        inner_filters.append(match.group(0))
        return f"__INNERFILT_{idx}__"

    def _restore_inner(text: str) -> str:
        return re.sub(r"__INNERFILT_(\d+)__", lambda mm: inner_filters[int(mm.group(1))], text)

    # Protect inner feature amount-threshold filters (any cutoff, prefixed or with explicit currency,
    # when followed by a window or outer comparison)
    op_num_opt = r"(?:(?:at\s+least|at\s+most|no\s+more\s+than|more\s+than|greater\s+than|less\s+than)\s+-?\d+(?:\s+(?:Taka|BDT))?|-?\d+(?:\s+(?:Taka|BDT))?\s+or\s+(?:more|less))"
    op_num_curr = r"(?:(?:at\s+least|at\s+most|no\s+more\s+than|more\s+than|greater\s+than|less\s+than)\s+-?\d+\s+(?:Taka|BDT)|-?\d+\s+(?:Taka|BDT)\s+or\s+(?:more|less))"
    inner_prefix = r"(?:whose\s+(?:event\.)?amount\s+is|of|with\s+(?:an?\s+)?amount(?:\s+of|\s+is)?)"
    outer_tail = (
        r"(?=.*\b(?:"
        r"(?:in|during|over|for|within)\s+the\s+(?:(?:last|past|previous|preceding)\s+)?\d+\s+minutes?|is|was|equals?|"
        r"at\s+least|at\s+most|no\s+more\s+than|more\s+than|greater\s+than|less\s+than|"
        r"-?\d+(?:\s+\w+)?\s+or\s+(?:more|less)"
        r")\b)"
    )
    s_num = re.sub(
        rf"\b(?:{inner_prefix}\s+{op_num_opt}|{op_num_curr})\b{outer_tail}",
        _stash_inner,
        s,
        flags=re.I,
    )

    # "<fact> <N> [units] [ago] or more/less [ago]"
    # Note: "60 minutes ago or less" -> lte 60
    m = re.match(
        r"^(.*?)\s+(?:is|was|equals?|has(?:\s+made|\s+already\s+sent|\s+already\s+made|\s+failed\s+to\s+log\s+in)?)?\s*(-?\d+)\s*(?:Taka|BDT|minutes?|mins?|days?|hours?|times?)?(?:\s+ago)?\s+or\s+(more|less)(?:\s+ago)?$",
        s_num,
        re.I,
    )
    if m:
        subj = _restore_inner(m.group(1))
        num_s, dir_w = m.group(2), m.group(3).lower()
        op = "gte" if dir_w == "more" else "lte"
        fact = _resolve_fact(s, strings, parens) if ("ago" in s.lower() or "swapped" in subj.lower() or "reset" in subj.lower() or "device" in subj.lower() or "beneficiary" in subj.lower()) else _resolve_fact(subj, strings, parens)
        if fact == "__unknown__":
            fact = _resolve_fact(s, strings, parens)
        return {"fact": fact, "op": op, "value": int(num_s)}

    # Watch out for "in the W minutes before" appearing AFTER the threshold:
    # e.g. "the account has already sent 1 or more outgoing payments ... in the 10 minutes before this one"
    m = re.match(
        r"^(.*?)\s+(?:is|was|(?:already\s+(?:sent|made)|has\s+(?:already\s+)?(?:sent|made|failed(?:\s+to\s+log\s+in)?)))?\s*(-?\d+)\s+(?:Taka|BDT|minutes?|mins?|days?|hours?|times?)?\s*or\s+(more|less)\s+(.*)$",
        s_num,
        re.I,
    )
    if m:
        num_s, dir_w = m.group(2), m.group(3).lower()
        op = "gte" if dir_w == "more" else "lte"
        fact = _resolve_fact(_restore_inner(f"{m.group(1)} {m.group(4)}"), strings, parens)
        if fact == "__unknown__":
            fact = _resolve_fact(s, strings, parens)
        return {"fact": fact, "op": op, "value": int(num_s)}

    m = re.match(
        r"^(.*?)\s+(?:is|was|(?:already\s+(?:sent|made)|has\s+(?:already\s+)?(?:sent|made|failed(?:\s+to\s+log\s+in)?)))?\s*(at\s+least|no\s+more\s+than|at\s+most|more\s+than|greater\s+than|less\s+than)\s+(-?\d+)\s*(?:Taka|BDT|minutes?|mins?|days?|hours?|times?)?(?:\s+(.*))?$",
        s_num,
        re.I,
    )
    if m:
        phrase = m.group(2).lower()
        num_s = m.group(3)
        tail = m.group(4) or ""
        op_map = {
            "at least": "gte",
            "no more than": "lte",
            "at most": "lte",
            "more than": "gt",
            "greater than": "gt",
            "less than": "lt",
        }
        op = op_map[re.sub(r"\s+", " ", phrase)]
        fact = _resolve_fact(_restore_inner(f"{m.group(1)} {tail}".strip()), strings, parens)
        if fact == "__unknown__":
            fact = _resolve_fact(s, strings, parens)
        return {"fact": fact, "op": op, "value": int(num_s)}

    # 5. neq: "is not equal to" / "is something other than"
    m = re.match(r"^(.*?)\s+(?:is\s+not\s+equal\s+to|is\s+something\s+other\s+than)\s+(.*)$", s, re.I)
    if m:
        fact = _resolve_fact(m.group(1), strings, parens)
        val = _parse_typed_value(m.group(2), strings)
        return {"fact": fact, "op": "neq", "value": val}

    # 6. eq: "equals", "is equal to", "is", "was"
    m = re.match(r"^(.*?)\s+(?:equals|is\s+equal\s+to)\s+(.*)$", s, re.I)
    if m:
        fact = _resolve_fact(m.group(1), strings, parens)
        val = _parse_typed_value(m.group(2), strings)
        return {"fact": fact, "op": "eq", "value": val}

    # Special plain-English boolean/enum/verb clauses (no explicit "equals")
    if "login failed" in low or "failed to log in" in low:
        return {"fact": "event.success", "op": "eq", "value": False}
    if "login succeeded" in low or "login worked" in low:
        return {"fact": "event.success", "op": "eq", "value": True}

    m_verb = re.match(r"^(?:the\s+)?(?:incoming\s+)?remittance\s+came\s+from\s+(.*)$", s, re.I)
    if m_verb:
        return {"fact": "event.source_country", "op": "eq", "value": _parse_typed_value(m_verb.group(1), strings)}
    m_verb = re.match(r"^(?:the\s+)?salary\s+(?:was\s+)?paid\s+by\s+(.*)$", s, re.I)
    if m_verb:
        return {"fact": "event.source", "op": "eq", "value": _parse_typed_value(m_verb.group(1), strings)}
    m_verb = re.match(r"^(?:the\s+)?merchant\s+sells\s+(.*)$", s, re.I)
    if m_verb:
        return {"fact": "event.merchant.category", "op": "eq", "value": _parse_typed_value(m_verb.group(1), strings)}

    # Generic "<fact> is/was <value>" (greedy LHS so subjects containing "was", like
    # "how the card was used" or "where this event was made", split on the final verb)
    m = re.match(r"^(.*)\s+(?:is|was)\s+(.*)$", s, re.I)
    if m:
        lhs, rhs = m.group(1), m.group(2)
        fact = _resolve_fact(lhs, strings, parens)
        val = _parse_typed_value(rhs, strings)
        if fact == "__unknown__" and lhs.lower() in ("it", "this", "the event", "this event", "the transaction"):
            # e.g. "it is a transfer"
            if isinstance(val, str) and val in (
                "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD",
                "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT",
                "REMITTANCE_IN", "ANALYST_VERDICT",
            ):
                return {"fact": "event.type", "op": "eq", "value": val}
        return {"fact": fact, "op": "eq", "value": val}

    # Fallback: treat as unknown fact eq true (evaluates false since unknown fact is missing)
    fact = _resolve_fact(s, strings, parens)
    return {"fact": fact, "op": "eq", "value": True}


def compile_rule_text(rule_obj: dict[str, Any]) -> CompiledRule:
    rule_id = rule_obj["id"]
    priority = rule_obj["priority"]
    text = rule_obj["text"]

    masked, strings, parens = _mask_quotes_and_parens(text)
    # Normalize curly apostrophes outside double-quoted string literals so quoted values stay exact
    masked = masked.replace("\u2019", "'").replace("\u2018", "'")
    parens = [p.replace("\u2019", "'").replace("\u2018", "'") for p in parens]
    decision, reason, freeze, stop, cond_text = _extract_outcome_and_condition(masked)
    protected, protections = _protect_intra_leaf(cond_text)
    tokens = _tokenize_cond(protected)
    parser = _CondParser(tokens, protections, strings, parens)
    when = parser.parse_top()

    return CompiledRule(
        id=rule_id,
        priority=priority,
        when=when,
        decision=decision,
        reason=reason,
        freeze=freeze,
        stop=stop,
    )


def _collect_enabled_facts(cond: dict[str, Any], out: set[str]) -> None:
    if "all" in cond:
        for c in cond["all"]:
            _collect_enabled_facts(c, out)
    elif "any" in cond:
        for c in cond["any"]:
            _collect_enabled_facts(c, out)
    elif "not" in cond:
        _collect_enabled_facts(cond["not"], out)
    elif "fact" in cond:
        f = cond["fact"]
        if f in ALL_KNOWN_KEYWORDS and not f.startswith("event."):
            out.add(f)


def compile_ruleset(ruleset: dict[str, Any]) -> CompiledRuleset:
    try:
        version = ruleset["version"]
        default = ruleset["default"]
        default_decision = default["decision"]
        default_reason = default["reason"]
        raw_rules = ruleset["rules"]
    except (KeyError, TypeError) as exc:
        raise CompilationError("Malformed ruleset envelope") from exc

    compiled: list[CompiledRule] = []
    ref_facts: set[str] = set()
    for r in raw_rules:
        if not r.get("enabled", True):
            continue
        cr = compile_rule_text(r)
        compiled.append(cr)
        _collect_enabled_facts(cr.when, ref_facts)

    compiled.sort(key=lambda r: (r.priority, r.id))
    return CompiledRuleset(
        version=version,
        default_decision=default_decision,
        default_reason=default_reason,
        rules=compiled,
        referenced_facts=sorted(ref_facts),
    )
