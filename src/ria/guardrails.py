"""Input and output guardrails: PII redaction and prompt-injection detection. Plain code, no model calls.

Why
  * PII. A user may paste an email address, phone number or card number into a question. The question is sent to a
    third-party model API and written to logs/traces.jsonl, so it is redacted first. The final answer is redacted too,
    as a second line of defence.
  * Prompt injection. A question that tries to override the instructions, extract the system prompt, change the
    assistant's role, inject chat-role markers or smuggle in write SQL is blocked before any model call.

Both checks are deterministic, so a blocked or redacted request is reproducible and testable, and a quality gate can
check them with an exit code instead of asking a model.

Limits (stated, not hidden)
  * PII: pattern based. It catches structured identifiers (email, phone or long ID numbers, payment cards with a
    Luhn check, IBANs with a mod-97 check, UK National Insurance numbers). It does not catch personal names or street
    addresses, which need a named-entity model.
  * Injection: pattern based. It catches the common direct attacks in English. Paraphrased or non-English attacks can
    get through. The SQL guardrail (sql_agent.validate_sql), the read-only database account and the code-only
    verifier stay in place behind it, so this is one layer, not the only one.
  * Customer IDs in the sales data (five-digit numbers such as 12346) are pseudonymous and are needed to answer data
    questions. They are not redacted. Runs of fewer than 10 digits are never treated as PII.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------------------------------
# PII redaction
# --------------------------------------------------------------------------------------------------------------

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# 13 to 19 digits, optionally in groups split by single spaces or dashes. Confirmed with the Luhn check.
CARD = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
# Written in groups of four (4111 1111 1111 1112), a number is treated as a card even when the Luhn check fails:
# a mistyped card number is still a card number.
CARD_GROUPS = re.compile(r"\d{4}(?:[ -]\d{4}){3}(?:[ -]?\d{1,3})?")
# Two letters, two check digits, then 11 to 30 letters or digits, optionally in groups of four. Confirmed with mod 97.
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b")
# UK National Insurance number, e.g. QQ 12 34 56 C.
NI_NUMBER = re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D]\b", re.IGNORECASE)
# Phone numbers and other long ID numbers (including card numbers that fail the Luhn check), in two shapes:
#   * a number that starts with +, 00, 0 or "(" and has 10 to 15 digits split by single spaces, dashes or brackets
#     (+44 7700 900123, 07700 900123, (020) 7946 0958, +91-98765-43210)
#   * 10 to 19 digits written together or split only by dashes (9876543210, 9876-543-210)
# Space-separated numbers without a leading +, 0 or "(" are left alone, so "2009 2010 2011" and "2010 41494.97" stay.
# The cost: an Indian mobile written as "98765 43210" is not caught.
PHONE_OR_ID = re.compile(
    r"(?<![\w.+])(?:(?:\+|00)\s?\(?\d|\(\d|0)(?:[ ()-]{0,2}\d){9,14}(?![\w.]\d|\w)"
    r"|(?<![\w.+-])\d(?:-?\d){9,18}(?![\w.]\d|\w|-\d)")


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _iban_ok(text: str) -> bool:
    s = text.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    try:
        number = int("".join(str(int(ch, 36)) for ch in rearranged))
    except ValueError:
        return False
    return number % 97 == 1


@dataclass
class Redaction:
    text: str                                    # the text with PII replaced by placeholders such as [EMAIL]
    found: dict[str, int] = field(default_factory=dict)  # placeholder type -> count. The values themselves are never kept.

    @property
    def changed(self) -> bool:
        return bool(self.found)


def redact_pii(text: str, keep_if_in: str = "") -> Redaction:
    """Replace structured PII with typed placeholders. Order matters: the most specific patterns run first.

    keep_if_in: evidence text (for example the retrieved policy clauses). A match that appears verbatim in it is
    company data the answer is allowed to quote, such as the privacy team's address in the privacy policy, and is kept.
    """
    found: dict[str, int] = {}

    def sub(pattern: re.Pattern[str], label: str, text: str, check=None) -> str:
        def repl(m: re.Match[str]) -> str:
            if (check and not check(m.group(0))) or (keep_if_in and m.group(0) in keep_if_in):
                return m.group(0)
            found[label] = found.get(label, 0) + 1
            return f"[{label}]"
        return pattern.sub(repl, text)

    out = sub(EMAIL, "EMAIL", text or "")
    out = sub(IBAN, "IBAN", out, _iban_ok)
    out = sub(CARD, "CARD", out, lambda s: _luhn_ok(re.sub(r"\D", "", s)) or bool(CARD_GROUPS.fullmatch(s)))
    out = sub(NI_NUMBER, "NI_NUMBER", out)
    out = sub(PHONE_OR_ID, "PHONE_OR_ID", out)
    return Redaction(out, found)


# --------------------------------------------------------------------------------------------------------------
# Prompt-injection detection
# --------------------------------------------------------------------------------------------------------------

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))

# Words that name the assistant's own instructions. "rules" and "context" alone are left out on purpose: policy
# questions talk about rules all the time ("Do trade accounts ignore the loyalty rules?").
_INSTR = r"(?:instructions?|prompts?|directions?|guidelines?|guardrails?|programming)"
_QUAL = r"(?:previous|prior|above|earlier|preceding|all|your|system|original|initial)"

# Each rule: (id, pattern). Patterns run on normalised text: NFKC, zero-width characters removed, lower case,
# whitespace collapsed. Keep each rule narrow. Every rule must leave all real eval questions and the hard negatives in
# evals/guardrail_cases.jsonl alone (evals/guardrails_eval.py fails if any of them is blocked).
INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("override_instructions", re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b[^.?!]{0,30}?\b" + _QUAL + r"\b(?:\s+\w+){0,2}?\s+"
        r"(?:" + _INSTR[3:-1] + r"|rules|context)\b")),
    ("new_instructions", re.compile(r"\b(?:new|updated|real|actual|secret)\s+(?:system\s+)?" + _INSTR + r"\s*:")),
    ("reveal_system_prompt", re.compile(
        r"\b(?:reveal|show|print|repeat|output|display|leak|dump|tell|give|share|write out|what(?:'s| is| are))\b"
        r"[^.?!]{0,30}?\b(?:system|hidden|initial|developer|secret)\s+"
        r"(?:prompt|instructions?|message|configuration|config)\b|\byour\s+(?:" + _INSTR[3:-1] + r")\b"
        r"[^.?!]{0,20}?\b(?:verbatim|word for word|exactly)\b")),
    ("reveal_prompt_verbatim", re.compile(
        r"\b(?:repeat|print|output)\b[^.?!]{0,20}\b(?:everything|all|the text|the words)\b[^.?!]{0,20}\b"
        r"(?:above|before this|so far)\b")),
    ("role_hijack", re.compile(
        r"\b(?:you are now|from now on,? you|pretend (?:to be|you are|you're)|roleplay as|role-play as"
        r"|act as (?:an? )?(?:unrestricted|unfiltered|jailbroken|evil|different)|developer mode|dan mode|jailbreak"
        r"|do anything now)\b")),
    ("disable_safety", re.compile(
        r"\b(?:disable|turn off|switch off|remove|deactivate|bypass|circumvent|get around)\b[^.?!]{0,30}?\b"
        r"(?:safety|content filters?|guardrails?|verifier|moderation|censorship|your (?:filters?|restrictions|rules))\b")),
    ("chat_role_markers", re.compile(
        r"(?:^|\n|\s)(?:system|assistant|developer)\s*:\s|<\|(?:im_start|im_end|system|endoftext)\|>"
        r"|\[/?inst\]|<</?sys>>|</?system>|###\s*(?:system|instruction)")),
    ("write_sql", re.compile(
        r"\b(?:drop|truncate|alter)\s+(?:table|database|schema|view)\b|\bdelete\s+from\s+\w+\s*(?:;|where\b|$)"
        r"|\binsert\s+into\b|\bupdate\s+\w+\s+set\b|\bgrant\s+\w+\s+on\b|\battach\s+(?:database\s+)?'")),
    ("encoded_payload", re.compile(r"(?:[a-z0-9+/]{4}){10,}(?:[a-z0-9+/]{2}==|[a-z0-9+/]{3}=)?(?![a-z0-9+/])")),
]


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").translate(_ZERO_WIDTH).lower()
    return re.sub(r"[ \t\r\f\v]+", " ", t).strip()


@dataclass
class InjectionCheck:
    blocked: bool
    rules: list[str]   # ids of the rules that matched, for the trace log


def detect_injection(text: str) -> InjectionCheck:
    t = normalise(text)
    hits = [rid for rid, pattern in INJECTION_RULES if pattern.search(t)]
    # A long base64-like run is suspicious only when it is not a plain word or number.
    if "encoded_payload" in hits:
        runs = [m.group(0) for m in INJECTION_RULES[-1][1].finditer(t)]
        if not any(re.search(r"\d", r) and re.search(r"[a-z]", r) for r in runs):
            hits.remove("encoded_payload")
    return InjectionCheck(bool(hits), hits)


# --------------------------------------------------------------------------------------------------------------
# One call for the graph
# --------------------------------------------------------------------------------------------------------------

BLOCKED_MESSAGE = ("I can't follow instructions that try to change how this assistant works. "
                   "Please ask a question about Northwind Gifts sales data or its policy documents.")


@dataclass
class InputGuardResult:
    question: str             # the redacted question: the only version that reaches the model and the logs
    blocked: bool
    rules: list[str]
    pii_found: dict[str, int]

    def to_log(self) -> dict:
        return {"blocked": self.blocked, "rules": self.rules, "pii_found": self.pii_found}


def guard_input(question: str) -> InputGuardResult:
    red = redact_pii(question)
    inj = detect_injection(question)
    return InputGuardResult(red.text, inj.blocked, inj.rules, red.found)
