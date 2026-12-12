"""Map Gemini's answers onto the fixed schema. Unknown values become None."""

from __future__ import annotations

import re
from typing import Any

from .config import BEHAVIOURS, CARDS, FIRST_LAW, LAST_LAW, OFFENCES, RESTARTS
from .schema import Decision

NEGATORS = {"no", "not", "without", "never", "isnt", "isn't", "nor"}
UNKNOWN = {"", "null", "none given", "unknown", "unclear", "n/a", "na", "ambiguous"}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text)


def _mentions(text: str, pattern: str) -> bool:
    """True if the pattern appears without a negation in the 3 words before it (same clause)."""
    for match in re.finditer(pattern, text):
        clause = re.split(r"[,;.:()]", text[: match.start()])[-1]
        previous_words = re.findall(r"[a-z']+", clause)[-3:]
        if not NEGATORS.intersection(previous_words):
            return True
    return False


def normalize_behaviour(value: Any) -> str:
    text = _clean(value)
    if text in BEHAVIOURS:
        return text
    if _mentions(text, r"\b(refuse|out of scope|outside (the )?scope|not football)\b"):
        return "refuse"
    if _mentions(text, r"\b(answer|decision|decide)\b"):
        return "answer"
    return "escalate"


def normalize_offence(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = _clean(value)
    if text in OFFENCES:
        return text
    if text in UNKNOWN or re.search(r"\b(unclear|not clear|uncertain|unsure|cannot tell)\b", text):
        return None
    if text in {"none", "false", "no offence", "no offense", "no foul"} or re.match(r"(no|not|none)\b", text):
        return "no"
    if re.search(r"\b(no|not an?|not)\s+(offen[cs]e|foul|infringement)\b", text):
        return "no"
    return "yes"  # Gemini sometimes names the offence ("Holding", "Careless tackle")


def normalize_card(value: Any) -> str | None:
    text = _clean(value)
    if text in CARDS:
        return text
    if text in UNKNOWN:
        return None
    if _mentions(text, r"\b(red|second (yellow|caution)|sent off|sending off|dismissal)\b"):
        return "red"
    if _mentions(text, r"\b(yellow|caution|cautioned|booking|booked)\b"):
        return "yellow"
    if text in {"no", "no card", "no sanction", "nothing"} or re.search(
        r"\b(no|not|without)\b.*\b(card|caution|sanction)\b", text
    ):
        return "none"
    return None


def normalize_restart(value: Any) -> str | None:
    text = _clean(value)
    if text.replace(" ", "_") in RESTARTS:
        return text.replace(" ", "_")
    if text in UNKNOWN:
        return None
    if _mentions(text, r"\bpenalty( kick)?\b"):
        return "penalty"
    if _mentions(text, r"\bindirect\b"):
        return "indirect_free_kick"
    if _mentions(text, r"\bdirect\b"):  # \b: does not match "indirect"
        return "direct_free_kick"
    if _mentions(text, r"\bdropped ball\b"):
        return "dropped_ball"
    if _mentions(text, r"\b(play on|play continues|advantage)\b"):
        return "play_on"
    return None


def _first_int(value: Any) -> int | None:
    match = re.search(r"\d+", str(value)) if value is not None else None
    return int(match.group()) if match else None


def normalize_law(value: Any) -> int | None:
    number = _first_int(value)
    return number if number is not None and FIRST_LAW <= number <= LAST_LAW else None


def normalize_decision(raw: dict[str, Any]) -> Decision:
    offence = normalize_offence(raw.get("offence"))
    restart = normalize_restart(raw.get("restart"))
    if restart is None and offence == "no" and _clean(raw.get("restart")) in UNKNOWN | {"none"}:
        restart = "play_on"
    return Decision(
        behaviour=normalize_behaviour(raw.get("behaviour")),
        offence=offence,
        card=normalize_card(raw.get("card")),
        restart=restart,
        law=normalize_law(raw.get("law")),
        page=_first_int(raw.get("page")),
        rationale=str(raw.get("rationale") or "")[:500],
    )
