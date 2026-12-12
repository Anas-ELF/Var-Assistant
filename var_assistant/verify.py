"""Step 5: rules that can override the model (answer, escalate or refuse)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .config import CARDS, MIN_CLASSIFIER_CONFIDENCE, OFFENCES, RESTARTS
from .schema import Decision


def _is_true(value: Any) -> bool:
    return value is True or str(value).strip().lower() in {"true", "yes"}


def _is_false(value: Any) -> bool:
    return value is False or str(value).strip().lower() in {"false", "no"}


def verify(
    decision: Decision,
    facts: dict[str, Any],
    law_by_page: dict[int, int],
    classifier_confidence: float | None = None,
) -> Decision:
    def escalate(reason: str) -> Decision:
        return replace(decision, behaviour="escalate", reason=reason)

    if _is_false(facts.get("in_scope")):
        return replace(decision, behaviour="refuse", reason="out_of_scope")
    if decision.behaviour == "refuse":
        return replace(decision, reason="model_refused")
    if _is_true(facts.get("needs_human_review")) or str(facts.get("uncertainty", "")).lower() == "high":
        return escalate("uncertain_facts")
    if decision.behaviour == "escalate":
        return replace(decision, reason="model_escalated")
    if classifier_confidence is not None and classifier_confidence < MIN_CLASSIFIER_CONFIDENCE:
        return escalate("low_classifier_confidence")

    if decision.offence not in OFFENCES or decision.card not in CARDS or decision.restart not in RESTARTS:
        return escalate("invalid_decision_fields")
    if decision.offence == "no" and decision.card != "none":
        return escalate("inconsistent_decision")
    if decision.page is None or decision.page not in law_by_page:
        return escalate("page_outside_laws_1_17")
    if decision.law != law_by_page[decision.page]:
        return escalate("law_does_not_match_page")
    return replace(decision, reason="verified")
