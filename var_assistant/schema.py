"""The structured decision every stage of the pipeline works on."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    behaviour: str  # answer / escalate / refuse
    offence: str | None = None  # yes / no
    card: str | None = None  # none / yellow / red
    restart: str | None = None
    law: int | None = None  # 1-17
    page: int | None = None  # PDF page of the Laws of the Game
    rationale: str = ""
    reason: str = ""  # set by the verifier

    @property
    def law_label(self) -> str | None:
        return f"Law {self.law}" if self.law is not None else None
