"""Output schema, thresholds and model names."""

import os

LABELS = ("foul", "goalkeeper_offence", "handball", "no_offence", "offside", "simulation")

BEHAVIOURS = ("answer", "escalate", "refuse")
OFFENCES = ("yes", "no")
CARDS = ("none", "yellow", "red")
RESTARTS = (
    "penalty",
    "direct_free_kick",
    "indirect_free_kick",
    "dropped_ball",
    "play_on",
    "none",
)

# Laws 1-17 in the 2026/27 PDF
FIRST_LAW, LAST_LAW = 1, 17
FIRST_LAW_PAGE, LAST_LAW_PAGE = 23, 76

MIN_CLASSIFIER_CONFIDENCE = 0.30

MAX_INCIDENT_CHARS = 1000
MIN_INCIDENT_CHARS = 10

# can be changed with environment variables
MODEL = os.environ.get("VAR_MODEL", "gemini-3.5-flash")
FALLBACK_MODEL = os.environ.get("VAR_FALLBACK_MODEL", "gemini-3.5-flash-lite")
