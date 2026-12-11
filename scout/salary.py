"""Turn messy posting salaries into one currency and one period (annual).

Rules, in order:
1. Ignore salaries Adzuna predicted itself (salary_is_predicted) - the employer did not disclose them.
2. Use the midpoint of min/max (or whichever one exists).
3. Detect the pay period from the text ("per hour", "/month" ...); if the text says nothing,
   infer it from the size of the number, using per-currency thresholds.
4. Convert to annual: hourly x 2080, daily x 260, weekly x 52, monthly x 12.
5. Drop outliers with the 1.5 x IQR rule (only when there are enough values to judge).
"""

from __future__ import annotations

import re
import statistics
from typing import Literal, Optional

from .schemas import PayStats, Posting

Period = Literal["hourly", "daily", "weekly", "monthly", "annual"]

ANNUALISE = {"hourly": 2080, "daily": 260, "weekly": 52, "monthly": 12, "annual": 1}

COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "za": "ZAR",
}

# Upper bounds (in local currency) below which an unlabelled number is read as hourly / monthly.
# Example for USD: 45 -> hourly, 6,000 -> monthly, 85,000 -> annual.
# Currencies not listed use the default row.
_THRESHOLDS = {
    "default": {"hourly": 300, "monthly": 15_000},
    "INR": {"hourly": 2_000, "monthly": 150_000},  # 80,000 INR is far more likely monthly than annual
    "MXN": {"hourly": 1_000, "monthly": 80_000},
    "ZAR": {"hourly": 1_000, "monthly": 100_000},
    "BRL": {"hourly": 500, "monthly": 40_000},
    "PLN": {"hourly": 500, "monthly": 40_000},
}

_UNIT = r"(?:\bper\s+|\ban?\s+|/\s*)"  # "per hour", "an hour", "/hr"
_PATTERNS: list[tuple[Period, re.Pattern]] = [
    ("hourly", re.compile(_UNIT + r"(?:hour|hr)\b|\bhourly\b", re.I)),
    ("daily", re.compile(_UNIT + r"day\b|\bdaily rate\b|\bday rate\b", re.I)),
    ("weekly", re.compile(_UNIT + r"week\b|\bweekly\b", re.I)),
    ("monthly", re.compile(_UNIT + r"month\b|\bmonthly\b", re.I)),
    ("annual", re.compile(_UNIT + r"(?:year|annum)\b|\bannual(?:ly)?\b|\bp\.a\.|\bLPA\b|\bCTC\b", re.I)),
]


def detect_period(value: float, text: str, currency: str) -> tuple[Period, bool]:
    """Return (period, inferred_from_size). inferred_from_size=True means the text gave no hint."""
    t = _THRESHOLDS.get(currency, _THRESHOLDS["default"])
    for period, pattern in _PATTERNS:
        if pattern.search(text):
            # Text can mention periods for other reasons ("50 calls per hour", "annual leave").
            # Trust the hint only if the number fits it: a non-annual period needs a value below the
            # "monthly" bound, and "annual" needs a value above the "hourly" bound ("annual leave").
            plausible = value >= t["hourly"] if period == "annual" else value < t["monthly"]
            if plausible:
                return period, False
            break
    if value < t["hourly"]:
        return "hourly", True
    if value < t["monthly"]:
        return "monthly", True
    return "annual", True


def annual_salary(posting: Posting, currency: str) -> Optional[tuple[float, bool]]:
    """Annual pay for one posting, or None if it has no employer-disclosed salary.

    Returns (annual_value, was_converted)."""
    if posting.salary_is_predicted:
        return None
    values = [v for v in (posting.salary_min, posting.salary_max) if v and v > 0]
    if not values:
        return None
    mid = sum(values) / len(values)
    # Only the text near pay words matters, but titles/descriptions are short, so scan both.
    period, _ = detect_period(mid, f"{posting.title} {posting.description}", currency)
    return mid * ANNUALISE[period], period != "annual"


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


def pay_stats(postings: list[Posting], currency: str) -> PayStats:
    """Median and middle-50% annual pay across postings that disclose pay."""
    annual: list[float] = []
    converted = predicted = 0
    for p in postings:
        if p.salary_is_predicted and (p.salary_min or p.salary_max):
            predicted += 1
        res = annual_salary(p, currency)
        if res is None:
            continue
        value, was_converted = res
        annual.append(value)
        converted += was_converted

    n_disclosed = len(annual)
    dropped = 0
    if len(annual) >= 8:  # IQR needs a handful of points to mean anything
        q1, _, q3 = _quartiles(annual)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        kept = [v for v in annual if lo <= v <= hi]
        dropped = len(annual) - len(kept)
        annual = kept

    stats = PayStats(
        currency=currency,
        n_disclosed=n_disclosed,
        disclosure_share=n_disclosed / len(postings) if postings else 0.0,
        n_converted=converted,
        n_outliers_dropped=dropped,
        n_predicted_excluded=predicted,
    )
    if annual:
        stats.p25, stats.median, stats.p75 = (round(v, -2) for v in _quartiles(sorted(annual)))
    return stats
