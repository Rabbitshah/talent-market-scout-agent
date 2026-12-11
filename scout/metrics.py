"""Every number in the brief is computed here, by code, from the postings.

The LLM never invents numbers: it receives the `Fact` list below and must cite fact ids,
so each insight traces back to a count of real postings.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from .salary import COUNTRY_CURRENCY, pay_stats
from .schemas import BatchResult, Confidence, Fact, MarketMetrics, Posting
from .skills import count_skills

# ---- confidence thresholds (justified in the README) -----------------------------------
HIGH_MIN = 50  # 50+ postings: shares move by only a few points if a handful of postings change
MEDIUM_MIN = 15  # 15-49: direction is reliable, exact numbers are not
# Below 15: directional only. Pay facts are capped at Medium when under 30% of postings disclose pay,
# because employers who publish pay are not a random sample.
PAY_DISCLOSURE_FOR_HIGH = 0.30

_STOP = {"senior", "junior", "sr", "jr", "lead", "principal", "staff", "associate", "entry", "level",
         "mid", "i", "ii", "iii", "the", "a", "an", "of", "and", "-", "/", "&"}


def core_tokens(title: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9+#]+", title.lower()) if t not in _STOP}


def title_matches(title: str, variants: list[str]) -> bool:
    """Cheap relevance pre-filter: all core words of at least one searched title appear in the posting title."""
    words = core_tokens(title)
    return any(core_tokens(v) and core_tokens(v) <= words for v in variants)


def confidence_for(n: int, kind: str = "", disclosure_share: Optional[float] = None) -> Confidence:
    level: Confidence = "High" if n >= HIGH_MIN else "Medium" if n >= MEDIUM_MIN else "Low"
    if kind == "pay" and level == "High" and (disclosure_share or 0) < PAY_DISCLOSURE_FOR_HIGH:
        level = "Medium"
    return level


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _money(v: float, cur: str) -> str:
    if cur == "INR":  # Indian readers think in lakhs
        return f"INR {v / 100_000:.1f} lakh"
    return f"{cur} {v:,.0f}"


def compute_metrics(
    postings: list[Posting],
    batch_results: list[BatchResult],
    title_variants: list[str],
    country: str,
    total_available: Optional[int] = None,
    now: Optional[datetime] = None,
) -> tuple[MarketMetrics, list[Posting]]:
    """Return the metrics and the list of postings judged relevant."""
    now = now or datetime.now(timezone.utc)
    analysis = {a.posting_id: a for br in batch_results for a in br.analyses}

    # Relevance: the LLM's judgement where we have it; the title filter for postings whose batch failed.
    relevant = [
        p for p in postings
        if (analysis[p.id].relevant if p.id in analysis else title_matches(p.title, title_variants))
    ]
    analysed = [p for p in relevant if p.id in analysis]
    m = MarketMetrics(
        fetched_unique=len(postings), relevant=len(relevant), analysed=len(analysed), total_available=total_available
    )
    n = len(relevant)
    facts: list[Fact] = []

    # ---- demand & volume
    facts.append(Fact(
        id="D1", kind="demand", n_postings=n,
        text=f"{n} relevant postings after removing duplicates and off-target jobs "
             f"({len(postings)} unique postings fetched"
             + (f"; Adzuna reports {total_available} matches for the main search)" if total_available else ")"),
    ))
    ages = [(now - p.created).total_seconds() / 86400 for p in relevant if p.created]
    if ages:
        m.share_last_7d = sum(a <= 7 for a in ages) / len(ages)
        m.share_last_14d = sum(a <= 14 for a in ages) / len(ages)
        m.median_age_days = round(statistics.median(ages), 1)
        facts.append(Fact(
            id="D2", kind="demand", n_postings=len(ages),
            text=f"{_pct(m.share_last_7d)} of postings are from the last 7 days and {_pct(m.share_last_14d)} "
                 f"from the last 14 days (median age {m.median_age_days} days)",
        ))
    employers = Counter(p.company for p in relevant if p.company and p.company != "Unknown")
    m.top_employers = employers.most_common(5)
    if m.top_employers:
        top5 = sum(c for _, c in m.top_employers)
        facts.append(Fact(
            id="D3", kind="demand", n_postings=n,
            text="Top hiring employers: " + ", ".join(f"{e} ({c})" for e, c in m.top_employers)
                 + f"; the top 5 account for {_pct(top5 / n)} of postings across {len(employers)} named employers",
        ))
    m.top_titles = Counter(p.title for p in relevant).most_common(5)
    if m.top_titles:
        facts.append(Fact(
            id="T1", kind="titles", n_postings=n,
            text="Most common posting titles: " + ", ".join(f"{t} ({c})" for t, c in m.top_titles),
        ))

    # ---- compensation
    currency = COUNTRY_CURRENCY.get(country, "USD")
    if relevant:
        pay = pay_stats(relevant, currency)
        m.pay = pay
        facts.append(Fact(
            id="P1", kind="pay", n_postings=n,
            text=f"{pay.n_disclosed} of {n} postings ({_pct(pay.disclosure_share)}) disclose pay"
                 + (f"; {pay.n_predicted_excluded} more carry Adzuna-estimated salaries, which are excluded"
                    if pay.n_predicted_excluded else ""),
        ))
        if pay.median is not None:
            facts.append(Fact(
                id="P2", kind="pay", n_postings=pay.n_disclosed,
                text=f"Median annual pay {_money(pay.median, currency)}; middle 50% "
                     f"{_money(pay.p25, currency)} to {_money(pay.p75, currency)} "
                     f"(from {pay.n_disclosed} postings; {pay.n_converted} converted from hourly/monthly; "
                     f"{pay.n_outliers_dropped} outliers dropped)",
            ))

    # ---- skills (counted once per posting, variants merged)
    if analysed:
        counts = count_skills(analysis[p.id].skills for p in analysed)
        m.top_skills = counts.most_common(15)
        for i, (skill, c) in enumerate(m.top_skills[:10], start=1):
            facts.append(Fact(
                id=f"S{i}", kind="skills", n_postings=len(analysed),
                text=f"{skill} is asked for in {c} of {len(analysed)} analysed postings ({_pct(c / len(analysed))})",
            ))

    m.facts = facts
    return m, relevant
