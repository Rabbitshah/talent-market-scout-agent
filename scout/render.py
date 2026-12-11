"""Render a MarketBrief as readable Markdown (the JSON is just brief.model_dump_json())."""

from __future__ import annotations

from .schemas import MarketBrief

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}


def _money(v: float, cur: str) -> str:
    if cur == "INR":
        return f"₹{v / 100_000:.1f} lakh"
    return f"{cur} {v:,.0f}"


def render_markdown(b: MarketBrief) -> str:
    r, rec, notes, m = b.request, b.recommendations, b.run_notes, b.metrics
    title = f"Talent market brief: {r.role or '?'} in {r.location or '?'}"
    out = [f"# {title}", "", f"_Generated {notes.generated_at:%Y-%m-%d %H:%M} UTC with {notes.model}_", ""]

    out += ["## Summary", "", b.summary, ""]
    out += [f"## Hiring outlook: **{b.hiring_outlook.label}**", "", b.hiring_outlook.reason, ""]

    out += ["## Insights", "", "| Confidence | Postings | Finding |", "|---|---|---|"]
    for i in b.insights:
        out.append(f"| {_BADGE[i.confidence]} | {i.posting_count} | {i.statement} |")
    out.append("")

    out += ["## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        sb = rec.salary_band
        out.append(f"- **Salary band (annual):** {_money(sb.low, sb.currency)} to {_money(sb.high, sb.currency)}, "
                   f"median {_money(sb.median, sb.currency)} ({sb.based_on_postings} postings)")
    else:
        out.append(f"- **Salary band:** {rec.salary_note}")
    if rec.lead_skills:
        out.append(f"- **Lead the job description with:** {', '.join(rec.lead_skills)}")
    out.append("")

    if m and m.top_skills:
        out += ["## Most requested skills", "", "| Skill | Postings | Share |", "|---|---|---|"]
        for skill, c in m.top_skills[:10]:
            out.append(f"| {skill} | {c} | {round(100 * c / max(m.analysed, 1))}% |")
        out.append("")
    if m and m.top_employers:
        out += ["## Top hiring employers", ""] + [f"- {e}: {c} postings" for e, c in m.top_employers] + [""]

    out += ["## Run notes", ""]
    if notes.questions_asked:
        out.append("**Questions asked**")
        out += [f"- Q: {qa.question}  \n  A: {qa.answer}" for qa in notes.questions_asked]
    else:
        out.append("**Questions asked:** none (request was clear)")
    p = notes.search_plan
    if p:
        out.append(f"\n**Search:** titles {', '.join(p.title_variants)}; where '{p.where or 'whole country'}' "
                   f"({p.country}); last {p.max_days_old} days"
                   + (f"; within {p.distance_km} km" if p.distance_km else ""))
    out.append(f"\n**Postings:** {notes.postings_fetched} unique fetched, {notes.postings_relevant} relevant, "
               f"{notes.postings_analysed} analysed by the model; broadened retries used: {notes.fetch_retries_used}")
    if notes.assumptions:
        out += ["", "**Assumptions**"] + [f"- {a}" for a in notes.assumptions]
    if notes.warnings:
        out += ["", "**Warnings**"] + [f"- {w}" for w in notes.warnings]
    out += ["", "**Confidence tags:** High = 50+ postings behind the number, Medium = 15-49, Low = under 15. "
                "Pay findings are capped at Medium when under 30% of postings disclose pay.", ""]
    return "\n".join(out)
