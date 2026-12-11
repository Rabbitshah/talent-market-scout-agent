"""Merge spelling variants of the same skill and count each skill once per posting.

The LLM is asked for canonical names already; this is a deterministic safety net on top,
so "Postgres", "postgres", "PostgreSQL" and "Postgre SQL" all count as one skill.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# lower-cased, punctuation-stripped variant -> canonical name
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "postgre": "PostgreSQL",
    "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server", "microsoft sql server": "SQL Server",
    "mysql": "MySQL", "sql": "SQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node js": "Node.js",
    "react": "React", "reactjs": "React", "react js": "React",
    "py": "Python", "python": "Python", "python3": "Python",
    "golang": "Go", "go": "Go", "c sharp": "C#", "csharp": "C#", "c++": "C++", "cpp": "C++",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "tableau": "Tableau", "looker": "Looker",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "Google Cloud", "google cloud platform": "Google Cloud",
    "google cloud": "Google Cloud", "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "AI", "artificial intelligence": "AI", "nlp": "NLP", "natural language processing": "NLP",
    "ci cd": "CI/CD", "cicd": "CI/CD", "ci/cd": "CI/CD",
    "autocad": "AutoCAD", "auto cad": "AutoCAD", "solidworks": "SolidWorks", "solid works": "SolidWorks",
    "communication": "Communication", "communication skills": "Communication",
    "stakeholder management": "Stakeholder management",
}


def _key(skill: str) -> str:
    s = skill.strip().lower()
    s = re.sub(r"[\s\-_]+", " ", s)
    s = re.sub(r"[^\w+#/. ]", "", s)
    return s.strip(" .")


def canonical(skill: str) -> str:
    """Known variants map to one name; anything else keeps the LLM's spelling, tidied."""
    key = _key(skill)
    if not key:
        return ""
    return ALIASES.get(key, re.sub(r"\s+", " ", skill.strip()))


def count_skills(per_posting: Iterable[Iterable[str]]) -> Counter:
    """Each inner iterable is one posting's skills. A skill counts at most once per posting.

    Unknown skills are grouped case-insensitively ("dbt" and "DBT" are one skill) and shown
    with their most common spelling."""
    counts: Counter = Counter()  # grouping key -> number of postings
    spellings: dict[str, Counter] = {}
    for skills in per_posting:
        seen: set[str] = set()
        for raw in skills:
            name = canonical(raw)
            key = _key(name)
            if not key:
                continue
            spellings.setdefault(key, Counter())[name] += 1
            seen.add(key)
        counts.update(seen)
    return Counter({spellings[k].most_common(1)[0][0]: n for k, n in counts.items()})
