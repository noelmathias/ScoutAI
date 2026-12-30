"""Telling what kind of group a target segment is.

The rules only read the group's own name, and its deciding words must be in a quotation.
A name that does not settle the matter gets no kind: "individuals", "early teams" and
"AI agents" are neither an industry, nor a type of company, nor a role.
"""

import re
from collections.abc import Iterable

from app.schemas import SegmentKind

# People by what they do.
_ROLES = frozenset(
    "developer engineer coder programmer designer marketer analyst architect administrator admin"
    " scientist researcher manager recruiter accountant lawyer attorney doctor physician nurse"
    " clinician teacher educator journalist writer consultant freelancer founder executive leader"
    " cto ciso cio cfo ceo seller salesperson operator tester maintainer".split()
)
# What makes a team, or professionals, a role.
_FUNCTIONS = frozenset(
    "engineering software platform api data analytics security governance compliance qa testing"
    " product design marketing sales revenue support finance accounting legal hr recruiting it"
    " devops infrastructure operation research procurement ml backend frontend mobile".split()
)
_COMPANY_TYPES = frozenset(
    "startup scaleup enterprise agency smb sme nonprofit corporation isv unicorn".split()
)
# What makes companies a type. An industry in front of them counts more.
_TRAITS = frozenset(
    "small medium midsize midsized midmarket large big growing global saas b2b b2c public"
    " private software technology tech".split()
)
_INDUSTRIES = frozenset(
    "healthcare health medical pharmaceutical biotech finance financial fintech banking insurance"
    " retail ecommerce manufacturing logistics automotive education edtech government energy"
    " telecom telecommunication hospitality travel gaming media legal construction agriculture"
    " aerospace".split()
)
# Organisations that belong to one industry by their name alone.
_INDUSTRY_MEMBERS = frozenset(
    "bank insurer hospital clinic retailer manufacturer school university restaurant hotel"
    " airline".split()
)
_COMPANIES = frozenset("company business organization organisation firm provider".split())
_GROUPS_OF_PEOPLE = frozenset("team professional department".split())

_HEADS = _ROLES | _COMPANY_TYPES | _INDUSTRY_MEMBERS | _COMPANIES | _GROUPS_OF_PEOPLE
# "Developers in banks" are developers, and "teams building APIs" are any teams.
_DESCRIPTION = re.compile(
    r"\s(who|that|which|whose|with|without|in|at|of|from|for|across|on|to|using)\s.*"
)


def classify_segment(segment: str, quotes: Iterable[str]) -> SegmentKind | None:
    """Return the kind of a group, or ``None`` if its name leaves that open.

    ``quotes`` are the group's evidence. "Startups and developers" are of two kinds, so
    they get none.
    """
    parts = [_words(part) for part in re.split(r",|&|/|\band\b|\bor\b", _own_name(segment))]
    parts = [part for part in parts if part]
    if not parts:
        return None
    head = parts[-1][-1]
    quoted = [set(_words(quote)) for quote in quotes]
    kinds = set()
    for part in parts:
        # "API and platform teams" are API teams and platform teams.
        is_complete = part is parts[-1] or part[-1] in _HEADS
        kind, reasons = _kind_of(part if is_complete else [*part, head])
        kinds.add(kind if any(reasons <= words for words in quoted) else None)
    return kinds.pop() if len(kinds) == 1 else None


def _kind_of(words: list[str]) -> tuple[SegmentKind | None, set[str]]:
    """Return the kind of a single group, and the words that decide it."""
    *before, head = words
    described = set(before)
    if head in _ROLES:
        return SegmentKind.ROLE, {head}
    if head in _GROUPS_OF_PEOPLE:
        functions = described & (_FUNCTIONS | _ROLES)
        return (SegmentKind.ROLE, functions) if functions else (None, set())
    if head in _INDUSTRY_MEMBERS or (head in _INDUSTRIES and not before):
        return SegmentKind.INDUSTRY, {head}
    if head in _COMPANIES | _COMPANY_TYPES:
        if industries := described & _INDUSTRIES:
            return SegmentKind.INDUSTRY, industries
        if head in _COMPANY_TYPES:
            return SegmentKind.COMPANY_TYPE, {head}
        if traits := described & _TRAITS:
            return SegmentKind.COMPANY_TYPE, traits
    return None, set()


def _own_name(segment: str) -> str:
    """Leave out what only describes the group.

    "Startups building apps" are startups. In "startup engineering teams", the word before
    "engineering" is singular, so it belongs to the name of the teams.
    """
    name = _DESCRIPTION.sub("", f"{segment.lower()} ")
    words = name.split()
    for index, word in enumerate(words[1:], start=1):
        before = words[index - 1]
        is_plural = _singular(before) != before
        if word.endswith("ing") and is_plural and _singular(before) in _HEADS:
            return " ".join(words[:index])
    return name


def _words(text: str) -> list[str]:
    joined = re.sub(r"[-\u2010\u2011]", "", text.lower())  # "Start-ups" are startups.
    return [_singular(word) for word in re.findall(r"[^\W_]+", joined)]


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return f"{word[:-3]}y"
    if word.endswith(("sses", "shes", "ches")):
        return word[:-2]
    if word in {"sales", "saas"} or word.endswith("ss"):
        return word
    return word[:-1] if word.endswith("s") and len(word) > 3 else word
