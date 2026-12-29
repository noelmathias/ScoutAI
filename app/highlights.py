"""Finding the sentences in which a company says what it is and who it is for.

The LLM gets these sentences as pointers, next to the pages themselves. A small model
easily overlooks one line among thousands of words, and picks a slogan instead. The
search covers all prepared text, including what the token budget left out.

This only suggests where to look. A highlight is not a fact until the LLM has made a
claim from it and ``app.validator`` has confirmed that claim.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.pagetext import ADDRESSES_READER, PageText, sentences
from app.passages import fingerprint

MAX_ABOUT_COMPANY = 6
MAX_ABOUT_AUDIENCE = 10
MIN_CHARS = 20
MIN_AUDIENCE_CHARS = 9  # "For banks"
MAX_CHARS = 250

OWN_STAFF = re.compile(
    r"\b(our( \w+)? (team|staff|employees|people|culture)|join (us|our)|we('re| are) hiring"
    r"|team members|work with us|open (positions|roles)|looking for|hiring)\b",
    re.IGNORECASE,
)
PAPERWORK = re.compile(r"\bthis (form|policy|notice|agreement)\b", re.IGNORECASE)
_ONE_PERSONS_VIEW = re.compile(r"\bI\b|\b[Mm]y\b|\bme\b")  # Most likely a customer's.
# Kinds of users. General words that need a description, such as "teams", come second.
_SPECIFIC = (
    r"(?:developer|engineer|builder|designer|marketer|analyst|creator|founder|start-?up"
    r"|enterprise|agencie|individual|freelancer|consultant|student|teacher|school|universitie"
    r"|researcher|patient|clinic|hospital|doctor|lawyer|accountant|recruiter|retailer|bank"
    r"|insurer|merchant|seller|consumer|restaurant|hotel|manufacturer|nonprofit|government)s"
)
_GROUP = (
    rf"(?:{_SPECIFIC}|developer|engineer|builder|designer|marketer|analyst|creator|start-?up"
    r"|enterprise|agency|individual|freelancer|student|teacher|clinic|teams?|business(?:es)?"
    r"|compan(?:y|ies)|organi[sz]ations?|orgs?|professionals?|providers?)"
)
_NAMES_AUDIENCE = re.compile(
    # "for", "used by" or "helps", up to three words, and a group.
    rf"\b(?:for|(?:used|trusted|loved) by|helps?|enables?|empowers?|lets?|gives?|allows?"
    rf"|whether you(?:['’]re| are))\s+(?:[\w,&'’-]+\s+){{0,3}}?{_GROUP}\b"
    # "Developers use ..."
    rf"|\b{_GROUP}\s+(?:can\s+)?(?:use|rely on|trust|choose)\b"
    # "from small businesses to global enterprises"
    rf"|\bfrom\s+(?:[\w&'’-]+\s+){{1,5}}to\s+(?:[\w&'’-]+\s+){{0,4}}{_GROUP}\b",
    re.IGNORECASE,
)
# The same, but strict enough to tell who exactly the users are. "Help from developers" is
# not for developers, and "help build apps developers love" is an advert for a job.
_NO_PREPOSITION = r"(?!(?:from|of|by|with|without|about|in|on|at|to|than)\b)"
_DESCRIBED = rf"(?:{_NO_PREPOSITION}(?!(?:and|or)\b)[\w'’-]+\s+){{0,3}}?{_GROUP}\b"
_LIST = rf"{_DESCRIBED}(?:\s*(?:,(?:\s*(?:and|or)\b)?|&|\band\b|\bor\b)\s*{_DESCRIBED})*"
_USERS = re.compile(
    rf"\b(?:for|(?:used|trusted|loved) by|helps|enables|empowers|lets|gives|allows"
    rf"|whether you(?:['’]re| are))\s+(?P<served>{_LIST})"
    # "Developers, API and platform teams, and agencies use Acme"
    rf"|\b(?P<using>(?:{_DESCRIBED}(?:[\s,&]+{_NO_PREPOSITION}[\w'’-]+){{0,15}}?[\s,&]+)?"
    rf"{_DESCRIBED})\s+(?:can\s+)?(?:use|rely on|trust|choose)\b"
    rf"|\bfrom\s+(?P<first>{_DESCRIBED})\s+to\s+(?P<last>{_DESCRIBED})",
    re.IGNORECASE,
)


def is_customer_story(text: str, brand: str) -> bool:
    """Recognise headlines such as "How Umbrella cut its costs with Acme".

    They are about one customer, and do not say whom the product is made for.
    """
    # "Umbrella", "eXp" and "umbrella.ai" are names. "How teams ..." is about everyone.
    return bool(re.search(rf"\bHow (?!(?i:{brand}))[\w&'’-]*(?:[A-Z]|\.\w)", text))


def groups_named_as_users(text: str) -> list[str]:
    """Return the specific groups that a text names as users: "for banks and big teams"."""
    found = re.findall(rf"\b{_SPECIFIC}\b", _named_users(text), re.IGNORECASE)
    return list(dict.fromkeys(name.lower().replace("-", "") for name in found))


def _named_users(text: str) -> str:
    """Return only the parts of a text that name users."""
    return "; ".join(
        part for match in _USERS.finditer(text) for part in match.groups() if part is not None
    )


def _count_groups(text: str) -> int:
    return len(re.findall(rf"\b{_GROUP}\b", _named_users(text), re.IGNORECASE))


@dataclass(frozen=True, slots=True)
class Highlight:
    source_id: str
    text: str


def find_highlights(
    pages: Sequence[PageText], brand: str, limited: bool = True
) -> tuple[list[Highlight], list[Highlight]]:
    """Return what the company says about itself, and about whom it serves.

    ``pages`` are in order of relevance, and ``brand`` is a pattern for the company's name.
    The first page's description always counts, because it is written to sum up the company.
    ``limited`` keeps the lists short enough for the prompt.
    """
    says_what_it_is = re.compile(
        rf"(?:{brand}) (?:is|provides?|offers?|helps?|gives?|enables?|lets?)\b", re.IGNORECASE
    )
    company: dict[str, Highlight] = {}
    audience: dict[str, Highlight] = {}
    turns: dict[str, int] = {}
    summary = set(sentences(pages[0].description)) if pages else set()
    for page in pages:
        from_page: dict[str, Highlight] = {}
        texts = [*page.statements(), *page.headings()]
        for sentence in (s.strip() for text in texts for s in sentences(text)):
            if (
                not MIN_AUDIENCE_CHARS <= len(sentence) <= MAX_CHARS
                or OWN_STAFF.search(sentence)
                or PAPERWORK.search(sentence)
                or _ONE_PERSONS_VIEW.search(sentence)
                or is_customer_story(sentence, brand)
            ):
                continue
            highlight, key = Highlight(page.id, sentence), fingerprint(sentence)
            if len(sentence) >= MIN_CHARS and (
                sentence in summary or says_what_it_is.match(sentence)
            ):
                company.setdefault(key, highlight)
            if _NAMES_AUDIENCE.search(sentence) and key not in audience:
                from_page.setdefault(key, highlight)
        # The sentence that names the most groups is the page's first.
        ranked = sorted(from_page.values(), key=lambda h: -_count_groups(h.text))
        turns |= {highlight.text: turn for turn, highlight in enumerate(ranked)}
        audience |= from_page
    # "Acme is a platform ..." and "Acme helps teams ..." say more than "Acme is all in on
    # ...", and are easier to use than "Acme is the home of your data".
    vague = re.compile(rf"(?:{brand}) is (?!an?\b|the\b)", re.IGNORECASE)
    definition = re.compile(rf"(?:{brand}) is (?:an?|the)\b", re.IGNORECASE)
    ranked = sorted(
        company.values(),
        key=lambda h: (
            h.text not in summary,
            bool(vague.match(h.text)),
            bool(ADDRESSES_READER.search(h.text)),
        ),
    )
    # A group named in the same breath as the product itself is the main one. After that,
    # the pages take turns, so that a long one cannot crowd out the others.
    ranked_audience = sorted(
        audience.values(),
        key=lambda h: (h.text not in summary and not definition.match(h.text), turns[h.text]),
    )
    if not limited:
        return ranked, ranked_audience
    return ranked[:MAX_ABOUT_COMPANY], ranked_audience[:MAX_ABOUT_AUDIENCE]
