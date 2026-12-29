"""Finding leaders with Google: what to search for, and how to read the results.

Titles and snippets are written by others and may be wrong or out of date. They are used
for two things only:

* A name is a lead. It says which page of the company's website is worth a visit, and gets
  into a profile only if a page there confirms the person.
* The LinkedIn profile of a leader who is already confirmed. LinkedIn does not allow
  crawlers, so the profile itself cannot be checked. The result must name exactly that
  person, together with the company, and must be the only one that does.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import IntEnum
from urllib.parse import urlsplit

from app.candidates import Person, find_people
from app.leadership import is_leading_role, is_name_like, is_person_name, is_top_role
from app.pagetext import PageText, Source
from app.schemas import PageDocument, SearchResult, SearchSource
from app.urls import brand_name

_LEADER_WORD = (
    r"\b(?:(?:co-?)?founders?|ceo|cto|cfo|coo|cmo|cpo|cro|cio|ciso|chief \w+(?: \w+)? officer"
    r"|president|[se]?vp|head of|director|general counsel|executive|leadership)\b"
)
_LEADER_WORDS = re.compile(_LEADER_WORD, re.IGNORECASE)
# Pages that name other companies' leaders, titles without a person, or writers without
# saying that they work here.
_NOT_ABOUT_LEADERS = re.compile(
    r"/(customers?|customer-stories|case-?stud(y|ies)|success-stories|testimonials?|partners?"
    r"|careers?|jobs?|docs?|support|help|authors?)(/|$)"
)
_TEAM_PAGE = re.compile(
    r"/(about(-us)?|company|team|our-team|people|leadership|management|founders?)/?$"
)
_ARTICLE = re.compile(r"/(blog|news|newsroom|press|press-releases?|announcements?|articles?)/")
# Most people at an event work for other companies. "Acmecon 2026" is one, too.
_EVENT = re.compile(
    r"\b(events?|conferences?|summits?|agendas?|speakers?|schedules?|webinars?|meetups?"
    r"|hackathons?|\w*(con|conf) ?20\d\d)\b",
    re.IGNORECASE,
)
_FORMER = re.compile(
    r"\b(former(ly)?|ex|previously|past|until|left)\b[^,;|]{0,30}$", re.IGNORECASE
)
_OUTSIDER = re.compile(
    r"\s+(customers?|clients?|users?|partners?|investors?|resellers?|competitors?)\b",
    re.IGNORECASE,
)
# "Acme Labs" can be Acme, but "Acme Foods" is most likely another company.
_COMPANY_FORMS = frozenset(
    "inc ltd llc gmbh corp co ag ai hq labs io technologies software".split()
)


# --- Queries -----------------------------------------------------------------


def leaders_on_website(domain: str) -> str:
    return f'site:{domain} (founder OR "co-founder" OR CEO OR CTO OR "leadership team")'


def leaders_announced(domain: str) -> str:
    return f'site:{domain} (CFO OR COO OR "VP of" OR "Head of") (joins OR joined OR welcome)'


def leaders_on_linkedin(domain: str) -> str:
    return f'site:linkedin.com/in "{brand_name(domain)}" (founder OR CEO OR CTO OR president)'


def person_on_website(name: str, domain: str) -> str:
    return f'site:{domain} "{_unquoted(name)}"'


def person_on_linkedin(name: str, domain: str) -> str:
    return f'site:linkedin.com/in "{_unquoted(name)}" "{brand_name(domain)}"'


def _unquoted(name: str) -> str:
    return " ".join(re.sub(r"[\"“”()]", " ", name).split())


# --- Results -----------------------------------------------------------------


def mentions_leaders(result: SearchResult) -> bool:
    return bool(_LEADER_WORDS.search(f"{result.title} {result.snippet}"))


class PageKind(IntEnum):
    """Pages of the website that a search can find. Higher ones are more promising."""

    EVENT = 0
    OTHER = 1
    ARTICLE = 2
    TEAM = 3


@dataclass(frozen=True, slots=True)
class FoundPage:
    """A page of the website that is worth a visit, judged by its search result."""

    url: str
    kind: PageKind
    leaders: tuple[str, ...]  # Whom the result itself calls a leader of the company.
    top_leaders: tuple[str, ...]  # The founders and chief officers among them.


def read_result(result: SearchResult, brand: str) -> FoundPage | None:
    """Judge a page by its search result. Returns ``None`` if it is not worth a visit."""
    address = urlsplit(str(result.url))
    section = (address.hostname or "").split(".")[0]  # As in "docs.acme.com".
    path = f"/{section}{address.path.lower()}"
    person = re.fullmatch(r'site:\S+ "([^"]+)"', result.query)
    is_named = person and person[1].lower() in f"{result.title} {result.snippet}".lower()
    if _NOT_ABOUT_LEADERS.search(path) or not (is_named or mentions_leaders(result)):
        return None
    if _TEAM_PAGE.search(path):
        kind = PageKind.TEAM
    elif _EVENT.search(f"{re.sub(r'[/_-]', ' ', path)} | {result.title}"):
        kind = PageKind.EVENT
    else:
        kind = PageKind.ARTICLE if _ARTICLE.search(path) else PageKind.OTHER
    leaders = list(_leaders_in(result, brand))
    return FoundPage(
        url=str(result.url),
        kind=kind,
        leaders=tuple(person.name for person in leaders),
        top_leaders=tuple(person.name for person in leaders if is_top_role(person.role)),
    )


def _leaders_in(result: SearchResult, brand: str) -> Iterator[Person]:
    """Yield the people whom a result gives a leading title at the company.

    A snippet consists of pieces of the page: "Jane Doe. CEO @ Acme ; John Roe. CTO @ Acme".
    """
    snippet = re.sub(r"\s*(?:[·;|•]|\.{3}|…)\s+|(?<=[a-z]{2})(?=[A-Z][a-z]+ [A-Z])", "\n\n",
                     result.snippet)
    snippet = re.sub(rf"\.\s+(?={_LEADER_WORD})", ", ", snippet, flags=re.IGNORECASE)
    # Only with what is read from a page to find people.
    page = PageDocument.model_construct(
        source_url=result.url, title="", description="", text=f"{result.title}\n\n{snippet}"
    )
    for person in find_people([PageText(Source("S1", page))], brand):
        if is_leading_role(person.role):
            yield person


def possible_leaders(results: Iterable[SearchResult], brand: str) -> list[str]:
    """Return the names of people whom LinkedIn results describe as the company's leaders.

    ``brand`` is the pattern for the company's name.
    """
    names = (
        _person_in(result)
        for result in results
        if result.source_type is SearchSource.LINKEDIN_PROFILE
        and mentions_leaders(result)
        and _names_company(result, brand)
    )
    return list(dict.fromkeys(name for name in names if name))


def find_profile(name: str, results: Sequence[SearchResult], brand: str) -> SearchResult | None:
    """Return the LinkedIn profile of a confirmed leader, if there is no doubt whose it is."""
    profiles = {
        str(result.url): result
        for result in reversed(results)  # So that the first of equal addresses remains.
        if result.source_type is SearchSource.LINKEDIN_PROFILE
        and _words(_person_in(result) or "") == _words(name)
        and _names_company(result, brand)
    }
    return next(iter(profiles.values())) if len(profiles) == 1 else None


def _person_in(result: SearchResult) -> str | None:
    """Read the name from a title like "Jane Doe, MBA - CEO - Acme | LinkedIn"."""
    name = re.split(r"\s+[-–—]\s+|\s*\|\s*", result.title, maxsplit=1)[0]
    name = re.sub(r"\(.*?\)", " ", name).partition(",")[0]
    name = " ".join(name.split())
    is_whole = len(name.split()[-1].strip(".")) > 1 if name else False  # Not "Jane D."
    return name if is_whole and is_person_name(name) else None


def _names_company(result: SearchResult, brand: str) -> bool:
    """Tell whether a result says that the person works at the company."""
    position = re.split(r"\s+[-–—]\s+|\s*\|\s*", result.title, maxsplit=1)[1:]
    before_company = r"(?:\bat|\bof|\bexperience:|@)\s*(?:the\s+)?"
    return any(
        (is_name_like(match["name"]) or _is_web_address(text[match.end("name") :]))
        and not _FORMER.search(text[: match.start("name")])
        and not _OUTSIDER.match(text[match.end("name") :])
        and not _is_longer_name(text[match.end("name") :])
        for text, lead_in in (
            *((text, rf"(?:^|[-–—|,&]\s*|{before_company})") for text in position),
            (result.snippet, before_company),
        )
        for match in re.finditer(rf"{lead_in}(?P<name>{brand})", text, re.IGNORECASE)
    )


def _is_web_address(following: str) -> bool:
    """Recognise "CEO @ acme.com", where the name has no capital letter."""
    return re.match(r"\.[a-z]{2,}\b", following) is not None


def _is_longer_name(following: str) -> bool:
    word = re.match(r"\s+([A-Z]\w*)", following)
    return word is not None and word[1].lower() not in _COMPANY_FORMS


def _words(name: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", name.lower())


def without_known(names: Iterable[str], known: Iterable[str]) -> Iterator[str]:
    """Leave out names that the website has already confirmed, middle names aside."""
    confirmed = [set(_words(name)) for name in known]
    for name in names:
        words = set(_words(name))
        if not any(words <= other or other <= words for other in confirmed):
            yield name
