"""Following a list that is spread over several pages.

Only the direct next page of a list is ever of interest. The numbers next to it, and the
way back, are links to the same list, not to pages of their own.
"""

import re
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.browser import Link
from app.urls import normalize_url, page_key

_PARAMETERS = frozenset(["page", "paged", "pg"])
_PATH = re.compile(r"(?<=.)/page/(\d{1,4})$", re.IGNORECASE)
# The page itself may be chosen by a number here, such as in "index.php?page=7".
_NOT_A_LIST = re.compile(r"^/?$|\.(php|aspx?|jsp|cgi)$", re.IGNORECASE)

_ARROWS = "›»→>"
_THINGS = r"(?: (?:page|posts?|articles?|entries|news|results))?"
_NEXT = re.compile(rf"(?:(?:next|older){_THINGS}\s*[{_ARROWS}]*|[{_ARROWS}]+)")
_OTHER = re.compile(
    rf"(?:(?:go to )?(?:page )?\d{{1,4}}|(?:[‹«←<]*\s*)?(?:previous|prev|newer|first|last){_THINGS}"
    r"\s*[›»→>]*|[‹«←<]+)"
)


def split_page_number(url: str) -> tuple[str, int | None]:
    """Return a list's address without the page number, and the number if there is one.

    ``/team?page=2`` and ``/team/page/2`` both are page 2 of ``/team``.
    """
    parts = urlsplit(url)
    if match := _PATH.search(parts.path):
        return urlunsplit(parts._replace(path=parts.path[: match.start()])), int(match[1])
    query = parse_qsl(parts.query, keep_blank_values=True)
    numbers = [value for name, value in query if name.lower() in _PARAMETERS]
    is_number = len(numbers) == 1 and re.fullmatch(r"[0-9]{1,4}", numbers[0])
    if not is_number or _NOT_A_LIST.search(parts.path):
        return url, None
    rest = [(name, value) for name, value in query if name.lower() not in _PARAMETERS]
    return urlunsplit(parts._replace(query=urlencode(rest))), int(numbers[0])


def is_page_link(link: Link, url: str) -> bool:
    """Recognise links such as "2" and "Next", which only turn the pages of a list."""
    _, number = split_page_number(url)
    label = _label(link)
    if number is not None and not label:
        return True
    turns = link.is_next or bool(_NEXT.fullmatch(label) or _OTHER.fullmatch(label))
    return turns and (number is not None or bool(urlsplit(url).query))


def find_next_page(links: Iterable[Link], current: str) -> str | None:
    """Return the address of the page after ``current`` in the same list, if it is linked."""
    base, number = split_page_number(current)
    following = (1 if number is None else number) + 1
    by_number = None
    for link in links:
        url = normalize_url(link.url)
        if url is None or page_key(url) == page_key(current):
            continue
        link_base, link_number = split_page_number(url)
        is_labelled = link.is_next or _NEXT.fullmatch(_label(link)) is not None
        if link_number is None:
            # Such as "?cursor=x". A "next" with another path is another article.
            if is_labelled and urlsplit(url).query and _path(url) == _path(base):
                return url
        elif page_key(link_base) == page_key(base):
            # Some lists count from 0, so that "?page=1" is the second page.
            if is_labelled and link_number in {following, following - 1} - {number}:
                return url
            if link_number == following:
                by_number = by_number or url
    return by_number


def _label(link: Link) -> str:
    return " ".join(link.text.lower().split())


def _path(url: str) -> str:
    return page_key(urlunsplit(urlsplit(url)._replace(query="")))
