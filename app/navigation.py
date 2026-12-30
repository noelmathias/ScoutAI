"""Deciding what the crawler does next: the planner, and the state it decides from.

After every step the crawler measures what is still missing (``app.gaps``), and the planner
chooses again: visit the most promising links, search Google, or stop. The planner is a
set of rules, not an LLM. Its decisions are quick, repeatable and explained in the action
history, and no text on a website can give it orders.

Searching comes last, for what the website's own links have not answered. The pages that
only a search has found have a budget of their own. They can therefore add to what a crawl
finds, but never take the place of a page that it would have visited anyway. Among them,
team pages come first, and then those that name the most founders and chief officers who
are still missing. Of equals, articles come before events, where most people work for other
companies.

Last of all come the pages that a website has for single groups of customers, such as
"/solutions/healthcare", if the other pages name few groups. They have a budget of their own as
well.

Nothing is done twice, and every step uses up a link, a query or a budget. The loop
therefore always ends.
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from app import leads
from app.browser import Link
from app.config import Settings
from app.gaps import Findings
from app.leads import FoundPage, PageKind
from app.pagination import find_next_page, is_page_link, split_page_number
from app.schemas import (
    InformationNeed,
    NavigationAction,
    NavigationLog,
    PageResult,
    SearchResult,
    SearchSource,
    StopReason,
)
from app.segments import classify_segment
from app.urls import (
    NEWS_INDEX,
    Relevance,
    brand_pattern,
    is_audience_page,
    is_excluded,
    is_in_scope,
    normalize_url,
    page_key,
    score_hint,
    score_link,
)

REPEAT_CATEGORY_PENALTY = 15  # Per page already chosen from the category, for variety.
COVERED_PENALTY = 40  # For pages about something that has already been found.
FOUND_SCORE = 80  # The relevance of a page that a search has found.
AUDIENCE_SCORE = 50  # The relevance of a page for one group of customers.
MAX_NEXT_PAGES = 2  # After the first page of a list.
MAX_LEADS = 3  # People from search results whom the program looks for on the website.

# The lists whose next pages can name more leaders, and how useful those are.
_NEXT_TEAM_PAGE = Relevance(80, "next team page", is_hint=True)
_NEXT_NEWS_PAGE = Relevance(30, "next news page", is_hint=True)
_NEXT_PAGES = {"team": _NEXT_TEAM_PAGE, "press": _NEXT_NEWS_PAGE, NEWS_INDEX: _NEXT_NEWS_PAGE}
_INDEXES = {NEWS_INDEX, _NEXT_NEWS_PAGE.category}

# Which pages usually have what. Careers pages are about none of it in particular.
_SUBJECTS = {
    "about": {InformationNeed.COMPANY_OVERVIEW, InformationNeed.LEADERSHIP},
    "team": {InformationNeed.LEADERSHIP, InformationNeed.LINKEDIN_PROFILES},
    "press": {InformationNeed.LEADERSHIP, InformationNeed.CONTACT_POINTS},
    "contact": {InformationNeed.CONTACT_POINTS},
    "sales": {InformationNeed.CONTACT_POINTS},
    "product": {InformationNeed.COMPANY_OVERVIEW, InformationNeed.TARGET_AUDIENCE},
    "pricing": {InformationNeed.TARGET_AUDIENCE},
    "customers": {InformationNeed.TARGET_AUDIENCE},
    NEWS_INDEX: {InformationNeed.LEADERSHIP},
    _NEXT_TEAM_PAGE.category: {InformationNeed.LEADERSHIP},
    _NEXT_NEWS_PAGE.category: {InformationNeed.LEADERSHIP},
}


# --- Links -------------------------------------------------------------------


class Frontier:
    """Links waiting to be visited. Each page is handed out at most once."""

    def __init__(self, domain: str) -> None:
        self._domain = domain
        self._waiting: dict[str, tuple[str, Relevance]] = {}
        self._found: dict[str, FoundPage] = {}  # By a search.
        self._from_search: set[str] = set()
        self._for_audience: dict[str, tuple[str, bool]] = {}  # With "names a known group".
        self._chosen_for_audience: set[str] = set()
        self._done: set[str] = set()
        self._chosen: Counter[str] = Counter()
        self._scores: dict[str, int] = {}
        # What a list's next page is worth, and how many came before it, by the current page.
        self._lists: dict[str, tuple[Relevance, int]] = {}

    def add(self, links: Iterable[Link]) -> int:
        """Queue the relevant in-scope links that are new, and return their number.

        Pages for one group of customers are kept as well, but only counted if they are of use
        as ordinary links.
        """
        before = len(self._waiting)
        for link in links:
            url = normalize_url(link.url)
            if url is None or not is_in_scope(url, self._domain) or is_page_link(link, url):
                continue
            first_page, number = split_page_number(url)
            url = first_page if number == 1 else url
            relevance = score_link(url, link.text, self._domain) or score_hint(
                url, link.text, self._domain
            )
            key = page_key(url)
            if key in self._done:
                continue
            if is_audience_page(url, self._domain):
                label = url.rsplit("/", 1)[1].removeprefix("for-").replace("-", " ")
                is_known_group = classify_segment(label, [label]) is not None
                self._for_audience.setdefault(key, (url, is_known_group))
            if relevance is None:
                continue
            known = self._waiting.get(key)
            if known is None or relevance.score > known[1].score:
                self._waiting[key] = (url, relevance)
        return len(self._waiting) - before

    def add_next_page(self, links: Iterable[Link], requested: str, url: str) -> int:
        """Queue the next page of a team or news list, and return how many are new: 0 or 1.

        ``requested`` is the page as it was handed out, and ``url`` is where it led to.
        """
        relevance, depth = self._lists.get(page_key(requested), (None, 0))
        if relevance is None or depth >= MAX_NEXT_PAGES:
            return 0
        following = find_next_page(links, url)
        if (
            following is None
            or not is_in_scope(following, self._domain)
            or is_excluded(following, self._domain)
        ):
            return 0
        key = page_key(following)
        if key in self._done or key in self._waiting:
            return 0
        self._waiting[key] = (following, relevance)
        self._lists[key] = (relevance, depth + 1)
        return 1

    def add_results(self, results: Iterable[SearchResult]) -> int:
        """Queue the pages of the website that a search has found and that may name leaders."""
        brand = brand_pattern(self._domain)
        before = len(self._found)
        for result in results:
            if result.source_type is not SearchSource.COMPANY_WEBSITE:
                continue
            page = leads.read_result(result, brand)
            if page is None or is_excluded(page.url, self._domain):
                continue
            key = page_key(page.url)
            if key not in self._done:
                self._found.setdefault(key, page)
        return len(self._found) - before

    def mark_done(self, url: str) -> None:
        """Never hand out this page (again)."""
        key = page_key(url)
        self._done.add(key)
        self._waiting.pop(key, None)
        self._found.pop(key, None)
        self._for_audience.pop(key, None)

    def best_found(self, known: Iterable[str]) -> tuple[FoundPage, list[str]] | None:
        """Return the best page that a search has found, and the new leaders its result names.

        ``known`` are the leaders whom the website has confirmed already.
        """
        known = list(known)
        rated = [
            (page, list(leads.without_known(page.leaders, known))) for page in self._found.values()
        ]

        def value(item: tuple[FoundPage, list[str]]) -> tuple[bool, bool, int, PageKind, int]:
            page, new_leaders = item
            top = len(set(new_leaders) & set(page.top_leaders))
            is_team_page = page.kind is PageKind.TEAM
            return bool(new_leaders), is_team_page, top, page.kind, len(new_leaders)

        return max(rated, key=value, default=None)  # The first of equals.

    def pop_found(self, known: Iterable[str]) -> str | None:
        """Hand out the best page that a search has found."""
        best = self.best_found(known)
        if best is None:
            return None
        url = best[0].url
        self.mark_done(url)
        self._scores[url] = FOUND_SCORE
        self._from_search.add(url)
        return url

    def has_audience_page(self) -> bool:
        return bool(self._for_audience)

    def pop_audience_page(self) -> str | None:
        """Hand out a page for one group of customers.

        Those whose address names a kind of customer come first. The others can be about
        anything, and stay in the order of the website's menu.
        """
        if not self._for_audience:
            return None
        url, _ = max(self._for_audience.values(), key=lambda item: item[1])  # First of equals.
        self.mark_done(url)
        self._scores[url] = AUDIENCE_SCORE
        self._chosen_for_audience.add(url)
        return url

    def is_for_audience(self, url: str) -> bool:
        """Tell whether a page was handed out to learn about one group of customers."""
        return url in self._chosen_for_audience

    def is_from_search(self, url: str) -> bool:
        """Tell whether a page was handed out because a search had found it."""
        return url in self._from_search

    def best(
        self, missing: Sequence[InformationNeed] | None = None, indexes: bool = False
    ) -> str | None:
        """Return the most useful waiting URL, or ``None`` if nothing useful is left.

        Pages about something that is no longer ``missing`` count for less, but are still
        worth a visit. Mere hints come after the pages that are clearly about something
        missing, and are ignored once it has been found. An index of articles is only
        returned if ``indexes`` is set.
        """
        scored = []
        for url, relevance in self._waiting.values():
            if relevance.category in _INDEXES and not indexes:
                continue
            is_covered = missing is not None and _is_covered(relevance.category, missing)
            value = self._value(relevance)
            if value <= 0 or (is_covered and relevance.is_hint):
                continue
            rank = 0 if relevance.is_hint else value - COVERED_PENALTY * is_covered
            scored.append((-rank, -value, len(url), url))  # Lowest is best.
        return min(scored)[-1] if scored else None

    def pop(
        self, missing: Sequence[InformationNeed] | None = None, indexes: bool = False
    ) -> str | None:
        """Hand out the best URL."""
        url = self.best(missing, indexes)
        if url is not None:
            _, relevance = self._waiting[page_key(url)]
            self.mark_done(url)
            self._chosen[relevance.category] += 1
            self._scores[url] = relevance.score
            is_article = relevance.is_hint and relevance.category != NEWS_INDEX
            if not is_article and (following := _NEXT_PAGES.get(relevance.category)):
                self._lists.setdefault(page_key(url), (following, 0))
        return url

    def score_of(self, url: str) -> int:
        """Return the relevance score of a URL that was handed out, or 0."""
        return self._scores.get(url, 0)

    def _value(self, relevance: Relevance) -> int:
        return relevance.score - REPEAT_CATEGORY_PENALTY * self._chosen[relevance.category]


def _is_covered(category: str, missing: Sequence[InformationNeed]) -> bool:
    """Tell whether everything that such pages are about has already been found."""
    subjects = _SUBJECTS.get(category)
    return subjects is not None and subjects.isdisjoint(missing)


# --- State -------------------------------------------------------------------


@dataclass(slots=True)
class NavigationState:
    """Everything the crawler knows about one company."""

    domain: str
    frontier: Frontier  # Discovered URLs.
    findings: Findings  # Extracted evidence.
    can_search: bool
    pages: dict[str, PageResult] = field(default_factory=dict)  # Visited URLs.
    missing: list[InformationNeed] = field(default_factory=lambda: list(InformationNeed))
    actions: list[NavigationAction] = field(default_factory=list)
    search_results: list[SearchResult] = field(default_factory=list)
    queries: set[str] = field(default_factory=set)
    steps: int = 0
    pages_requested: int = 0
    found_pages_requested: int = 0  # Those of them that a search has found.
    audience_pages_requested: int = 0  # Those of them for one group of customers.

    def log(self, stop_reason: StopReason) -> NavigationLog:
        return NavigationLog(
            stop_reason=stop_reason,
            missing=self.missing,
            actions=self.actions,
            search_results=self.search_results,
        )


# --- Planner -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Visit:
    """Load up to ``size`` pages at once, the best ones first."""

    size: int
    reason: str
    indexes: bool = False
    found: bool = False  # A page that a search has found, instead of a link.
    audience: bool = False  # Pages for one group of customers each.


@dataclass(frozen=True, slots=True)
class Search:
    query: str
    reason: str
    finds_pages: bool = False  # Pages of the website that may name leaders.


@dataclass(frozen=True, slots=True)
class Stop:
    reason: StopReason


# After these, no page of any kind is visited.
_FINAL_REASONS = {
    StopReason.REQUIREMENTS_MET,
    StopReason.STEP_BUDGET,
    StopReason.TIME_BUDGET,
}


class Planner:
    """Chooses the next step for one company, within its budgets."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def next_step(self, state: NavigationState, elapsed_seconds: float) -> Visit | Search | Stop:
        step = self._main_step(state, elapsed_seconds)
        limits = self._settings
        if (
            isinstance(step, Stop)
            and step.reason not in _FINAL_REASONS
            and InformationNeed.TARGET_AUDIENCE in state.missing
            and state.frontier.has_audience_page()
            and (left := limits.max_audience_pages_per_company - state.audience_pages_requested) > 0
        ):
            size = min(left, limits.max_concurrent_pages)
            return Visit(size, "each page may be for a group of customers", audience=True)
        return step

    def _main_step(
        self, state: NavigationState, elapsed_seconds: float
    ) -> Visit | Search | Stop:
        """Choose among everything but the pages for single groups of customers."""
        limits = self._settings
        if not state.missing:
            return Stop(StopReason.REQUIREMENTS_MET)
        if state.steps >= limits.max_navigation_steps:
            return Stop(StopReason.STEP_BUDGET)
        if elapsed_seconds >= limits.max_navigation_seconds:
            return Stop(StopReason.TIME_BUDGET)

        links_requested = (
            state.pages_requested - state.found_pages_requested - state.audience_pages_requested
        )
        pages_left = limits.max_pages_per_domain - links_requested
        if pages_left > 0 and state.frontier.best(state.missing):
            reason = f"best links for {', '.join(state.missing)}"
            return Visit(min(pages_left, limits.max_concurrent_pages), reason)
        # An index is of no use without a page left for the article that it leads to.
        if pages_left > 1 and state.frontier.best(state.missing, indexes=True):
            return Visit(1, "articles may name leaders", indexes=True)

        if state.can_search:
            wants_leaders = InformationNeed.LEADERSHIP in state.missing
            can_confirm = state.found_pages_requested < limits.max_search_pages_per_company
            may_search = len(state.queries) < limits.max_searches_per_company
            search = next(self._searches(state, wants_leaders and can_confirm), None)
            if can_confirm:
                looks_for_pages = search is not None and search.finds_pages and may_search
                if visit := self._visit_found(state, wants_leaders, is_last=not looks_for_pages):
                    return visit
            if search:
                return search if may_search else Stop(StopReason.SEARCH_BUDGET)
            if wants_leaders and not can_confirm:
                return Stop(StopReason.PAGE_BUDGET)
        return Stop(StopReason.PAGE_BUDGET if pages_left <= 0 else StopReason.NOTHING_LEFT)

    def _visit_found(
        self, state: NavigationState, wants_leaders: bool, is_last: bool
    ) -> Visit | None:
        """Choose a page that a search has found, if one is worth a visit now.

        Few of them can be visited. Apart from a team page that names a new leader, they all
        wait until no search can find a better one, whatever the order of the results is.
        """
        best = state.frontier.best_found(state.findings.leaders)
        if best is None:
            return None
        page, new_leaders = best
        if new_leaders and (is_last or page.kind is PageKind.TEAM):
            return Visit(1, "a search result names a leader of the company", found=True)
        if is_last and wants_leaders:
            return Visit(1, "a search result mentions leaders", found=True)
        return None

    def _searches(self, state: NavigationState, for_leaders: bool) -> Iterator[Search]:
        """Yield the searches that could help now, the most useful first.

        Without a page left to visit, a new name could not be confirmed. Then only the
        profiles of leaders who are already confirmed are searched for.
        """
        domain = state.domain
        wanted: list[Search] = []
        if for_leaders:
            reason = "no page has named enough leaders"
            wanted.append(Search(leads.leaders_on_website(domain), reason, finds_pages=True))
            reason = "announcements may name leaders"
            wanted.append(Search(leads.leaders_announced(domain), reason, finds_pages=True))
            reason = "names to look for on the website"
            wanted.append(Search(leads.leaders_on_linkedin(domain), reason))
            named = leads.possible_leaders(state.search_results, brand_pattern(domain))
            for name in list(leads.without_known(named, state.findings.leaders))[:MAX_LEADS]:
                query = leads.person_on_website(name, domain)
                wanted.append(Search(query, "a possible leader whom no visited page confirms"))
        if InformationNeed.LINKEDIN_PROFILES in state.missing:
            for name in state.findings.leaders_without_profile(state.search_results):
                query = leads.person_on_linkedin(name, domain)
                wanted.append(Search(query, "a leader whose profile the website does not link"))
        yield from (search for search in wanted if search.query not in state.queries)
