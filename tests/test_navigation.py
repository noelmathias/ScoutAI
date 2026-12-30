"""Tests for the planner: what it does next, and when it stops."""

from typing import Any

import pytest
from builders import make_page

from app import leads
from app.browser import Link
from app.config import Settings
from app.gaps import Findings
from app.navigation import Frontier, NavigationState, Planner, Search, Stop, Visit
from app.schemas import InformationNeed, SearchResult, StopReason

DOMAIN = "acme.com"
OVERVIEW, AUDIENCE, CONTACT, LEADERS, LINKEDIN = InformationNeed


def state(*links: str, missing: Any = (LEADERS,), can_search: bool = True) -> NavigationState:
    """Return the state after a homepage with these links, which gave no information."""
    result = NavigationState(DOMAIN, Frontier(DOMAIN), Findings(DOMAIN), can_search)
    result.frontier.add(Link(f"https://acme.com{path}", "") for path in links)
    result.missing = list(missing)
    result.steps = result.pages_requested = 1
    return result


def plan(current: NavigationState, elapsed: float = 0, **settings: Any) -> Visit | Search | Stop:
    return Planner(Settings(**settings)).next_step(current, elapsed)


def website_result(path: str, title: str = "Our founders", query: str = "q") -> SearchResult:
    return SearchResult(
        title=title,
        url=f"https://acme.com{path}",
        snippet="",
        source_type="company_website",
        query=query,
    )


OUR_FOUNDERS = website_result("/blog/start")


def profile(name: str) -> SearchResult:
    return SearchResult(
        title=f"{name} - Founder - Acme | LinkedIn",
        url=f"https://www.linkedin.com/in/{name.replace(' ', '')}",
        snippet="",
        source_type="linkedin_profile",
        query="q",
    )


# --- Choosing the next step --------------------------------------------------


@pytest.mark.parametrize("path", ["/team", "/pricing", "/careers"])
def test_links_of_the_website_are_tried_before_a_search(path: str) -> None:
    step = plan(state(path))

    assert isinstance(step, Visit) and not step.found


@pytest.mark.parametrize("pages_requested", [1, 8])
def test_leaders_are_searched_for_when_the_links_or_pages_are_used_up(
    pages_requested: int,
) -> None:
    current = state(*(["/pricing"] if pages_requested == 8 else []))
    current.pages_requested = pages_requested

    step = plan(current, max_pages_per_domain=8)

    assert isinstance(step, Search)
    assert step.query == leads.leaders_on_website(DOMAIN)


def test_nothing_is_searched_for_that_is_not_missing() -> None:
    assert plan(state(missing=[AUDIENCE, CONTACT])) == Stop(StopReason.NOTHING_LEFT)


def test_visits_go_on_without_search() -> None:
    assert isinstance(plan(state("/pricing", can_search=False)), Visit)
    assert plan(state(can_search=False)) == Stop(StopReason.NOTHING_LEFT)


def test_every_search_is_made_once_and_the_names_found_are_followed_up() -> None:
    current = state()
    current.search_results = [profile("Jane Doe"), profile("John Roe")]
    queries = []
    while isinstance(step := plan(current, max_searches_per_company=20), Search):
        queries.append(step.query)
        current.queries.add(step.query)

    assert queries == [
        leads.leaders_on_website(DOMAIN),
        leads.leaders_announced(DOMAIN),
        leads.leaders_on_linkedin(DOMAIN),
        leads.person_on_website("Jane Doe", DOMAIN),
        leads.person_on_website("John Roe", DOMAIN),
    ]
    assert step == Stop(StopReason.NOTHING_LEFT)


def test_profile_is_searched_for_only_for_confirmed_leaders_without_one() -> None:
    current = state(missing=[LINKEDIN])
    current.findings.add(make_page("# Leadership\n\n#### Jane Doe\n\nCTO\n\n#### John Roe\n\nCEO"))
    current.search_results = [profile("John Roe"), profile("Mia Wong")]

    step = plan(current)

    assert isinstance(step, Search)
    assert step.query == leads.person_on_linkedin("Jane Doe", DOMAIN)


NAMED = "a search result names a leader of the company"
MENTIONED = "a search result mentions leaders"
JANE_JOINS = website_result("/blog/jane", title="Jane Doe joins Acme as CTO")
JOHN_SPEAKS = website_result("/events/42", title="John Roe, CEO of Acme, on stage")
FOUNDERS_SPEAK = website_result("/acmecon-2026", title="AcmeCon 2026").model_copy(
    update={"snippet": "John Roe, CEO, Acme · Ann Lee, CEO, Umbrella · Mia Wong, CTO, Acme"}
)
TEAM_PAGE = website_result("/about/team", title="Paul Kim, VP of Sales at Acme")


def test_team_page_that_names_a_leader_is_visited_before_the_next_search() -> None:
    current = state()
    current.frontier.add_results([website_result("/blog/a"), JOHN_SPEAKS, JANE_JOINS, TEAM_PAGE])

    assert plan(current) == Visit(1, NAMED, found=True)
    assert current.frontier.pop_found([]) == "https://acme.com/about/team"
    assert isinstance(plan(current), Search)


@pytest.mark.parametrize(
    ("waiting", "reason"),
    [(JOHN_SPEAKS, NAMED), (JANE_JOINS, NAMED), (OUR_FOUNDERS, MENTIONED)],
)
def test_other_pages_wait_until_nothing_better_can_be_found(
    waiting: SearchResult, reason: str
) -> None:
    current = state()
    current.frontier.add_results([waiting])

    for query in (leads.leaders_on_website(DOMAIN), leads.leaders_announced(DOMAIN)):
        step = plan(current)
        assert isinstance(step, Search) and step.query == query
        # Without another search, there is nothing to wait for.
        max_searches = len(current.queries)
        assert plan(current, max_searches_per_company=max_searches) == Visit(1, reason, found=True)
        current.queries.add(query)
    assert plan(current) == Visit(1, reason, found=True)


def test_articles_about_others_do_not_use_up_the_visits_before_the_founders_are_found() -> None:
    """Google first returned three articles about one executive each, then the founders."""
    current = state()
    executives = [("Ann Lee", "VP of Product"), ("Mia Wong", "VP of Sales"), ("Max Moe", "SVP")]
    settings = {"max_searches_per_company": 2, "max_search_pages_per_company": 3}
    results = [
        [website_result(f"/blog/{n}", f"{n} joins Acme as {r}") for n, r in executives],
        [FOUNDERS_SPEAK],
    ]

    visited = []
    while not isinstance(step := plan(current, **settings), Stop):
        if isinstance(step, Search):
            current.queries.add(step.query)
            current.frontier.add_results(results.pop(0))
        else:
            visited.append(current.frontier.pop_found(current.findings.leaders))
            current.found_pages_requested += 1

    assert len(visited) == 3 and visited[0] == "https://acme.com/acmecon-2026"


def test_with_enough_leaders_only_pages_that_name_new_ones_are_visited() -> None:
    current = state(missing=[LINKEDIN])
    current.frontier.add_results([OUR_FOUNDERS, JANE_JOINS, JOHN_SPEAKS])
    current.findings.add(make_page("Jane Doe is the CTO of Acme."))

    assert plan(current) == Visit(1, NAMED, found=True)
    assert current.frontier.pop_found(current.findings.leaders) == "https://acme.com/events/42"
    step = plan(current)
    assert isinstance(step, Search)
    assert step.query == leads.person_on_linkedin("Jane Doe", DOMAIN)


def test_pages_found_by_a_search_have_a_budget_of_their_own() -> None:
    current = state("/careers")
    current.frontier.add_results([TEAM_PAGE])
    settings = {"max_pages_per_domain": 8, "max_search_pages_per_company": 2}

    # Eight pages were visited, two of which a search had found: two links are left.
    current.pages_requested, current.found_pages_requested = 8, 2
    step = plan(current, **settings)
    assert isinstance(step, Visit) and step.size == 2 and not step.found
    current.pages_requested, current.found_pages_requested = 9, 1
    step = plan(current, **settings)
    assert isinstance(step, Visit) and step.found
    # A new name could not be confirmed any more, so none is searched for.
    current.pages_requested, current.found_pages_requested = 10, 2
    assert plan(current, **settings) == Stop(StopReason.PAGE_BUDGET)


# --- Budgets -----------------------------------------------------------------


def test_stops_when_nothing_is_missing() -> None:
    assert plan(state("/team", missing=[])) == Stop(StopReason.REQUIREMENTS_MET)


def test_step_budget() -> None:
    current = state("/team")
    current.steps = 5

    assert isinstance(plan(current, max_navigation_steps=6), Visit)
    assert plan(current, max_navigation_steps=5) == Stop(StopReason.STEP_BUDGET)


def test_time_budget() -> None:
    assert isinstance(plan(state("/team"), 59.9, max_navigation_seconds=60), Visit)
    stop = plan(state("/team"), 60, max_navigation_seconds=60)
    assert stop == Stop(StopReason.TIME_BUDGET)


def test_page_budget_limits_the_size_of_a_visit() -> None:
    current = state("/team", can_search=False)
    current.pages_requested = 6

    step = plan(current, max_pages_per_domain=8, max_concurrent_pages=3)
    assert isinstance(step, Visit) and step.size == 2
    current.pages_requested = 8
    assert plan(current, max_pages_per_domain=8) == Stop(StopReason.PAGE_BUDGET)


def test_search_budget() -> None:
    current = state()
    current.queries = {"one", "two"}

    assert isinstance(plan(current, max_searches_per_company=3), Search)
    assert plan(current, max_searches_per_company=2) == Stop(StopReason.SEARCH_BUDGET)


# --- Links -------------------------------------------------------------------


def test_what_is_missing_decides_which_link_is_best() -> None:
    links = [Link("https://acme.com/team", ""), Link("https://acme.com/pricing", "")]

    def first(*missing: InformationNeed) -> str | None:
        frontier = Frontier(DOMAIN)
        frontier.add(links)
        return frontier.pop(missing)

    assert first(LEADERS, AUDIENCE) == "https://acme.com/team"
    assert first(AUDIENCE) == "https://acme.com/pricing"


def test_covered_subjects_come_last_but_are_not_left_out() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add([Link(f"https://acme.com/{name}", "") for name in ("customers", "careers")])

    # Customer pages score higher, but the user groups are already known.
    assert [frontier.pop([LEADERS]) for _ in range(3)] == [
        "https://acme.com/careers",
        "https://acme.com/customers",
        None,
    ]


def test_hint_comes_after_recognised_pages_but_before_weak_covered_ones() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add(
        [
            Link("https://acme.com/blog/42", "Meet our new CEO"),
            Link("https://acme.com/company/x/press", ""),  # Scores less than the hint.
            Link("https://acme.com/a/b/c/customers", ""),
        ]
    )

    assert list(iter(lambda: frontier.pop([LEADERS]), None)) == [
        "https://acme.com/company/x/press",
        "https://acme.com/blog/42",
        "https://acme.com/a/b/c/customers",
    ]


def test_index_of_articles_comes_last_and_needs_a_page_for_an_article() -> None:
    current = state("/careers", can_search=False)
    current.frontier.add([Link("https://acme.com/blog", "Blog")])

    step = plan(current, max_pages_per_domain=8, max_concurrent_pages=3)
    assert isinstance(step, Visit) and not step.indexes
    assert current.frontier.pop(current.missing) == "https://acme.com/careers"
    assert current.frontier.pop(current.missing) is None

    current.pages_requested = 6
    assert plan(current, max_pages_per_domain=8) == Visit(1, "articles may name leaders", True)
    current.pages_requested = 7
    assert plan(current, max_pages_per_domain=8) == Stop(StopReason.NOTHING_LEFT)
    current.pages_requested, current.missing = 6, [CONTACT]
    assert plan(current, max_pages_per_domain=8) == Stop(StopReason.NOTHING_LEFT)


def test_link_text_can_make_an_unknown_page_worth_a_visit() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add([Link("https://acme.com/blog/42", "Why our founders left their jobs")])

    assert frontier.best([AUDIENCE]) is None
    assert frontier.best([LEADERS]) == "https://acme.com/blog/42"


def test_search_results_are_queued_once_and_within_the_website() -> None:
    frontier = Frontier(DOMAIN)
    frontier.mark_done("https://acme.com/about")

    added = frontier.add_results(
        [
            website_result("/about"),  # Already visited.
            website_result("/login"),
            website_result("/de/blog/founders"),
            website_result("/blog/release", title="Release 2.0"),
            profile("Jane Doe"),
            website_result("/blog/a"),
            website_result("/blog/a"),
            website_result("/blog/b"),
        ]
    )

    assert added == 2
    chosen = list(iter(lambda: frontier.pop_found([]), None))
    assert chosen == [f"https://acme.com/blog/{name}" for name in "ab"]
    assert frontier.pop() is None
    assert frontier.score_of(chosen[0]) == 80
    assert frontier.is_from_search(chosen[0]) and not frontier.is_from_search("https://acme.com/")


def test_founders_come_before_other_leaders_and_articles_before_events() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add_results(
        [
            website_result("/customers/phoenix", title="Phoenix CEO Jane Doe on Acme"),
            website_result("/events", title="Events for founders"),
            website_result("/blog/founders", title="A lunch for founders"),
            website_result("/events/7", title="Max Moe, Head of Sales at Acme, on stage"),
            website_result("/library/7", title="Ann Lee, Head of Product at Acme"),
            website_result("/blog/ann", title="Ann Lee joins Acme as Head of Product"),
            FOUNDERS_SPEAK,
            JOHN_SPEAKS.model_copy(update={"title": "Paul Kim, CFO of Acme, on stage"}),
            JANE_JOINS,
            TEAM_PAGE,
        ]
    )

    paths = [
        "about/team",
        "acmecon-2026",  # Two chief officers.
        *("blog/jane", "events/42"),  # One.
        *("blog/ann", "library/7", "events/7"),
        *("blog/founders", "events"),  # Nobody's name.
    ]
    assert list(iter(lambda: frontier.pop_found([]), None)) == [
        f"https://acme.com/{path}" for path in paths
    ]


def test_founders_who_are_already_confirmed_do_not_speak_for_a_page() -> None:
    snippet = "John Roe, CEO, Acme · Max Moe, Head of Sales, Acme"
    event = FOUNDERS_SPEAK.model_copy(update={"snippet": snippet})
    article = website_result("/blog/ann", title="Ann Lee joins Acme as Head of Product")

    def first(*known: str) -> str | None:
        frontier = Frontier(DOMAIN)
        frontier.add_results([event, article])
        return frontier.pop_found(known)

    assert first() == "https://acme.com/acmecon-2026"
    assert first("John Roe") == "https://acme.com/blog/ann"


@pytest.mark.parametrize("missing", [None, [LEADERS]])
def test_number_of_new_links_is_reported(missing: Any) -> None:
    frontier = Frontier(DOMAIN)
    links = [Link("https://acme.com/team", ""), Link("https://acme.com/xyz", "")]

    assert (frontier.add(links), frontier.add(links)) == (1, 0)
    assert frontier.pop(missing) == "https://acme.com/team"
    assert frontier.add(links) == 0


# --- Lists with several pages ------------------------------------------------


def numbered(path: str, count: int = 9) -> list[Link]:
    return [Link(f"https://acme.com{path}?page={n}", str(n)) for n in range(1, count + 1)]


def visited(frontier: Frontier, path: str, links: list[Link], text: str = "") -> list[str]:
    """Follow a list as the crawler does, and return the pages that were handed out."""
    frontier.add([Link(f"https://acme.com{path}", text)])
    urls = []
    while url := frontier.pop([LEADERS], indexes=True):
        urls.append(url.removeprefix("https://acme.com"))
        frontier.add_next_page(links, url, url)
        frontier.add(links)
    return urls


@pytest.mark.parametrize(("path", "text"), [("/team", ""), ("/blog", "Blog"), ("/press", "")])
def test_lists_are_followed_for_two_more_pages(path: str, text: str) -> None:
    urls = visited(Frontier(DOMAIN), path, numbered(path), text)

    assert urls == [path, f"{path}?page=2", f"{path}?page=3"]


@pytest.mark.parametrize(("path", "text"), [("/pricing", ""), ("/customers", ""), ("/about", "")])
def test_other_lists_are_not_followed(path: str, text: str) -> None:
    assert visited(Frontier(DOMAIN), path, numbered(path), text) == [path]


def test_article_is_not_a_list() -> None:
    path = "/blog/meet-our-ceo"

    assert visited(Frontier(DOMAIN), path, numbered(path), "Meet our CEO") == [path]


def test_first_page_is_the_list_itself() -> None:
    frontier = Frontier(DOMAIN)

    added = frontier.add(
        [Link("https://acme.com/team", "Team"), Link("https://acme.com/team?page=1", "Team")]
    )

    assert (added, frontier.pop()) == (1, "https://acme.com/team")
    assert frontier.pop() is None


def test_next_page_is_only_of_use_while_leaders_are_missing() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add([Link("https://acme.com/team", "")])
    frontier.add_next_page(numbered("/team"), frontier.pop() or "", "https://acme.com/team")

    assert frontier.best([LINKEDIN, CONTACT]) is None
    assert frontier.best([LEADERS]) == "https://acme.com/team?page=2"


def test_next_news_page_waits_like_the_list_itself() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add([Link("https://acme.com/blog", "Blog")])
    url = frontier.pop([LEADERS], indexes=True) or ""
    frontier.add_next_page(numbered("/blog"), url, url)

    assert frontier.best([LEADERS]) is None
    assert frontier.best([LEADERS], indexes=True) == "https://acme.com/blog?page=2"


def test_redirected_list_is_followed_where_it_led_to() -> None:
    frontier = Frontier(DOMAIN)
    frontier.add([Link("https://acme.com/team", "")])
    url = frontier.pop() or ""

    added = frontier.add_next_page(numbered("/company/people"), url, f"{url[:16]}/company/people")

    assert (added, frontier.pop()) == (1, "https://acme.com/company/people?page=2")


def test_list_that_leads_in_circles_ends() -> None:
    circle = [Link(f"https://acme.com/team?cursor={c}", "Next") for c in "ab"]

    assert len(visited(Frontier(DOMAIN), "/team", circle)) == 3


# --- Pages for one group of customers each -----------------------------------

# Unlike "/solutions/...", these addresses are of no use as ordinary links.
GROUP_PAGES = ("/for/fraud-detection", "/for/startups", "/for-healthcare")
FOR_GROUPS = "each page may be for a group of customers"


def test_audience_pages_come_after_every_link_and_search() -> None:
    links = state("/pricing", *GROUP_PAGES, missing=[AUDIENCE, LEADERS])

    step = plan(links)
    assert isinstance(step, Visit) and not step.audience
    assert links.frontier.pop(links.missing) == "https://acme.com/pricing"
    assert isinstance(plan(links), Search)
    assert plan(links, max_searches_per_company=0) == Visit(3, FOR_GROUPS, audience=True)


@pytest.mark.parametrize("missing", [[], [LEADERS], [CONTACT, LINKEDIN]])
def test_audience_pages_are_only_visited_if_the_audience_is_missing(missing: Any) -> None:
    step = plan(state(*GROUP_PAGES, missing=missing, can_search=False))

    assert isinstance(step, Stop)


def test_audience_pages_have_a_budget_of_their_own() -> None:
    current = state("/pricing", *GROUP_PAGES, missing=[AUDIENCE], can_search=False)
    current.pages_requested = 8
    settings = {"max_pages_per_domain": 8, "max_audience_pages_per_company": 2}

    # The ordinary budget is used up, and the link that waits stays where it is.
    assert plan(current, **settings) == Visit(2, FOR_GROUPS, audience=True)
    current.pages_requested, current.audience_pages_requested = 9, 1
    assert plan(current, **settings) == Visit(1, FOR_GROUPS, audience=True)
    current.pages_requested, current.audience_pages_requested = 10, 2
    assert plan(current, **settings) == Stop(StopReason.PAGE_BUDGET)
    # Those visited do not count as ordinary pages.
    more = settings | {"max_pages_per_domain": 9}
    assert plan(current, **more) == Visit(1, "best links for target_audience")


def test_audience_pages_can_be_switched_off() -> None:
    current = state(*GROUP_PAGES, missing=[AUDIENCE], can_search=False)

    assert isinstance(plan(current, max_audience_pages_per_company=0), Stop)


def test_time_and_step_budgets_end_audience_pages_as_well() -> None:
    current = state(*GROUP_PAGES, missing=[AUDIENCE], can_search=False)

    assert plan(current, 60, max_navigation_seconds=60) == Stop(StopReason.TIME_BUDGET)
    current.steps = 5
    assert plan(current, max_navigation_steps=5) == Stop(StopReason.STEP_BUDGET)


def test_audience_pages_that_name_a_known_group_come_first_and_each_once() -> None:
    frontier = state(*GROUP_PAGES, *GROUP_PAGES).frontier

    urls = [frontier.pop_audience_page() for _ in range(4)]

    assert urls == [
        "https://acme.com/for/startups",
        "https://acme.com/for-healthcare",
        "https://acme.com/for/fraud-detection",
        None,
    ]
    assert not frontier.has_audience_page()
    assert all(frontier.is_for_audience(url) for url in urls[:3])
    assert frontier.add([Link(urls[0], "")]) == 0


def test_audience_page_that_was_visited_as_an_ordinary_link_is_not_visited_again() -> None:
    frontier = state("/solutions/startups", missing=[AUDIENCE]).frontier

    assert frontier.pop([AUDIENCE]) == "https://acme.com/solutions/startups"
    assert not frontier.is_for_audience("https://acme.com/solutions/startups")
    assert frontier.pop_audience_page() is None
