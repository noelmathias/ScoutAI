"""Tests for recognising the page links of a list, and finding its next page."""

import pytest

from app.browser import Link
from app.pagination import find_next_page, is_page_link, split_page_number

HOME = "https://acme.com"


def link(path: str, text: str = "", is_next: bool = False) -> Link:
    return Link(f"{HOME}{path}", text, is_next)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/team", ("/team", None)),
        ("/team?page=2", ("/team", 2)),
        ("/team?dept=sales&paged=3", ("/team?dept=sales", 3)),
        ("/team/page/2", ("/team", 2)),
        ("/blog/PAGE/12", ("/blog", 12)),
        ("/team?page=about", ("/team?page=about", None)),
        ("/team?page=1&pg=2", ("/team?page=1&pg=2", None)),
        ("/team?p=42", ("/team?p=42", None)),  # WordPress numbers its articles like this.
        ("/index.php?page=7", ("/index.php?page=7", None)),  # Any page of the site.
        ("/page/2", ("/page/2", None)),
        ("/web/page/speed", ("/web/page/speed", None)),
        ("/team?page=99999999999", ("/team?page=99999999999", None)),
    ],
)
def test_page_numbers_are_split_off(path: str, expected: tuple[str, int | None]) -> None:
    base, number = split_page_number(f"{HOME}{path}")

    assert (base.removeprefix(HOME), number) == expected


@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        ("/team?page=2", "2", True),
        ("/team?page=2", "", True),
        ("/team/page/2", "Go to page 2", True),
        ("/team?page=5", "Last »", True),
        ("/blog?cursor=x", "Older posts →", True),
        ("/blog?before=x", "« Previous", True),
        ("/team?page=1", "Team", False),  # A link to the list itself.
        ("/team", "Team", False),
        ("/blog/next-steps", "Next", False),
        ("/team?dept=sales", "Next generation", False),
        ("/team?dept=sales", "", False),
    ],
)
def test_page_links_are_recognised(path: str, text: str, expected: bool) -> None:
    assert is_page_link(link(path, text), f"{HOME}{path}") is expected


@pytest.mark.parametrize(
    ("current", "links", "expected"),
    [
        ("/team", [link(f"/team?page={n}", str(n)) for n in (1, 2, 3, 9)], "/team?page=2"),
        ("/team", [link("/team/page/3", "3"), link("/team/page/2", "2")], "/team/page/2"),
        ("/team/page/2", [link("/team", "1"), link("/team/page/3", "3")], "/team/page/3"),
        ("/team?page=2", [link("/team?page=1", "Previous"), link("/team?page=2", "2")], None),
        ("/blog", [link("/blog?cursor=x", "Older posts")], "/blog?cursor=x"),
        ("/blog", [link("/blog?cursor=x", "More", is_next=True)], "/blog?cursor=x"),
        ("/blog", [link("/blog?tag=x", "Security")], None),
        ("/blog", [link("/blog/other", "Next", is_next=True)], None),  # Another article.
        ("/team", [link("/blog?page=2", "2"), link("/careers?page=2", "Next")], None),
        ("/team?dept=a", [link("/team?dept=b&page=2", "2")], None),  # Another list.
        # Counted from 0.
        ("/team", [link("/team?page=1", "Next ›"), link("/team?page=2", "3")], "/team?page=1"),
        ("/team?page=1", [link("/team?page=2", "Next ›")], "/team?page=2"),
        ("/team?page=1", [link("/team?page=1", "Next")], None),
        ("/team", [], None),
    ],
)
def test_only_the_direct_next_page_is_found(
    current: str, links: list[Link], expected: str | None
) -> None:
    found = find_next_page(links, f"{HOME}{current}")

    assert found == (f"{HOME}{expected}" if expected else None)


def test_other_hosts_are_not_part_of_the_list() -> None:
    links = [Link("https://evil.com/team?page=2", "2"), Link("mailto:a@acme.com", "Next")]

    assert find_next_page(links, f"{HOME}/team") is None
