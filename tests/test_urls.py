"""Tests for URL normalisation, crawl scope and relevance scoring."""

import re

import pytest

from app.urls import (
    Relevance,
    brand_name,
    brand_pattern,
    homepage_url,
    is_audience_page,
    is_industry_page,
    is_excluded,
    is_in_scope,
    normalize_url,
    page_key,
    score_hint,
    score_link,
    site_domain,
)


def score(path: str, text: str = "", host: str = "acme.com") -> int:
    url = normalize_url(f"https://{host}{path}")
    assert url is not None
    relevance = score_link(url, text, "acme.com")
    return relevance.score if relevance else 0


def category(path: str, text: str = "", host: str = "acme.com") -> str | None:
    relevance = score_link(f"https://{host}{path}", text, "acme.com")
    return relevance.category if relevance else None


@pytest.mark.parametrize(
    ("domain", "expected"),
    [
        ("acme.com", "https://acme.com/"),
        (" WWW.Acme.com ", "https://www.acme.com/"),
        ("https://acme.com/pricing?a=1#x", "https://acme.com/"),
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000/"),
    ],
)
def test_homepage_url(domain: str, expected: str) -> None:
    assert homepage_url(domain) == expected


@pytest.mark.parametrize("domain", ["", "acme", "not a domain", "ftp://acme.com", "https://"])
def test_invalid_domain_is_rejected(domain: str) -> None:
    with pytest.raises(ValueError, match="not a valid domain"):
        homepage_url(domain)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://acme.com", "https://acme.com/"),
        ("HTTPS://ACME.com/About", "https://acme.com/About"),
        ("https://acme.com:443/about/", "https://acme.com/about"),
        ("https://acme.com//a//b/../c", "https://acme.com/a/c"),
        ("https://acme.com/about#team", "https://acme.com/about"),
        ("https://user:secret@acme.com/about", "https://acme.com/about"),
        ("https://acme.com/a?utm_source=x&gclid=1&fbclid=2&msclkid=3&ref=nav", "https://acme.com/a"),
        ("https://acme.com/a?z=1&UTM_Medium=x&b=2", "https://acme.com/a?b=2&z=1"),
        ("https://acme.com/a?q=", "https://acme.com/a?q="),
    ],
)
def test_normalize_url(url: str, expected: str) -> None:
    assert normalize_url(url) == expected
    assert normalize_url(expected) == expected  # Normalising again changes nothing.


def test_relative_url_is_resolved_against_its_page() -> None:
    assert normalize_url("../team", "https://acme.com/company/about") == "https://acme.com/team"


@pytest.mark.parametrize(
    "url",
    [
        "mailto:sales@acme.com",
        "tel:+123",
        "javascript:void(0)",
        "/about",
        "https://acme.com/brochure.PDF",
        "https://acme.com/logo.svg?v=2",
        "https://[broken",
    ],
)
def test_links_that_are_not_pages_are_ignored(url: str) -> None:
    assert normalize_url(url) is None


@pytest.mark.parametrize(
    "url",
    [
        "http://acme.com/about",
        "https://www.acme.com/about",
        "https://acme.com/de/about",
        "https://acme.com/en-us/about",
        "https://acme.com/About",
    ],
)
def test_equivalent_urls_share_a_page_key(url: str) -> None:
    assert page_key(url) == page_key("https://acme.com/about")


@pytest.mark.parametrize(
    "url",
    [
        "https://acme.com/about?page=2",
        "https://acme.com/about/team",
        "https://docs.acme.com/about",
        "https://acme.com/design/about",
    ],
)
def test_different_pages_have_different_keys(url: str) -> None:
    assert page_key(url) != page_key("https://acme.com/about")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://acme.com/", True),
        ("https://www.acme.com/about", True),
        ("https://eu.careers.acme.com/", True),
        ("https://notacme.com/", False),
        ("https://acme.com.evil.com/", False),
        ("https://evil.com/acme.com", False),
        ("https://com/", False),
    ],
)
def test_scope_is_the_domain_and_its_subdomains(url: str, expected: bool) -> None:
    assert is_in_scope(url, site_domain("https://www.acme.com/")) is expected


@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        ("/about-us", "", "about"),
        ("/company", "", "about"),
        ("/company/about-acme", "", "about"),
        ("/our-team", "", "team"),
        ("/company/leadership.html", "", "team"),
        ("/contact", "", "contact"),
        ("/product", "", "product"),
        ("/pricing", "", "pricing"),
        ("/p/123", "Meet the team", "team"),
        ("/company/press-media", "Press and Media", "press"),
        ("/company/careers", "", "careers"),
        ("/company/history", "", "about"),
    ],
)
def test_useful_pages_are_recognised(path: str, text: str, expected: str) -> None:
    assert category(path, text) == expected


def test_priority_pages_outrank_secondary_ones() -> None:
    secondary = max(score("/customers"), score("/press"), score("/careers"))

    for path in ("/about", "/company", "/team", "/leadership", "/contact", "/product", "/pricing"):
        assert score(path) > secondary


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ("/about", "/company/info/about"),
        ("/about", "/leadership-principles"),
        ("/pricing", "/pricing?plan=pro"),
        ("/en/about", "/de/about"),
        ("/product", "/product/widgets"),
    ],
)
def test_more_specific_pages_score_higher(better: str, worse: str) -> None:
    assert score(better) > score(worse) > 0


def test_company_name_does_not_make_a_match_partial() -> None:
    assert score("/about-acme") == score("/about") > score("/about-pottery")


def test_main_site_outranks_subdomain() -> None:
    assert score("/about") == score("/about", host="www.acme.com")
    assert score("/about") > score("/about", host="eu.acme.com") > 0


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("/login", "Contact"),
        ("/signup", "Pricing"),
        ("/sign-in", "Team"),
        ("/pricing/checkout", ""),
        ("/dashboard/support/new", "Contact us"),
        ("/privacy", "Privacy"),
        ("/legal/terms", ""),
        ("/company/legal/privacy-policy", ""),
        ("/blog", "Blog"),
        ("/blog/category/product", ""),
        ("/blog/pricing-strategies-that-work", ""),
        ("/2024/05/about-our-launch", ""),
        ("/docs/features", ""),
        ("/", "Home"),
        ("/something-else", "Something else"),
        # Found on real sites: words that look relevant but are not.
        ("/partner-api-management", "Partner API Management"),
        ("/stories/finserv-company", "Read story"),
        ("/contact-center", "Contact center AI"),
        ("/x", "Learn more about how the best team in the world works"),
    ],
)
def test_irrelevant_pages_are_not_worth_a_visit(path: str, text: str) -> None:
    assert score(path, text) == 0


@pytest.mark.parametrize("host", ["app.acme.com", "eu.dashboard.acme.com", "status.acme.com"])
def test_application_subdomains_are_excluded(host: str) -> None:
    assert score("/about", host=host) == 0


def test_low_value_sections_are_used_when_they_look_useful() -> None:
    assert 0 < score("/blog/our-team") < score("/careers")
    assert category("/support", "Contact", host="docs.acme.com") == "contact"


@pytest.mark.parametrize(
    ("domain", "name"),
    [
        ("acme.com", "acme"),
        ("docs.acme.com", "acme"),
        ("acme.co.uk", "acme"),
        ("shop.acme.com.au", "acme"),
        ("acme.ai", "acme"),
        ("co.uk", "co"),
        ("localhost", "localhost"),
    ],
)
def test_brand_name_comes_from_the_domain(domain: str, name: str) -> None:
    assert brand_name(domain) == name


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Eleven Labs", True),
        ("ElevenLabs' voices", True),
        ("eleven-labs", True),
        ("elevenlabsx", False),
        ("Eleven big labs", False),
    ],
)
def test_brand_pattern_allows_other_spellings(text: str, found: bool) -> None:
    pattern = re.compile(brand_pattern("eleven-labs.io"), re.IGNORECASE)

    assert bool(pattern.search(text)) is found


@pytest.mark.parametrize(
    ("path", "text", "category"),
    [
        ("/blog/why-our-founders-left-google", "", "team"),
        ("/blog/123", "Acme raises a $20M Series A", "team"),
        ("/x", "A letter from our CEO", "team"),
        ("/imprint", "", "contact"),
        ("/blog/meet-jane-doe", "Meet Jane Doe, our new SVP of Engineering", "team"),
        ("/x", "Industries", "customers"),
        ("/solutions/developers", "Developers", "customers"),
        ("/blog", " Blog ", "news index"),
    ],
)
def test_words_of_a_link_hint_at_its_content(path: str, text: str, category: str) -> None:
    hint = score_hint(f"https://acme.com{path}", text, "acme.com")

    assert isinstance(hint, Relevance)
    assert hint.category == category
    assert hint.is_hint


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("/blog", ""),
        ("/blog/1", "How to write a blog"),
        ("/privacy", "Privacy"),
        ("/blog/release-2", "What is new in 2.0"),
        ("/docs/proceedings", "Efficient foundation models"),
        ("/login", "Login for founders"),
        ("/de/blog/founders", "Unsere Founders"),
    ],
)
def test_links_without_a_hint_are_not_visited(path: str, text: str) -> None:
    assert score_hint(f"https://acme.com{path}", text, "acme.com") is None


@pytest.mark.parametrize(
    ("url", "excluded"),
    [
        ("https://acme.com/blog/founders", False),
        ("https://blog.acme.com/founders", False),
        ("https://acme.com/en-us/about", False),
        ("https://acme.com/signup", True),
        ("https://app.acme.com/founders", True),
        ("https://acme.com/fr/about", True),
    ],
)
def test_some_pages_are_excluded_whoever_links_to_them(url: str, excluded: bool) -> None:
    assert is_excluded(url, "acme.com") is excluded


@pytest.mark.parametrize(
    "path",
    [
        "/solutions/startups",
        "/solutions/insurance-agents",
        "/industries/healthcare",
        "/for/marketplaces",
        "/for-real-estate-agents",
        "/en-us/solutions/agencies/",
        # The address does not tell features from customers. What the page says does.
        "/solutions/ai-agents",
        "/solutions/fraud-detection",
    ],
)
def test_pages_for_one_group_of_customers_are_recognised(path: str) -> None:
    assert is_audience_page(f"https://acme.com{path}", "acme.com")
    assert is_audience_page(f"https://www.acme.com{path}", "acme.com")


@pytest.mark.parametrize(
    "url",
    [
        "https://acme.com/",
        "https://acme.com/solutions",
        "https://acme.com/pricing",
        "https://acme.com/about/for-investors",
        "https://acme.com/blog/solutions/startups",
        "https://acme.com/solutions/startups/jane-doe",
        "https://acme.com/formats",
        "https://acme.com/forum",
        "https://acme.com/solutions/switch-from-globex",
        "https://acme.com/solutions/globex-alternative",
        "https://acme.com/solutions/acme-vs-globex",
        "https://acme.com/solutions/partners",
        "https://acme.com/solutions/global-alliances",
        "https://acme.com/for-affiliates",
        "https://acme.com/solutions/startups?page=2",
        "https://docs.acme.com/solutions/startups",
        "https://globex.com/solutions/startups",
    ],
)
def test_other_pages_are_not_taken_for_those_of_a_group(url: str) -> None:
    assert not is_audience_page(url, "acme.com")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/industries/fashion", True),
        ("/en/industry/retail", True),
        ("/solutions/fashion", False),
        ("/industries", False),
        ("/", False),
    ],
)
def test_website_can_call_a_subject_an_industry(path: str, expected: bool) -> None:
    assert is_industry_page(f"https://acme.com{path}") is expected
