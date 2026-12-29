"""Tests for deciding when two spellings are the same."""

import pytest

from app.evaluation.normalize import email_key, is_on_site, profile_key, text_key, url_key


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Developers", "developers"),
        ("  QA \n engineers ", "QA engineers"),
        ("Small businesses.", "Small businesses"),
        ("Acme’s “best” users", "Acme's \"best\" users"),
        ("e‑commerce", "e-commerce"),  # A non-breaking hyphen.
        ("Ｄｅｖｅｌｏｐｅｒｓ", "Developers"),
        ("API\u00a0teams", "API teams"),
    ],
)
def test_case_white_space_and_typography_do_not_matter(one: str, other: str) -> None:
    assert text_key(one) == text_key(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Vice President", "President"),
        ("CEO", "CTO"),
        ("CEO", "Chief Executive Officer"),  # Needs an approved alias.
        ("Jon Smith", "John Smith"),
        ("Developer", "Developers"),
        ("José", "Jose"),
        ("C++ developers", "C developers"),
        ("", "Developers"),
    ],
)
def test_similar_texts_are_not_the_same(one: str, other: str) -> None:
    assert text_key(one) != text_key(other)


def test_email_addresses_are_compared_without_case() -> None:
    assert email_key(" Sales@Acme.com ") == email_key("sales@acme.com")
    assert email_key("sales@acme.com") != email_key("sale@acme.com")


@pytest.mark.parametrize(
    "url",
    [
        "https://acme.com/about",
        "http://acme.com/about",
        "https://www.acme.com/about/",
        "https://ACME.com//about#team",
        "https://acme.com/about?utm_source=news&gclid=1",
        " https://acme.com/about ",
    ],
)
def test_addresses_of_the_same_page_have_the_same_key(url: str) -> None:
    assert url_key(url) == "acme.com/about"


@pytest.mark.parametrize(
    "url",
    [
        "https://acme.com/",
        "https://blog.acme.com/about",
        "https://acme.com/About",
        "https://acme.com/about/team",
        "https://acme.com/about?page=2",
        "https://acme.org/about",
    ],
)
def test_other_pages_have_other_keys(url: str) -> None:
    assert url_key(url) != "acme.com/about"


def test_order_of_query_parameters_does_not_matter() -> None:
    assert url_key("https://acme.com/?b=2&a=1") == url_key("https://acme.com/?a=1&b=2")


@pytest.mark.parametrize(
    "url",
    [
        "https://www.linkedin.com/in/janedoe",
        "http://linkedin.com/in/JaneDoe/",
        "https://in.linkedin.com/in/janedoe",
        "https://www.linkedin.com/in/janedoe/en?trk=public",
    ],
)
def test_addresses_of_the_same_profile_have_the_same_key(url: str) -> None:
    assert profile_key(url) == "linkedin.com/in/janedoe"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.linkedin.com/in/janedoe2",
        "https://www.linkedin.com/company/janedoe",
        "https://notlinkedin.com/in/janedoe",
        "https://linkedin.com.example.org/in/janedoe",
    ],
)
def test_other_addresses_are_not_the_same_profile(url: str) -> None:
    assert profile_key(url) != "linkedin.com/in/janedoe"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://acme.com/about", True),
        ("https://www.acme.com/", True),
        ("https://docs.acme.com/", True),
        ("https://notacme.com/", False),
        ("https://acme.com.example.org/", False),
        ("https://example.org/acme.com", False),
        ("https://acme.com@example.org/", False),
        ("ftp://acme.com/", False),
        ("mailto:sales@acme.com", False),
        ("not a url", False),
    ],
)
def test_only_the_own_domain_and_its_subdomains_are_the_own_site(url: str, expected: bool) -> None:
    assert is_on_site(url, "acme.com") is expected
