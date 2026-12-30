"""Tests for deciding whose an email address is."""

import pytest

from app.contacts import is_own_address, is_similar_domain, judge_address
from app.schemas import ContactDomain, EmailMention

CONTACT_PAGE = "https://acme.com/contact-us"


def mention(
    email: str, context: str = "Contact us: {}", url: str = CONTACT_PAGE, linked: bool = False
) -> EmailMention:
    return EmailMention(
        email=email, source_url=url, context=context.format(email), is_domain_linked=linked
    )


@pytest.mark.parametrize(
    ("email", "own", "similar"),
    [
        ("info@acme.com", True, True),
        ("info@mail.eu.acme.com", True, True),
        ("info@ACME.com", True, True),
        ("info@fake-acme.com", False, True),
        ("info@acme-login.com", False, True),
        ("info@evilacme.com", False, True),
        ("info@acmehq.com", False, True),
        ("info@acme.de", False, True),
        ("info@acme.com.evil.org", False, True),
        ("info@a-c-m-e.com", False, True),
        ("info@umbrella.com", False, False),
    ],
)
def test_similar_domains_are_not_the_companys(email: str, own: bool, similar: bool) -> None:
    assert is_own_address(email, "acme.com") is own
    assert is_similar_domain(email, "acme.com") is similar


@pytest.mark.parametrize(
    ("website", "email", "expected"),
    [
        ("gitlab.com", "info@gitlab.com", True),
        ("gitlab.com", "info@eu.mail.gitlab.com", True),
        ("about.gitlab.com", "info@gitlab.com", True),
        ("about.gitlab.com", "info@about.gitlab.com", True),
        ("about.gitlab.com", "info@mail.gitlab.com", True),
        ("about.gitlab.com", "info@evilgitlab.com", False),
        ("about.gitlab.com", "info@gitlab.com.evil.io", False),
        ("postman.com", "info@evilpostman.com", False),
        ("postman.com", "info@fake-postman.com", False),
        ("shop.acme.co.uk", "info@acme.co.uk", True),
        ("acme.co.uk", "info@other.co.uk", False),
        ("acme.ne.jp", "info@other.ne.jp", False),
        # Anyone can have a website at these domains.
        ("acme.github.io", "info@acme.github.io", True),
        ("acme.github.io", "info@other.github.io", False),
        ("acme.vercel.app", "info@vercel.app", False),
        ("localhost", "info@localhost.com", False),
    ],
)
def test_company_owns_its_registered_domain(website: str, email: str, expected: bool) -> None:
    assert is_own_address(email, website) is expected


@pytest.mark.parametrize(
    ("email", "path", "linked", "expected"),
    [
        ("info@acme.com", "/", False, ContactDomain.COMPANY),
        ("info@acme-help.com", "/contact", False, None),
        ("info@acme-help.com", "/contact", True, ContactDomain.SIMILAR),
        ("acme@agency.com", "/press", False, ContactDomain.THIRD_PARTY),
        ("acme@agency.com", "/", False, None),
        ("jane@umbrella.com", "/press/acme-and-umbrella", False, None),  # A joint release.
        ("jane@umbrella.com", "/press-releases/umbrella", True, None),
    ],
)
def test_same_rules_hold_for_a_website_on_a_subdomain(
    email: str, path: str, linked: bool, expected: ContactDomain | None
) -> None:
    found = mention(email, "Media contact: {}", f"https://about.acme.com{path}", linked)

    assert judge_address([found], "about.acme.com") is expected


def test_name_of_a_company_on_a_shared_host_is_recognised() -> None:
    assert is_similar_domain("info@acme-login.com", "acme.github.io")
    assert not is_similar_domain("info@github.com", "acme.github.io")


def test_short_names_are_only_similar_if_equal() -> None:
    assert is_similar_domain("info@sap.de", "sap.com")
    assert not is_similar_domain("info@sapphire.com", "sap.com")


def test_own_address_is_accepted_wherever_it_is() -> None:
    warning = "Beware of fakes. We only write from {}"

    found = judge_address(
        [mention("a@mail.acme.com", warning, "https://acme.com/blog/x")], "acme.com"
    )

    assert found is ContactDomain.COMPANY


@pytest.mark.parametrize("email", ["info@fake-acme.com", "info@acmehq.com", "info@acme.de"])
def test_similar_domain_must_be_linked_on_an_official_page(email: str) -> None:
    home = "https://acme.com/"

    assert judge_address([mention(email)], "acme.com") is None
    assert judge_address([mention(email, url=home, linked=True)], "acme.com") is None
    assert judge_address([mention(email, linked=True)], "acme.com") is ContactDomain.SIMILAR


@pytest.mark.parametrize(
    ("context", "path", "expected"),
    [
        ("Press inquiries: {}", "/press", True),
        ("Media contact: {}", "/company/press-media", True),
        ("Write to {}", "/contact", True),
        ("For questions, e-mail {}", "/support", True),
        ("Press inquiries: {}", "/", False),  # Not an official contact page.
        ("Press inquiries: {}", "/blog/launch", False),
        ("Media contact: {}", "/press/acme-and-umbrella", False),  # Maybe the partner's.
        ("Media contact: {}", "/press-releases/2026", False),
        ("Media contact: {}", "/blog/contact-center-trends", False),
        ("Media contact: {}", "/blog/how-we-do-support", False),
        ("Media contact: {}", "/en/press-kit", True),
        ("Media contact: {}", "/about/contact.html", True),
        ("Jane Doe {}", "/contact", False),  # Nothing says that it is a contact.
        ("Our customer Phoenix: contact {}", "/contact", False),
        ("Contact the data protection authority at {}", "/legal-notice", False),
        ("Mails from {} are phishing. Contact us if you get one.", "/support", False),
        ("We never write from {}", "/contact", False),
    ],
)
def test_third_party_must_be_offered_as_a_contact(
    context: str, path: str, expected: bool
) -> None:
    found = judge_address(
        [mention("acme@agency.com", context, f"https://acme.com{path}")], "acme.com"
    )

    assert found is (ContactDomain.THIRD_PARTY if expected else None)


def test_one_warning_outweighs_an_official_mention() -> None:
    email = "info@acme-help.com"
    warning = mention(email, "Do not answer {}", "https://acme.com/blog/scams")

    assert judge_address([mention(email, linked=True), warning], "acme.com") is None


def test_words_of_the_address_itself_do_not_count() -> None:
    page = "https://acme.com/press"

    assert judge_address([mention("press@agency.com", "{}", page)], "acme.com") is None
    assert judge_address([mention("report@agency.com", "Press: {}", page)], "acme.com")


def test_unknown_address_is_not_accepted() -> None:
    assert judge_address([], "acme.com") is None
