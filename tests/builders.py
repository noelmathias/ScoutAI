"""Builders for the documents and answers that several test modules need."""

from typing import Any

from app.schemas import (
    CompanyDocument,
    ContentStats,
    CrawlMetadata,
    EmailMention,
    ExtractedClaims,
    NavigationLog,
    PageDocument,
    ProfileMention,
    SearchResult,
)

HOME = "https://acme.com/"


def make_page(text: str, url: str = HOME, **fields: Any) -> PageDocument:
    """Return a page. ``emails`` and ``profiles`` map addresses to their contexts."""
    emails = fields.pop("emails", {})
    profiles = fields.pop("profiles", {})
    defaults: dict[str, Any] = {
        "canonical_url": None,
        "title": "",
        "description": "",
        "language": "en",
        "relevance": 100,
        "method": "trafilatura",
        "quality": "good",
        "warnings": [],
    }
    return PageDocument(
        source_url=url,
        text=text,
        emails=[EmailMention(email=e, source_url=url, context=c) for e, c in emails.items()],
        linkedin_profiles=[
            ProfileMention(url=u, source_url=url, context=c) for u, c in profiles.items()
        ],
        stats=ContentStats(
            html_chars=len(text),
            cleaned_chars=len(text),
            text_chars=len(text),
            estimated_tokens=len(text) // 4,
        ),
        **(defaults | fields),
    )


def make_company(
    *pages: PageDocument,
    url: str = HOME,
    failed_urls: tuple[str, ...] = (),
    failed_optional_urls: tuple[str, ...] = (),
) -> CompanyDocument:
    loaded = [page.source_url for page in pages]
    status = "failed" if not loaded else "partial" if failed_urls else "completed"
    return CompanyDocument(
        website_url=url,
        crawl_metadata=CrawlMetadata(
            processing_status=status,
            pages_visited=[*loaded, *failed_urls, *failed_optional_urls],
            successful_pages=loaded,
            optional_pages=[
                *(page.source_url for page in pages if page.for_audience),
                *failed_optional_urls,
            ],
        ),
        pages=list(pages),
        emails=[m for page in pages if not page.is_extra for m in page.emails],
        linkedin_profiles=[mention for page in pages for mention in page.linkedin_profiles],
        stats=ContentStats(
            html_chars=0,
            cleaned_chars=0,
            text_chars=0,
            estimated_tokens=sum(page.stats.estimated_tokens for page in pages),
        ),
    )


def make_navigation(*titles_and_urls: tuple[str, str], searches: int = 1) -> NavigationLog:
    """Return the log of a crawl whose searches had these LinkedIn results."""
    action = {
        "step": 1,
        "tool": "search_google",
        "target": "q",
        "reason": "r",
        "outcome": "results",
        "new_links": 0,
        "found": [],
        "missing": [],
    }
    return NavigationLog(
        stop_reason="nothing_left",
        missing=[],
        actions=[action] * searches,
        search_results=[
            SearchResult(
                title=title, url=url, snippet="", source_type="linkedin_profile", query="q"
            )
            for title, url in titles_and_urls
        ],
    )


ABOUT_TEXT = """\
# About Acme

Acme is a scheduling platform for dental clinics. Acme helps clinics fill empty appointments.

## Leadership

#### Jane Doe

CEO & Co-Founder

Jane Doe on LinkedIn (https://www.linkedin.com/in/janedoe)

## Contact

Write to hello@acme.com for any question."""

ABOUT_PAGE = make_page(
    ABOUT_TEXT,
    emails={"hello@acme.com": "Write to hello@acme.com for any question."},
    profiles={"https://www.linkedin.com/in/janedoe": "Jane Doe CEO & Co-Founder"},
)


def make_claims(**sections: Any) -> ExtractedClaims:
    """Return an answer that is correct for ``ABOUT_PAGE``, with some sections replaced."""
    return ExtractedClaims.model_validate(answer(**sections))


def answer(**sections: Any) -> dict[str, Any]:
    correct: dict[str, Any] = {
        "company_overview": [
            {
                "source_id": "S1",
                "quote": "Acme is a scheduling platform for dental clinics.",
                "sentence": "Acme is a scheduling platform for dental clinics.",
            },
            {
                "source_id": "S1",
                "quote": "Acme helps clinics fill empty appointments.",
                "sentence": "It helps clinics fill empty appointments.",
            },
        ],
        "target_audience": [
            {
                "source_id": "S1",
                "quote": "a scheduling platform for dental clinics",
                "segment": "dental clinics",
            }
        ],
        "contact_points": [
            {
                "source_id": "S1",
                "quote": "Write to hello@acme.com for any question.",
                "email": "hello@acme.com",
            }
        ],
        "leadership": [
            {
                "source_id": "S1",
                "quote": "Jane Doe CEO & Co-Founder",
                "name": "Jane Doe",
                "role": "CEO & Co-Founder",
                "linkedin_url": "https://www.linkedin.com/in/janedoe",
            }
        ],
    }
    return correct | sections
