"""A small benchmark about an invented company, for the tests of the evaluation.

``make_profile()`` returns a perfect profile: it has all verified facts, and nothing else.
Every test spoils one thing, and looks at what changes.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from app.evaluation.dataset import GoldDataset
from app.evaluation.sources import CapturedPage, Sources
from app.schemas import CompanyProfile

DOMAIN = "acme.com"
HOME = "https://acme.com/"
TEAM = "https://acme.com/team"
PRESS = "https://acme.com/press"
JANE = "https://www.linkedin.com/in/janedoe"

SUMMARY = "Acme is a scheduling platform for clinics. It books appointments and sends reminders."
HOME_QUOTE = "The scheduling platform for clinics that books appointments and sends reminders"
AUDIENCE_QUOTE = "Made for small clinics and hospitals"
PAGES = {
    HOME: (HOME_QUOTE, AUDIENCE_QUOTE, "Write to sales@acme.com"),
    TEAM: ("Jane Doe, CEO", "John Roe, CTO", "Applicants write to jobs@acme.com"),
}
VERIFIED = 12  # Verified facts in the dataset below.


def fact_payload(category: str, value: str | None, **fields: Any) -> dict[str, Any]:
    """Return a gold fact. Unless told otherwise, it is verified and stands on the homepage."""
    words = (category, fields.get("person"), value or "none")
    slug = "-".join("".join(c if c.isalnum() else " " for c in str(w)) for w in words if w)
    return {
        "id": "-".join(slug.lower().split()),
        "company_domain": DOMAIN,
        "category": category,
        "value": value,
        "source_url": HOME,
        "quote": value,
        "status": "verified",
        "notes": "Invented for a test.",
    } | fields


def dataset_payload() -> dict[str, Any]:
    team: dict[str, Any] = {"source_url": TEAM}
    jane, john = team | {"quote": "Jane Doe, CEO"}, team | {"quote": "John Roe, CTO"}
    nothing: dict[str, Any] = {"source_url": None, "quote": None, "status": "unavailable"}
    return {
        "schema_version": 1,
        "version": "test",
        "captured_on": "2026-01-31",
        "scope": "Invented.",
        "method": "Invented.",
        "human_audited": False,
        "selection_rules": {"company_overview": "Invented."},
        "companies": [{"domain": DOMAIN, "name": "Acme", "pages_checked": [HOME, TEAM]}],
        "facts": [
            fact_payload(
                "company_overview",
                "Acme is a scheduling platform",
                aliases=["scheduling platform", "scheduling platform for clinics"],
                quote=HOME_QUOTE,
            ),
            fact_payload(
                "company_overview",
                "Acme books appointments",
                aliases=["books appointments", "book ... appointments"],
                quote=HOME_QUOTE,
            ),
            fact_payload(
                "company_overview",
                "Acme sends reminders",
                aliases=["reminders", "sends reminders"],
                quote=HOME_QUOTE,
            ),
            fact_payload(
                "target_audience",
                "Small clinics",
                aliases=["clinics", "small clinic"],
                quote=AUDIENCE_QUOTE,
            ),
            fact_payload("target_audience", "Hospitals", quote=AUDIENCE_QUOTE),
            fact_payload("target_audience", "Dentists", status="pending"),
            fact_payload("contact_email", "sales@acme.com"),
            fact_payload("contact_email", "jobs@acme.com", **team),
            fact_payload("leader_name", "Jane Doe", **jane),
            fact_payload("leader_name", "John Roe", **john),
            fact_payload(
                "leader_title",
                "CEO",
                person="Jane Doe",
                aliases=["Chief Executive Officer"],
                **jane,
            ),
            fact_payload("leader_title", "CTO", person="John Roe", **john),
            fact_payload("linkedin_profile", JANE, person="Jane Doe", **team | {"quote": "Jane"}),
            fact_payload("linkedin_profile", None, person="John Roe", **nothing),
        ],
    }


def make_dataset(**changes: Any) -> GoldDataset:
    return GoldDataset.model_validate(dataset_payload() | changes)


def cite(quote: str, url: str = HOME) -> list[dict[str, str]]:
    return [{"source_url": url, "quote": quote}]


def person(name: str, role: str | None, linkedin_url: str | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "role": role,
        "linkedin_url": linkedin_url,
        "evidence": cite(f"{name}, {role}" if role else name, TEAM),
    }


def profile_payload(
    *,
    summary: str | None = SUMMARY,
    audience: Sequence[str] = ("small clinics", "Hospitals"),
    emails: Sequence[str] = ("sales@acme.com", "jobs@acme.com"),
    leaders: Sequence[Mapping[str, Any]] = (
        person("Jane Doe", "CEO", JANE),
        person("John Roe", "CTO"),
    ),
    failed: Sequence[str] = (),
    visited: Sequence[str] = (HOME, TEAM),
    domain: str = DOMAIN,
    confidence: float = 0.8,
) -> dict[str, Any]:
    """Return a profile. Sections in ``failed`` are empty, with the status "failed"."""
    pages = {"sales@acme.com": HOME, "jobs@acme.com": TEAM}
    sections: dict[str, Any] = {
        "company_overview": summary and {"summary": summary, "evidence": cite(HOME_QUOTE)},
        "target_audience": [{"segment": s, "evidence": cite(AUDIENCE_QUOTE)} for s in audience],
        "contact_points": [
            {"email": email, "evidence": cite(email, pages.get(email, HOME))} for email in emails
        ],
        "leadership": list(leaders),
    }
    for name, data in sections.items():
        if name in failed:
            empty = None if name == "company_overview" else []
            sections[name] = {"status": "failed", "data": empty, "error": "No answer"}
        else:
            sections[name] = {"status": "found" if data else "not_found", "data": data}
    status = "failed" if len(failed) == len(sections) else "partial" if failed else "completed"
    return {
        "website_url": f"https://{domain}/",
        **sections,
        "confidence_score": confidence,
        "confidence_basis": {"evidence_coverage": 1.0, "validation_pass_rate": 1.0},
        "crawl_metadata": {
            "processing_status": status,
            "pages_visited": list(visited),
            "successful_pages": list(visited),
        },
    }


def make_profile(**changes: Any) -> CompanyProfile:
    return CompanyProfile.model_validate(profile_payload(**changes))


def captured_page(url: str, *quotations: str, **changes: Any) -> CapturedPage:
    """Return what was found on a page: some quotations and, on the team page, a link."""
    fields = {
        "url": url,
        "captured_on": "2026-01-31",
        "looked_for": "a key",
        "quotations": [{"text": text, "place": "text"} for text in quotations],
        "not_found": [],
        "mentions": [],
        "links": [{"text": "Jane", "url": JANE}] if url == TEAM else [],
    }
    return CapturedPage.model_validate(fields | changes)


def make_sources(*others: CapturedPage) -> Sources:
    """Return the captured pages of Acme. ``others`` are added, or replace one of them."""
    return Sources([*(captured_page(url, *texts) for url, texts in PAGES.items()), *others])
