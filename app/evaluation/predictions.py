"""Reading what the extraction has written.

The profiles are read through the output schema, and are never changed.
"""

from collections.abc import Collection
from pathlib import Path

from pydantic import BaseModel, HttpUrl, NonNegativeInt

from app.evaluation.dataset import BenchmarkError, parse_model, read_json
from app.evaluation.normalize import url_key
from app.schemas import (
    AudienceSegment,
    CompanyOverview,
    CompanyProfile,
    ContactPoint,
    Fact,
    TeamMember,
)


def load_profiles(path: Path) -> dict[str, CompanyProfile]:
    """Read ``output.json`` and return its profiles by company domain.

    Raises:
        BenchmarkError: If the file cannot be read, does not match the output schema, or
            has two profiles of a company.
    """
    data = read_json(path)
    if not isinstance(data, list):
        raise BenchmarkError(f"{path.name} is not valid: expected a list of profiles")
    profiles: dict[str, CompanyProfile] = {}
    for item in data:
        profile = parse_model(CompanyProfile, item, path)
        domain = company_domain(profile)
        if domain in profiles:
            raise BenchmarkError(f"{path.name} has two profiles of {domain}")
        profiles[domain] = profile
    return profiles


class _Claims(BaseModel):
    rejected: NonNegativeInt


class _CompanyMetrics(BaseModel):
    website_url: HttpUrl
    claims: _Claims


class _RunMetrics(BaseModel):
    """The only part of ``metrics.json`` that is needed here. Everything else is ignored."""

    companies: list[_CompanyMetrics]


def load_rejected_claims(path: Path, domains: Collection[str]) -> dict[str, int]:
    """Read from ``metrics.json`` how many claims the extraction itself has rejected.

    Raises:
        BenchmarkError: If the file cannot be used, or is about other companies than the
            profiles. It then belongs to another run.
    """
    metrics = parse_model(_RunMetrics, read_json(path), path)
    rejected = {_domain(item.website_url): item.claims.rejected for item in metrics.companies}
    if set(rejected) != set(domains):
        raise BenchmarkError(f"{path.name} is about other companies than the profiles")
    return rejected


def company_domain(profile: CompanyProfile) -> str:
    return _domain(profile.website_url)


def _domain(website_url: HttpUrl) -> str:
    return url_key(str(website_url)).split("/")[0]


def profile_facts(profile: CompanyProfile) -> list[tuple[str, Fact]]:
    """Return all items of a profile with the name of their section."""
    overview = profile.company_overview.data
    return [
        *([("company_overview", overview)] if overview else []),
        *(("target_audience", item) for item in profile.target_audience.data),
        *(("contact_points", item) for item in profile.contact_points.data),
        *(("leadership", item) for item in profile.leadership.data),
    ]


def fact_label(fact: Fact) -> str:
    match fact:
        case CompanyOverview():
            return fact.summary
        case AudienceSegment():
            return fact.segment
        case ContactPoint():
            return fact.email
        case TeamMember():
            return f"{fact.name}, {fact.role}" if fact.role else fact.name
