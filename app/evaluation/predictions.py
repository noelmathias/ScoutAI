"""Reading what the extraction has written.

The profiles are read through the output schema, and are never changed.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, HttpUrl

from app.evaluation.dataset import BenchmarkError, parse_model, read_json
from app.evaluation.normalize import url_key
from app.schemas import (
    AudienceSegment,
    CompanyOverview,
    CompanyProfile,
    ConfidenceBasis,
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


def fingerprint(models: Iterable[BaseModel]) -> str:
    """Return the SHA-256 of the models' content. The formatting of files does not matter."""
    data = [model.model_dump(mode="json") for model in models]
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


Count = Annotated[int, Field(strict=True, ge=0)]  # Not "2", 2.0 or false.


class _Claims(BaseModel):
    """Counts of one company, as ``ClaimMetrics`` in ``app/metrics.py`` defines them."""

    claims: Count
    supported: Count
    rejected: Count
    rejected_optional: Count = 0
    quotations_verified: Count
    added_by_program: Count

    def contradiction(self) -> str | None:
        """Say why no run can have these counts, or return None if one can.

        Every claim is either supported or rejected, and has exactly one quotation. The number
        of claims itself has no limit that could be checked here.
        """
        for name in ("supported", "rejected", "quotations_verified"):
            if (count := getattr(self, name)) > self.claims:
                return f"{name} is {count}, but claims is only {self.claims}"
        if self.supported + self.rejected != self.claims:
            return (
                f"supported ({self.supported}) and rejected ({self.rejected}) do not add up to "
                f"claims ({self.claims})"
            )
        if self.rejected_optional > self.rejected:
            return (
                f"rejected_optional is {self.rejected_optional}, but rejected is only "
                f"{self.rejected}"
            )
        return None

    def fit(self, basis: ConfidenceBasis) -> bool:
        """Tell whether the rates that the profile publishes follow from these counts."""
        total = self.claims + self.added_by_program

        def follows(part: int, whole: int, published: float) -> bool:
            rate = (part + self.added_by_program) / whole if whole else 0.0
            return abs(rate - published) <= 0.005 + 1e-9  # Published with two digits.

        judged = total - self.rejected_optional  # Those do not lower the pass rate.
        return follows(self.supported, judged, basis.validation_pass_rate) and follows(
            self.quotations_verified, total, basis.evidence_coverage
        )


class _CompanyMetrics(BaseModel):
    website_url: HttpUrl
    claims: _Claims


class _RunMetrics(BaseModel):
    """The only part of ``metrics.json`` that is needed here. Everything else is ignored."""

    companies: list[_CompanyMetrics]
    predictions: str | None = None  # Fingerprint of the profiles, if somebody has added it.


@dataclass(frozen=True, slots=True)
class RejectedClaims:
    """How many claims the extraction itself has rejected, by company domain."""

    counts: dict[str, int]
    names_predictions: bool  # The file has the profiles' fingerprint. It does not cover counts.


def load_rejected_claims(path: Path, profiles: Mapping[str, CompanyProfile]) -> RejectedClaims:
    """Read the numbers of rejected claims, and refuse those that cannot be right.

    The counts have to be possible, and to fit the rates in the profiles. A fingerprint in the
    file has to be that of the profiles. None of this proves that the counts are authentic: the
    fingerprint does not cover them, and other counts can have the same rates. For a proof, the
    extraction would have to write a fingerprint of its metrics, which it does not do.

    Raises:
        BenchmarkError: If the file cannot be used, has impossible counts, or belongs to
            another run.
    """
    metrics = parse_model(_RunMetrics, read_json(path), path)
    claims = {_domain(item.website_url): item.claims for item in metrics.companies}
    if set(claims) != set(profiles) or len(claims) != len(metrics.companies):
        raise BenchmarkError(f"{path.name} is about other companies than the profiles")
    for domain, item in claims.items():
        if problem := item.contradiction():
            raise BenchmarkError(f"{path.name} has impossible counts for {domain}: {problem}")
    names_predictions = bool(metrics.predictions)  # An empty fingerprint is a missing one.
    if names_predictions and metrics.predictions != fingerprint(profiles.values()):
        raise BenchmarkError(f"{path.name} belongs to other predictions (another fingerprint)")
    for domain, profile in profiles.items():
        if not claims[domain].fit(profile.confidence_basis):
            raise BenchmarkError(
                f"{path.name} belongs to another run: its claims about {domain} do not match "
                "the confidence_basis of the profile"
            )
    return RejectedClaims(
        counts={domain: item.rejected for domain, item in claims.items()},
        names_predictions=names_predictions,
    )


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
