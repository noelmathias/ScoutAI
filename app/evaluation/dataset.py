"""The gold dataset: what a profile of each benchmark company should contain.

An AI model selected the facts on the companies' own websites. It did not use ScoutAI's
extraction, but it knew ScoutAI's results, so the selection was not independent of them. No
person has audited the facts unless ``human_audited`` says so. Anyone can check one: open
``source_url`` and search for ``quote``.

Only facts with the status *verified* are scored. It means that the quotation was found on
the official page and contains the fact, and not that a person has confirmed it. The other
two kinds make the limits of the dataset visible:

* A *pending* fact is an open question. A prediction that matches one is neither right
  nor wrong, so it is not scored.
* An *unavailable* entry says that something was looked for, but not found on the pages
  checked. Predicting it anyway counts as a mistake; leaving it out is correct.

The dataset is a selection. Recall against it says how much of this selection was found,
not how much of everything that the websites say.
"""

import json
from collections import Counter
from collections.abc import Iterable
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self, TypeVar

from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    HttpUrl,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from app.config import PROJECT_ROOT
from app.evaluation.normalize import email_key, is_on_site, profile_key, text_key
from app.schemas import LinkedInProfileUrl, StrictModel

EVALUATION_DIR = PROJECT_ROOT / "evaluation"

M = TypeVar("M", bound=BaseModel)


class BenchmarkError(Exception):
    """An input of the evaluation cannot be used. The message says why."""


class FactCategory(StrEnum):
    """The kinds of facts. Each is a field with scores of its own.

    The parts of a leader are separate facts, so that a wrong title is not hidden by the
    right name.
    """

    OVERVIEW = "company_overview"
    AUDIENCE = "target_audience"
    EMAIL = "contact_email"
    LEADER = "leader_name"
    TITLE = "leader_title"
    LINKEDIN = "linkedin_profile"


ABOUT_A_PERSON = (FactCategory.TITLE, FactCategory.LINKEDIN)


class VerificationStatus(StrEnum):
    VERIFIED = "verified"  # Quoted from the official page. The only kind that is scored.
    PENDING = "pending"  # A source or a decision is missing.
    UNAVAILABLE = "unavailable"  # Not found on the pages checked.


Words = Annotated[str, StringConstraints(min_length=1, max_length=2_000)]
Domain = Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")]


class GoldFact(StrictModel):
    """One expected fact, and where the company itself says so."""

    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
    company_domain: Domain
    category: FactCategory
    person: Words | None = Field(default=None, description="Whose title or profile it is.")
    value: Words | None = Field(description="Expected value; null if it is unavailable.")
    aliases: list[Words] = Field(
        default_factory=list,
        description="Other wordings that were approved one by one. For the overview: the "
        "phrases that express the claim; ' ... ' stands for other words of the sentence.",
    )
    source_url: HttpUrl | None = None
    quote: Words | None = Field(default=None, description="Exact words of the source.")
    status: VerificationStatus
    notes: Words = Field(description="What was checked, or what is missing.")

    @property
    def is_verified(self) -> bool:
        return self.status is VerificationStatus.VERIFIED

    @property
    def accepted(self) -> list[str]:
        """The value and all approved wordings."""
        return [self.value, *self.aliases] if self.value else []

    @model_validator(mode="after")
    def _is_complete(self) -> Self:
        if self.status is VerificationStatus.UNAVAILABLE:
            if self.value or self.aliases or self.quote:
                raise ValueError("an unavailable fact has no value, aliases or quotation")
        elif not self.value:
            raise ValueError("a value is required")
        if self.is_verified and not (self.source_url and self.quote):
            raise ValueError("a verified fact needs a source and a quotation")
        if (self.category in ABOUT_A_PERSON) != bool(self.person):
            raise ValueError("titles and LinkedIn profiles need a person, other facts have none")
        if self.source_url and not is_on_site(str(self.source_url), self.company_domain):
            raise ValueError("the source is not on the company's own website")
        return self

    @model_validator(mode="after")
    def _value_has_the_right_form(self) -> Self:
        if self.category is FactCategory.OVERVIEW and self.value and not self.aliases:
            raise ValueError("an overview claim needs the phrases that express it")
        exact = {FactCategory.EMAIL: EmailStr, FactCategory.LINKEDIN: LinkedInProfileUrl}
        if self.value and self.category in exact:
            if self.aliases:
                raise ValueError("an address has no aliases")
            TypeAdapter(exact[self.category]).validate_python(self.value)
        return self


class GoldCompany(StrictModel):
    domain: Domain
    name: Words
    pages_checked: list[HttpUrl] = Field(
        min_length=1, description="Where facts were looked for. What is elsewhere is missing."
    )

    @property
    def names(self) -> tuple[str, str]:
        """Words that only say which company is meant."""
        return self.name, self.domain.split(".")[0]


class GoldDataset(StrictModel):
    """All companies and facts, with the rules by which they were chosen."""

    schema_version: Literal[1]
    version: Words
    captured_on: date = Field(description="When the websites were read.")
    scope: Words = Field(description="What the scores do and do not say.")
    method: Words = Field(description="How and by whom the facts were selected and checked.")
    human_audited: bool = Field(description="A person has checked the facts independently.")
    selection_rules: dict[FactCategory, Words]
    companies: list[GoldCompany] = Field(min_length=1)
    facts: list[GoldFact]

    def facts_of(self, domain: str) -> list[GoldFact]:
        return [fact for fact in self.facts if fact.company_domain == domain]

    def count(self, status: VerificationStatus) -> int:
        return sum(fact.status is status for fact in self.facts)

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        domains = [company.domain for company in self.companies]
        if repeated := _repeated(domains):
            raise ValueError(f"companies are listed twice: {', '.join(repeated)}")
        if repeated := _repeated(fact.id for fact in self.facts):
            raise ValueError(f"fact IDs are used twice: {', '.join(repeated)}")
        if unknown := {fact.company_domain for fact in self.facts} - set(domains):
            raise ValueError(f"facts about unlisted companies: {', '.join(sorted(unknown))}")
        for domain in domains:
            _check_company(self.facts_of(domain))
        return self


def _check_company(facts: list[GoldFact]) -> None:
    """Every person must be known, and no wording may stand for two facts."""
    leaders = {fact.value for fact in facts if fact.category is FactCategory.LEADER}
    for fact in facts:
        if fact.person and fact.person not in leaders:
            raise ValueError(f"{fact.id}: there is no {FactCategory.LEADER} fact for this person")
    keys = [
        (fact.category, fact.person or "", key)
        for fact in facts
        for key in {comparison_key(fact.category, wording) for wording in fact.accepted}
    ]
    if repeated := _repeated(keys):
        wordings = ", ".join(f"{category} {key!r}" for category, _, key in repeated)
        raise ValueError(f"wordings are accepted for two facts: {wordings}")


def comparison_key(category: FactCategory, value: str) -> str:
    """Return the form in which values of a category are compared."""
    if category is FactCategory.EMAIL:
        return email_key(value)
    if category is FactCategory.LINKEDIN:
        return profile_key(value)
    return text_key(value)


def load_dataset(path: Path) -> GoldDataset:
    """Read and check the gold dataset.

    Raises:
        BenchmarkError: If the file cannot be read, or breaks a rule.
    """
    return parse_model(GoldDataset, read_json(path), path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BenchmarkError(f"{path.name} cannot be read: {exc.strerror}") from exc
    except ValueError as exc:
        raise BenchmarkError(f"{path.name} is not valid JSON: {exc}") from exc


def parse_model(model: type[M], data: Any, path: Path) -> M:
    """Validate data from a file, and name the place of the first problems."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        problems = [
            f"  {'.'.join(map(str, error['loc'])) or 'file'}: {error['msg']}"
            for error in exc.errors()[:5]
        ]
        more = f"\n  and {exc.error_count() - 5} more" if exc.error_count() > 5 else ""
        raise BenchmarkError(
            f"{path.name} is not valid:\n" + "\n".join(problems) + more
        ) from exc


T = TypeVar("T")


def _repeated(items: Iterable[T]) -> list[T]:
    return [item for item, count in Counter(items).items() if count > 1]
