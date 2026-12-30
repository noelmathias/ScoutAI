"""Telling things from customers, what kind of group a segment is, and which are the same.

The rules only read the group's own name, and what decides its kind must be in a quotation.
A name that does not settle the matter gets no kind: "individuals", "early teams" and
"AI agents" are neither an industry, nor a type of company, nor a role.

Something is only refused as a thing if its name leaves no doubt. "Payments" and "consumer
apps" can be industries, so they are not refused. A wrong name is a smaller mistake than a
lost audience.

Two segments are only the same group if nothing in their names sets them apart. Naming a
group twice is a smaller mistake than losing one.
"""

import re
from collections.abc import Iterable

from app.schemas import SegmentKind

# People by what they do.
_ROLES = frozenset(
    "developer engineer coder programmer designer marketer analyst architect administrator admin"
    " scientist researcher manager recruiter accountant lawyer attorney doctor physician nurse"
    " clinician teacher educator journalist writer consultant freelancer founder executive leader"
    " cto ciso cio cfo ceo seller salesperson operator tester maintainer".split()
)
# What makes a team, or professionals, a role.
_FUNCTIONS = frozenset(
    "engineering software platform api data analytics security governance compliance qa testing"
    " product design marketing sales revenue support finance accounting legal hr recruiting it"
    " devops infrastructure operation research procurement ml backend frontend mobile".split()
)
_COMPANY_TYPES = frozenset(
    "startup scaleup enterprise agency smb sme nonprofit corporation isv unicorn".split()
)
# What makes companies a type. An industry in front of them counts more.
_TRAITS = frozenset(
    "small medium midsize midsized midmarket large big growing global saas b2b b2c public"
    " private software technology tech".split()
)
_INDUSTRIES = frozenset(
    "healthcare health medical pharmaceutical biotech finance financial fintech banking insurance"
    " retail ecommerce manufacturing logistics automotive education edtech government energy"
    " telecom telecommunication hospitality travel gaming media legal construction agriculture"
    " aerospace".split()
)
# Organisations that belong to one industry by their name alone.
_INDUSTRY_MEMBERS = frozenset(
    "bank insurer hospital clinic retailer manufacturer school university restaurant hotel"
    " airline".split()
)
_COMPANIES = frozenset("company business organization organisation firm provider".split())
# "Healthcare providers" and "public organisations" are not just any companies of their kind.
_ANY_COMPANY = frozenset("company business firm".split())
_GROUPS_OF_PEOPLE = frozenset("team professional department".split())
_CUSTOMERS = frozenset("customer user client".split())
# "Enterprise customers" are enterprises, but "bank customers" are not banks.
_ARE_CUSTOMERS = frozenset(
    "startup scaleup enterprise smb sme nonprofit corporation company business developer".split()
)

_MEMBERS = frozenset(
    "people user owner buyer member individual family student creative brand merchant shop store"
    " studio institution association foundation charity community college council".split()
)
_DOERS = re.compile(r"(er|or|ist|ian|eur)$")  # "Coder", "creator", "florist", "musician"
_NOT_DOERS = frozenset(
    "computer container controller folder offer processor scanner scheduler trigger".split()
)
_SOFTWARE_AGENT = re.compile(
    r"\b(ai|voice|virtual|autonomous|software|coding|llm|chat)[- ]agents?$", re.IGNORECASE
)

# Never a customer, whatever stands before them: "public APIs", "customer data".
_THINGS = frozenset(
    # Technology
    "api sdk cli endpoint webhook code codebase database data dataset server laptop cluster router"
    " browser sensor connector compiler parser debugger adapter algorithm llm chatbot bot framework"
    " plugin extension token vector error parameter header query"
    # Parts of a product
    " toolkit feature functionality integration dashboard workflow pipeline deployment calculator"
    " tracker template file document report spreadsheet email message notification"
    " conversation call page number order invoice transaction ticket price pricing plan"
    " subscription appointment task scheduling monitoring reporting"
    # Events
    " event hackathon webinar conference meetup"
    # Qualities
    " reliability scalability scale speed performance productivity flexibility efficiency"
    # Weather
    " rain wind weather temperature humidity".split()
)
# Only things without a description: "consumer products" and "machine tools" are industries.
_THINGS_ALONE = frozenset("product app application tool automation".split())
_DEPARTMENTS = frozenset(["product", "data"])  # In the singular, and alone.

_HEADS = _ROLES | _COMPANY_TYPES | _INDUSTRY_MEMBERS | _COMPANIES | _GROUPS_OF_PEOPLE
_CONNECTING = r"(?:who|that|which|whose|with|without|in|at|of|from|for|across|on|to|using)"
# "Developers in banks" are developers, and "teams building APIs" are any teams.
_DESCRIPTION = re.compile(rf"\s{_CONNECTING}\s.*")

# Words that do not set one group apart from another.
_VAGUE = frozenset(
    "a an the and or who that with in at of from for to every each many other various different"
    " leading top best".split()
)
# What the name of the group says already: a startup is new, and an enterprise is large.
_IMPLIED = {
    "startup": frozenset(["new", "young"]),
    "enterprise": frozenset(["large", "big", "global"]),
}
# Words of one family that endings alone do not show.
_FAMILIES = {
    "healthcare": "health",
    "financial": "finance",
    "analyst": "analytic",
    "accountant": "accountancy",  # "Account teams" are something else.
    "accounting": "accountancy",
    "organisation": "organization",
    "consultant": "consult",
    "scientist": "science",
    "administrator": "admin",
    "insurer": "insurance",
}


def classify_segment(segment: str, quotes: Iterable[str]) -> SegmentKind | None:
    """Return the kind of a group, or ``None`` if its name leaves that open.

    ``quotes`` are the group's evidence. "Startups and developers" are of two kinds, so
    they get none.
    """
    parts = [_words(part) for part in re.split(r",|&|/|\band\b|\bor\b", _own_name(segment))]
    parts = [part for part in parts if part]
    if not parts:
        return None
    head = parts[-1][-1]
    quoted = [set(_words(quote)) for quote in quotes]
    kinds = set()
    for part in parts:
        # "API and platform teams" are API teams and platform teams.
        is_complete = part is parts[-1] or part[-1] in _HEADS
        kind, reasons = _kind_of(part if is_complete else [*part, head])
        kinds.add(kind if any(reasons <= words for words in quoted) else None)
    return kinds.pop() if len(kinds) == 1 else None


def _kind_of(words: list[str]) -> tuple[SegmentKind | None, set[str]]:
    """Return the kind of a single group, and the words that decide it."""
    *before, head = words
    described = set(before)
    if head in _ROLES:
        return SegmentKind.ROLE, {head}
    if head in _GROUPS_OF_PEOPLE:
        functions = described & (_FUNCTIONS | _ROLES)
        return (SegmentKind.ROLE, functions) if functions else (None, set())
    if head in _INDUSTRY_MEMBERS or (head in _INDUSTRIES and not before):
        return SegmentKind.INDUSTRY, {head}
    if head in _COMPANIES | _COMPANY_TYPES:
        if industries := described & _INDUSTRIES:
            return SegmentKind.INDUSTRY, industries
        if head in _COMPANY_TYPES:
            return SegmentKind.COMPANY_TYPE, {head}
        if traits := described & _TRAITS:
            return SegmentKind.COMPANY_TYPE, traits
    return None, set()


def is_thing(segment: str) -> bool:
    """Tell whether a name clearly stands for things only, and not for customers.

    "API teams" and "developers and APIs" are not refused.
    """
    words = _DESCRIPTION.sub("", f"{segment.lower()} ").split()
    for index, word in enumerate(words[1:], start=1):
        if word.endswith("ing") and _singular(words[index - 1]) != words[index - 1]:
            words = words[:index]  # "Hobbyists building APIs" are not APIs.
            break
    parts = re.split(r",|&|/|\band\b|\bor\b", " ".join(words))
    names = [name for part in parts if (name := part.split())]
    return bool(names) and all(map(_names_a_thing, names))


def names_people(segment: str) -> bool:
    """Tell whether a name stands for people or organisations by its last word alone.

    "Creative teams", "vibe coders" and "sellers" do. "Marketplaces", "healthcare" and
    "strategic alignment" do not, so something else has to show who they are.
    """
    last = segment.lower().split()[-1]
    head = _singular(last)
    is_doer = head != last and bool(_DOERS.search(head)) and head not in _NOT_DOERS
    return is_doer or head in _HEADS | _CUSTOMERS | _MEMBERS


def is_industry(name: str) -> bool:
    return name.lower() in _INDUSTRIES


def is_software_agent(segment: str) -> bool:
    """Recognise "AI agents" and "voice agents", but not "insurance agents"."""
    return bool(_SOFTWARE_AGENT.search(segment))


def _names_a_thing(name: list[str]) -> bool:
    described = [word for word in name if word not in _VAGUE]
    if len(described) == 1 and described[0] in _DEPARTMENTS:
        return False
    head = _words(name[-1])[-1:]
    is_alone = len(described) == 1
    return not _THINGS.isdisjoint(head) or (is_alone and not _THINGS_ALONE.isdisjoint(head))


def without_praise(segment: str) -> str:
    """Turn "leading enterprises" into "enterprises"."""
    words = segment.split()
    while len(words) > 1 and words[0].lower() in _VAGUE:
        words.pop(0)
    return " ".join(words)


def other_number(word: str) -> str:
    """Return the plural of a singular word, and the other way round."""
    singular = _singular(word.lower())
    return singular if singular != word.lower() else _plural(singular)


def words_of(text: str) -> set[str]:
    """Return the words of a text in the singular, to compare names with."""
    return set(_words(text))


def _own_name(segment: str) -> str:
    """Leave out what only describes the group.

    "Startups building apps" are startups. In "startup engineering teams", the word before
    "engineering" is singular, so it belongs to the name of the teams.
    """
    name = _DESCRIPTION.sub("", f"{segment.lower()} ")
    words = name.split()
    for index, word in enumerate(words[1:], start=1):
        before = words[index - 1]
        is_plural = _singular(before) != before
        if word.endswith("ing") and is_plural and _singular(before) in _HEADS:
            return " ".join(words[:index])
    return name


def tidy_name(segment: str) -> str:
    """Write a group as one: "a new startup" becomes "New startups".

    Only the article and the number are changed, so the page still supports the name.
    """
    name = re.sub(r"^(an?|the|every|each)\s+(?=\S)", "", segment, flags=re.IGNORECASE)
    words = name.split()
    is_one_group = _own_name(name).split() == name.lower().split() and not re.search(
        r",|&|/|\b(and|or)\b", name, re.IGNORECASE
    )
    if words and is_one_group:
        word = words[-1].lower().replace("-", "")
        if word in _HEADS and _singular(word) == word:
            name = " ".join([*words[:-1], _plural(words[-1])])
    return name[:1].upper() + name[1:]


def group_key(segment: str) -> tuple[bool, frozenset[str]]:
    """Return what is equal for two names of the same group.

    "Marketers" and "marketing teams" are the same. "Software companies" and "software teams"
    are not, so the key also tells organisations from people.
    """
    words = [word for word in _words(segment) if word not in _VAGUE] or _words(segment)
    companies = _COMPANY_TYPES | _INDUSTRY_MEMBERS
    while len(words) > 1 and (  # "Developer teams", "enterprise customers".
        (words[-1] in _CUSTOMERS and words[-2] in _ARE_CUSTOMERS)
        or (words[-1] in _GROUPS_OF_PEOPLE and words[-2] in _ROLES | companies)
        or (words[-1] in _ANY_COMPANY and words[-2] in companies)
    ):
        words.pop()
    *before, head = words
    is_company = head in _COMPANIES | _COMPANY_TYPES | _INDUSTRY_MEMBERS or (
        head in _INDUSTRIES and not before
    )
    if before and head in _ANY_COMPANY | _GROUPS_OF_PEOPLE:
        words = before
    implied = _IMPLIED.get(head, frozenset())
    return is_company, frozenset(_family(word) for word in words if word not in implied)


def only_describes(segment: str, group: str) -> bool:
    """Tell whether a segment is another group with a description: "developers who ship".

    "Developers in banks" is a group of its own, because the description names one. So are
    "teams without developers" and "companies with 500 employees".
    """
    name, start = segment.lower(), f"{group.lower()} "
    if not name.startswith(start) or re.search(r"\bwithout\b|\d", name.removeprefix(start)):
        return False
    first, *others = name.removeprefix(start).split()
    last = group.lower().split()[-1]
    is_activity = first.endswith("ing") and _singular(last) != last
    names_a_group = set(_words(" ".join(others))) & (
        _INDUSTRIES | _INDUSTRY_MEMBERS | _COMPANY_TYPES
    )
    return is_activity or (bool(re.fullmatch(_CONNECTING, first)) and not names_a_group)


def _family(word: str) -> str:
    """Reduce "marketer" and "marketing" to the same, but not "marketplace".

    Only known groups lose "-er", because "contractors" are not "contract teams".
    """
    is_known = word in _ROLES | _INDUSTRY_MEMBERS
    word = _FAMILIES.get(word, word)
    if not is_known and not word.endswith(("ment", "ing")):
        return word.removesuffix("e")
    shortened = re.sub(r"(ment|ing|er|or)$", "", word)
    while shortened != word and len(shortened) >= 4:
        word, shortened = shortened, re.sub(r"(ment|ing|er|or)$", "", shortened)
    return word.removesuffix("e")


def _plural(word: str) -> str:
    if re.search(r"[^aeiou]y$", word, re.IGNORECASE):
        return f"{word[:-1]}ies"
    return f"{word}es" if re.search(r"(s|x|ch|sh)$", word) else f"{word}s"


def _words(text: str) -> list[str]:
    joined = re.sub(r"[-\u2010\u2011]", "", text.lower())  # "Start-ups" are startups.
    return [_singular(word) for word in re.findall(r"[^\W_]+[+#]*", joined)]


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return f"{word[:-3]}y"
    if word.endswith(("sses", "shes", "ches")):
        return word[:-2]
    if word in {"sales", "saas"} or word.endswith("ss"):
        return word
    return word[:-1] if word.endswith("s") and len(word) > 3 else word
