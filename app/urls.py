"""URL rules: normalisation, crawl scope and relevance scoring.

Everything here is a pure function of its inputs, with no network access.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from publicsuffixlist import PublicSuffixList
from pydantic import HttpUrl

_TRACKING_PARAMETERS = re.compile(
    r"utm_.*|hsa_.*|_hs.*|mc_[ce]id|(g|fb|y|dc)clid|msclkid|[gw]braid|_ga|_gl|ref|ref_src|trk"
)
_FILE_EXTENSIONS = re.compile(
    r"\.(pdf|zip|gz|dmg|exe|msi|png|jpe?g|gif|svg|webp|ico|mp[34]|webm|css|js|json|xml|txt"
    r"|csv|docx?|xlsx?|pptx?)$",
    re.IGNORECASE,
)
_LOCALE = re.compile(
    r"^/([a-z]{2}-[a-z]{2}|de|en|es|fr|it|ja|jp|ko|nl|pl|pt|ru|sv|tr|zh)(/|$)"
)

_PUBLIC_SUFFIXES = PublicSuffixList()  # Comes with the package, so nothing is downloaded.
_SECOND_LEVEL_SUFFIXES = frozenset("ac co com edu gov net org".split())

# --- Normalisation and scope -------------------------------------------------


def homepage_url(domain: str) -> str:
    """Return the homepage for a domain such as ``acme.com`` or a full URL.

    Raises:
        ValueError: If the input is not a usable web address.
    """
    domain = domain.strip()
    url = normalize_url(domain if "://" in domain else f"https://{domain}")
    if url is None or "." not in (urlsplit(url).hostname or ""):
        raise ValueError(f"not a valid domain: {domain!r}")
    return urljoin(url, "/")


def site_domain(url: str) -> str:
    """Return the host that defines the crawl scope, without ``www.``."""
    return (urlsplit(url).hostname or "").removeprefix("www.")


def registered_domain(host: str) -> str:
    """Return the part of a host that its owner has registered.

    That is ``acme.co.uk`` for ``shop.acme.co.uk``. On a shared host, it is the customer's own
    part, such as ``acme.github.io``. Hosts such as ``localhost`` stay as they are.
    """
    return _PUBLIC_SUFFIXES.privatesuffix(host) or host


def brand_name(domain: str) -> str:
    """Return the part of a domain that names the company, such as ``acme``."""
    labels = domain.split(".")
    has_country_suffix = len(labels) > 2 and labels[-2] in _SECOND_LEVEL_SUFFIXES
    return labels[-3 if has_country_suffix else -2] if len(labels) > 1 else domain


def brand_pattern(domain: str) -> str:
    """Return a regular expression that finds a company's name in a text.

    For ``eleven-labs.io`` it also matches "ElevenLabs" and "Eleven Labs".
    """
    letters = re.sub(r"\W", "", brand_name(domain))
    return r"(?<!\w)" + r"[\s-]?".join(map(re.escape, letters)) + r"(?!\w)"


def is_in_scope(url: str, domain: str) -> bool:
    """Tell whether a URL is on the domain itself or one of its subdomains."""
    host = urlsplit(url).hostname or ""
    return host == domain or host.endswith(f".{domain}")


def normalize_url(url: str, base: str = "") -> str | None:
    """Return the canonical form of a web page URL, or ``None`` if it is not one.

    Fragments, tracking parameters, credentials and trailing slashes are removed,
    and the remaining query parameters are sorted.
    """
    try:
        parts = urlsplit(str(HttpUrl(urljoin(base, url.strip()))))
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return None
    if not parts.hostname or _FILE_EXTENSIONS.search(parts.path):
        return None
    query = sorted(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _TRACKING_PARAMETERS.fullmatch(name.lower())
    )
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"
    return urlunsplit((parts.scheme, parts.hostname + port, path, urlencode(query), ""))


def page_key(url: str) -> str:
    """Return a key shared by URLs that lead to the same page.

    ``http`` and ``https``, hosts with and without ``www.``, and translations
    such as ``/about`` and ``/de/about`` are equivalent.
    """
    parts = urlsplit(url)
    path = _LOCALE.sub("/", parts.path.lower(), count=1)
    return urlunsplit(("", parts.netloc.removeprefix("www."), path, parts.query, ""))


# --- Relevance ---------------------------------------------------------------

_CATEGORIES: dict[str, tuple[int, set[str]]] = {
    "about": (100, {"about", "company", "mission", "story", "who we are", "what we do"}),
    "team": (100, {"team", "leadership", "people", "founders", "management", "executives"}),
    "contact": (90, {"contact", "contacts", "contact support", "get in touch"}),
    "product": (70, {"product", "products", "platform", "features", "solutions", "services"}),
    "pricing": (70, {"pricing", "plans"}),
    "customers": (60, {"customers", "customer stories", "case studies", "use cases"}),
    "press": (40, {"press", "press media", "press and media", "press kit", "media kit"}),
    "sales": (40, {"sales", "contact sales"}),
    "careers": (30, {"careers", "jobs"}),
}
# Clear even inside a longer phrase. Most terms are not: "API management" is not a team.
_UNAMBIGUOUS_TERMS = {"about", "team", "leadership", "founders", "executives", "pricing"}
_FILLER_WORDS = {"a", "the", "our", "us", "meet"}

# Never useful, whatever the link text says.
_EXCLUDED_PATHS = re.compile(
    r"/(log-?in|log-?out|sign-?in|sign-?up|sign-?out|register|cart|checkout)(/|$)"
    r"|^/(app|dashboard|console|account)/"
)
_EXCLUDED_SUBDOMAINS = re.compile(
    r"(^|\.)(app|dashboard|console|login|auth|accounts?|id|api|cdn|static|assets|status)\."
)
# Usually irrelevant: only a very strong match elsewhere in the link outweighs this.
_LOW_VALUE = re.compile(
    r"\b(blog|news|newsroom|articles?|posts?|tags?|category|author|archives?|changelog"
    r"|releases?|docs?|documentation|developers?|guides?|tutorials?|learning|academy|events?"
    r"|webinars?|forum|community|templates?|glossary|legal|privacy|terms|cookies?"
    r"|gdpr|policy|policies)\b|/20\d\d/"
)


@dataclass(frozen=True, slots=True)
class Relevance:
    """How useful a page is likely to be, and what it is probably about."""

    score: int
    category: str
    is_hint: bool = False  # From ``score_hint``: only of use while the subject is missing.


def score_link(url: str, text: str, domain: str) -> Relevance | None:
    """Rate a normalised, in-scope link, or return ``None`` if it is not worth a visit.

    The last path segment and the link text say most about a page. Exact matches
    such as ``/about-us`` count fully, and partial ones such as
    ``/leadership-principles`` count half. Parent folders only matter if neither
    says anything.
    """
    parts = urlsplit(url)
    path = parts.path.lower()
    subdomain = f"{parts.hostname or ''}.".removesuffix(f"{domain}.").removeprefix("www.")
    if _EXCLUDED_PATHS.search(path) or _EXCLUDED_SUBDOMAINS.search(subdomain):
        return None

    brand = domain.split(".")[0]
    *parents, last = [_phrase(segment, brand) for segment in path.split("/") if segment] or [""]
    label = _phrase(text, brand)
    if len(label.split()) > 4:  # A sentence or a whole card, not a navigation label.
        label = ""
    matches = [
        *_matches(last, exact=1.0, partial=0.5),
        *_matches(label, exact=0.9, partial=0.4),
    ] or [match for parent in parents for match in _matches(parent, exact=0.5)]
    if not matches:
        return None

    score, category = max(matches)
    score -= 10 * len(parents)
    # A contact page is worth reading wherever it is, for example in the documentation.
    if category != "contact" and _LOW_VALUE.search(f"{subdomain}{path}"):
        score -= 80
    if (locale := _LOCALE.match(path)) and not locale[1].startswith("en"):
        score -= 50
    score -= 20 if parts.query else 0
    score -= 15 if subdomain else 0
    return Relevance(score, category) if score > 0 else None


# Where websites keep a page for each group of customers: "/solutions/healthcare", "/for/banks".
_INDUSTRY_FOLDERS = frozenset(["industries", "industry", "sectors"])
_AUDIENCE_FOLDERS = _INDUSTRY_FOLDERS | {"solutions", "for"}
_AUDIENCE_PAGE = re.compile(r"for-[a-z]")  # "/for-startups"
# Pages about leaving a competitor, and those for business partners instead of customers.
_NOT_FOR_CUSTOMERS = re.compile(
    r"\b(switch|migrate|migration|alternatives?|compare|vs|versus"
    r"|partners?|affiliates?|alliances?|resellers?)\b"
)


def is_audience_page(url: str, domain: str) -> bool:
    """Tell whether an address looks like the page for one group of customers.

    It is only a guess. The same folders also have pages about features and tasks, so what a
    page says decides, see ``app.prompt.build_audience_prompt``.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    path = _LOCALE.sub("/", parts.path.lower(), count=1).strip("/")
    *folders, name = path.split("/")
    if host != domain or parts.query or is_excluded(url, domain) or _NOT_FOR_CUSTOMERS.search(name):
        return False
    if folders:
        return len(folders) == 1 and folders[0] in _AUDIENCE_FOLDERS
    return _AUDIENCE_PAGE.match(name) is not None


def is_industry_page(url: str) -> bool:
    """Tell whether a website itself calls the subject of a page an industry."""
    *folders, _ = urlsplit(url).path.lower().strip("/").split("/")
    return bool(folders) and folders[-1] in _INDUSTRY_FOLDERS


def is_excluded(url: str, domain: str) -> bool:
    """Tell whether a page is of no use whoever links to it: logins, apps, translations."""
    parts = urlsplit(url)
    path = parts.path.lower()
    subdomain = f"{parts.hostname or ''}.".removesuffix(f"{domain}.").removeprefix("www.")
    locale = _LOCALE.match(path)
    return bool(
        _EXCLUDED_PATHS.search(path)
        or _EXCLUDED_SUBDOMAINS.search(subdomain)
        or (locale and not locale[1].startswith("en"))
    )


NEWS_INDEX = "news index"
# Words that promise something in a link of any kind, such as a blog post's title.
_HINTS = (
    (
        Relevance(35, "team", is_hint=True),
        re.compile(
            r"\b((co-?)?founders?|founding|ceo|cto|chief \w+ officer|leadership|executives?"
            r"|[se]?vp|president|head of|joins \w+ as|our story|board of directors"
            r"|series [a-e]|seed round|funding)\b"
        ),
    ),
    (
        Relevance(25, "contact", is_hint=True),
        re.compile(r"\b(imprint|impressum|legal notice|get in touch|e-?mail us|offices)\b"),
    ),
    (
        Relevance(25, "customers", is_hint=True),
        re.compile(r"\b(industries|solutions|built for|made for|who it s for|who uses)\b"),
    ),
)
# An index of articles says little itself, but may link to one that introduces a leader.
_NEWS_INDEX = Relevance(10, NEWS_INDEX, is_hint=True)
_NEWS_LABELS = frozenset(["blog", "news", "newsroom", "company news", "announcements"])


def score_hint(url: str, text: str, domain: str) -> Relevance | None:
    """Rate a link that ``score_link`` does not recognise by what its words promise.

    "Why our founders started Acme" may lead to a blog post, but is worth a look while
    nothing is known about the founders. Most such articles turn out to say nothing about
    it, so ``app.navigation`` tries pages that are clearly about the subject first.
    """
    if is_excluded(url, domain):
        return None
    if " ".join(text.lower().split()) in _NEWS_LABELS:
        return _NEWS_INDEX
    path = urlsplit(url).path.lower().replace("-", " ")
    words = " ".join(re.findall(r"[a-z0-9-]+", f"{path} {text.lower()}"))
    return next((relevance for relevance, hint in _HINTS if hint.search(words)), None)


def _phrase(text: str, brand: str) -> str:
    """Reduce "About Us" or "about-acme.html" to its meaningful words: "about"."""
    words = re.findall(r"[a-z0-9]+", re.sub(r"\.(html?|php|aspx?)$", "", text.lower()))
    return " ".join(word for word in words if word not in _FILLER_WORDS and word != brand)


def _matches(phrase: str, exact: float, partial: float = 0.0) -> Iterator[tuple[int, str]]:
    """Yield a score and category for each category the phrase matches."""
    for category, (weight, terms) in _CATEGORIES.items():
        if phrase in terms:
            yield int(weight * exact), category
        elif partial and terms & _UNAMBIGUOUS_TERMS & set(phrase.split()):
            yield int(weight * partial), category
