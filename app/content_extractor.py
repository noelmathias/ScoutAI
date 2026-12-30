"""Content extraction: turning crawled HTML into compact, attributed documents.

For each page the HTML is cleaned, its main content is extracted, and email
addresses and personal LinkedIn profiles are collected. The pages of a company
are then deduplicated and cut to a token budget, keeping the most useful parts.

Everything read here is untrusted data. It is parsed as text, never executed,
followed or interpreted, and this module has no network access. Logs contain
counts only, never page content or personal details.
"""

import logging
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TypeVar
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString, PageElement, PreformattedString
from pydantic import TypeAdapter, ValidationError

from app.config import Settings
from app.passages import (
    EMAIL,
    Block,
    Passage,
    choose_passages,
    clean_text,
    estimate_tokens,
    fingerprint,
    is_essential,
    names_job,
    render,
    split_into_passages,
)
from app.schemas import (
    CompanyDocument,
    ContactPoint,
    ContentQuality,
    ContentStats,
    CrawlResult,
    EmailMention,
    ExtractionMethod,
    LinkedInProfileUrl,
    PageDocument,
    PageOutcome,
    PageResult,
    ProfileMention,
    Rendering,
)
from app.urls import is_in_scope, normalize_url, site_domain
from app.utils import log_fields

with warnings.catch_warnings():
    # Importing Trafilatura warns about SOCKS proxies, which are not used here.
    warnings.filterwarnings("ignore", message="SOCKS support")
    import trafilatura

logger = logging.getLogger(__name__)

T = TypeVar("T")

# --- Limits and thresholds ---------------------------------------------------

MAX_TAGS = 100_000  # Processing time depends on this; ordinary pages have far fewer.
MAX_DEPTH = 200  # Nesting of tags. Several steps take longer the deeper a page is.
THIN_TEXT_CHARS = 200
BOILERPLATE_SHARE = 0.9  # Share of the visible text that is not main content.
DUPLICATE_SHARE = 0.9  # Share of the main content already seen on other pages.
MIN_REPEAT_CHARS = 80  # Shorter texts, such as job titles, may repeat for good reason.
MIN_COVERAGE = 0.25  # Trafilatura must keep this share of the main text.
MAX_CONTEXT_CHARS = 300

# --- Addresses ---------------------------------------------------------------

_NOT_EMAIL = re.compile(
    r"@(example\.(com|org|net)|(your)?(company|domain|email)\.com)$"
    r"|\.(png|jpe?g|gif|svg|webp|js|css)$"
)
_linkedin_profile = TypeAdapter(LinkedInProfileUrl)


def _find_emails(text: str) -> Iterator[str]:
    """Yield the valid, normalised addresses in a text, without placeholders."""
    for match in EMAIL.findall(text):
        try:
            email = ContactPoint(email=match.strip(".-").lower()).email
        except ValidationError:
            continue
        if not _NOT_EMAIL.search(email):
            yield email


# --- Cleaning the HTML -------------------------------------------------------

_NOISE_TAGS = frozenset(
    "script style svg noscript template iframe object embed canvas video audio picture img"
    " select textarea input label datalist dialog".split()
)
_CHROME_ROLES = frozenset({"navigation", "contentinfo", "search", "dialog", "alertdialog"})
_BANNER_NAME = re.compile(
    r"(^|[\W_])(cookies?|consent|gdpr|onetrust|cookiebot|advert\w*|adsbygoogle|ad-(slot|banner))"
    r"([\W_]|$)",
    re.IGNORECASE,
)
_HIDDEN_STYLE = re.compile(r"display:\s*none|visibility:\s*hidden", re.IGNORECASE)
MAX_BANNER_CHARS = 3_000


def _limit_depth(soup: BeautifulSoup) -> bool:
    """Remove content nested absurdly deep, and tell whether there was any."""
    depths = {id(soup): 0}
    too_deep = []
    for tag in soup.find_all(True):
        depth = depths[id(tag)] = depths[id(tag.parent)] + 1
        if depth == MAX_DEPTH:
            too_deep.append(tag)
    for tag in too_deep:
        tag.decompose()
    return bool(too_deep)


def _remove_invisible_parts(soup: BeautifulSoup) -> None:
    """Remove code, media, form fields and everything a visitor does not see."""
    for tag in soup.find_all(True):
        if not tag.decomposed and (
            tag.name in _NOISE_TAGS
            or "hidden" in tag.attrs
            or _HIDDEN_STYLE.search(str(tag.attrs.get("style", "")))
        ):
            tag.decompose()


def _remove_page_chrome(soup: BeautifulSoup) -> None:
    """Remove navigation, footers, banners and advertisements."""
    for tag in soup.find_all(True):
        if not tag.decomposed and _is_page_chrome(tag):
            tag.decompose()


def _is_page_chrome(tag: Tag) -> bool:
    role = tag.attrs.get("role")
    if tag.name in ("nav", "aside") or role in _CHROME_ROLES:
        return True
    if tag.name == "footer":  # Quotes and articles use it for their author.
        return not tag.find_parent(["blockquote", "article", "figure"])
    if tag.name == "header" or role == "banner":
        return not tag.find("h1") and not tag.find_parent(["main", "article"])
    if tag.name in ("html", "body", "main"):
        return False
    name = " ".join([str(tag.attrs.get("id", "")), *tag.get_attribute_list("class", "")])
    return (
        _BANNER_NAME.search(name) is not None
        and not tag.find(["main", "h1"])
        and len(tag.get_text()) <= MAX_BANNER_CHARS
    )


# --- Blocks: the common form of extracted text -------------------------------

_INLINE_TAGS = frozenset(
    "a abbr b bdi bdo cite code data del dfn em font i ins kbd label mark q s samp small span"
    " strong sub sup time u var wbr".split()
)
_WORD_PART_TAGS = frozenset("b em i mark strong sub sup u wbr".split())
# "Keynote" and "REPLAY", but not the beginning and the end of one word.
_GLUED = re.compile(r"(?:[a-z]{2}|[.,:;!?)…→↗])\0[A-Z]|[A-Z]{2}\0[A-Z][a-z]")
_HEADINGS = {f"h{level}": level for level in range(1, 7)}
MAX_LABEL_WORDS = 4
MAX_ENTRY_WORDS = 30  # In a list of people, for one of them.


def _separate_neighbours(soup: BeautifulSoup) -> None:
    """Keep apart what only the page's layout keeps apart.

    "<span>Jane Doe, CEO, Acme</span><span>John Roe, CTO, Phoenix</span>" are two lines if a
    style says so. The HTML has nothing between them, so they would be read as "AcmeJohn
    Roe". Entries of a list of people become blocks of their own. Between other texts, a
    space is enough.
    """
    entries: dict[int, Tag] = {}
    for tag in soup.find_all(True):
        before = tag.previous_sibling
        while isinstance(before, PreformattedString):  # A comment.
            before = before.previous_sibling
        if before is None or tag.name in _WORD_PART_TAGS:
            continue
        # Only the texts at the edges, because reading all of both could take long.
        left = _edge_text(before, last=True)
        right = _edge_text(tag)
        if not left or not right or left[-1].isspace() or right[0].isspace():
            continue
        if tag.name in _INLINE_TAGS and isinstance(before, Tag) and _are_entries(before, tag):
            entries |= {id(before): before, id(tag): tag}
        elif _GLUED.search(f"{left[-3:]}\0{right[:2]}"):
            right.replace_with(f" {right}")
    # Changing the elements inside is quick, no matter how many neighbours they have.
    for tag in entries.values():
        block = soup.new_tag("div")
        block.extend(list(tag.contents))
        tag.append(block)


def _edge_text(node: PageElement, *, last: bool = False) -> NavigableString | None:
    """Return the first or the last piece of text in an element, if it is not empty."""
    while isinstance(node, Tag):
        children = reversed(node.contents) if last else iter(node.contents)
        node = next((n for n in children if not isinstance(n, PreformattedString)), None)
    return node if isinstance(node, NavigableString) and node else None


def _are_entries(one: Tag, two: Tag) -> bool:
    """Recognise two people in a list: both have a job title, or one has and both look alike."""
    texts = [one.get_text(), two.get_text()]
    if not all(2 < len(text.split()) <= MAX_ENTRY_WORDS for text in texts):
        return False
    # Links that look alike can also be a menu.
    look_alike = one.name == two.name != "a" and one.get("class") == two.get("class") is not None
    jobs = [names_job(text) for text in texts]
    return all(jobs) or (any(jobs) and look_alike)


def html_blocks(root: Tag, *, keep_labels: bool = False) -> list[Block]:
    """Split an element's text into headings, paragraphs, list items and table rows.

    Short texts that are nothing but a link or button are navigation labels. They
    say nothing about the company, so they are left out unless asked for.
    """
    blocks: list[Block] = []
    pieces: list[str] = []
    owner: Tag | None = None
    cell: Tag | None = None
    parent: Tag | None = None
    all_linked = True

    def flush() -> None:
        nonlocal all_linked
        text = clean_text("".join(pieces)).strip("| ")
        is_label = all_linked and len(text.split()) <= MAX_LABEL_WORDS
        level = next((_HEADINGS[t.name] for t in _lineage(owner) if t.name in _HEADINGS), 0)
        if re.search(r"\w", text) and (keep_labels or level or not is_label):
            in_list = any(t.name == "li" for t in _lineage(owner))
            blocks.append(Block(f"- {text}" if in_list and not level else text, level))
        pieces.clear()
        all_linked = True

    for node in root.descendants:
        if isinstance(node, Tag):
            if node.name == "br":
                pieces.append(" ")
            continue
        if not isinstance(node, NavigableString) or isinstance(node, PreformattedString):
            continue
        if not node.strip():
            pieces.append(" ")
            continue
        lineage = list(_lineage(node.parent))
        row = next((tag for tag in lineage if tag.name == "tr"), None)
        block = row or next((tag for tag in lineage if tag.name not in _INLINE_TAGS), root)
        if block is not owner:
            if owner is not None:
                flush()
            owner = block
        new_cell = next((tag for tag in lineage if tag.name in ("td", "th")), None)
        if row and new_cell is not cell and pieces:
            pieces.append(" | ")
        elif node.parent is not parent and not (
            {node.parent.name, parent.name if parent else ""} & _WORD_PART_TAGS
        ):
            pieces.append(" ")  # "<span>Jane</span><span>CEO</span>" is two words.
        cell, parent = new_cell, node.parent
        all_linked = all_linked and any(tag.name in ("a", "button") for tag in lineage)
        pieces.append(str(node))
    if owner is not None:
        flush()
    return blocks


def _lineage(tag: Tag | None) -> Iterator[Tag]:
    """Yield a tag and its ancestors, innermost first."""
    while tag is not None:
        yield tag
        tag = tag.parent


def markdown_blocks(markdown: str, headings: dict[str, int]) -> list[Block]:
    """Split Trafilatura's Markdown into blocks.

    ``headings`` maps the fingerprints of the page's headings to their levels, to
    recognise the ones that Trafilatura returned as ordinary text.
    """
    # A single line break continues a paragraph, except before a list item or table row.
    joined = re.sub(r"(?<!\n)\n(?!\d+\. )(?=[^\n\-|#])", " ", markdown)
    blocks: list[Block] = []
    for line in joined.splitlines():
        match = re.match(r"\s*(- )?(#{1,6} )?(.*)", line)
        bullet, marks, text = match.groups("") if match else ("", "", line)
        text = clean_text(re.sub(r"\*\*|`", "", text)).strip("| ")
        if re.search(r"\w", text):
            level = len(marks.strip()) or headings.get(fingerprint(text), 0)
            blocks.append(Block(text if level else f"{bullet}{text}", level))
    return blocks


# --- Reading one page --------------------------------------------------------


@dataclass(slots=True)
class _PageContent:
    """What was read from one page, before looking at the other pages."""

    page: PageResult
    title: str = ""
    description: str = ""
    language: str | None = None
    canonical_url: str | None = None
    method: ExtractionMethod = ExtractionMethod.NONE
    blocks: list[Block] = field(default_factory=list)
    visible_chars: int = 0
    emails: list[EmailMention] = field(default_factory=list)
    profiles: list[ProfileMention] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failed: bool = False


def read_page(page: PageResult, max_html_chars: int) -> _PageContent:
    """Extract everything useful from one page. Never raises for bad pages."""
    content = _PageContent(page, title=clean_text(page.title))
    if page.rendering is Rendering.MISSING:
        content.warnings.append("The main content was still missing when the page was read")
    try:
        _read_html(content, max_html_chars)
    except Exception as exc:  # One page must never stop the company's processing.
        # The message could quote page content, so only the type is logged.
        logger.error(log_fields("page_unreadable", url=page.url, error=type(exc).__name__))
        content.failed = True
        content.warnings.append(f"Processing stopped early ({type(exc).__name__})")
    return content


def _read_html(content: _PageContent, max_html_chars: int) -> None:
    html = content.page.html[:max_html_chars]
    if html.count("<") > MAX_TAGS:
        html = "<".join(html.split("<", MAX_TAGS)[:MAX_TAGS])
    if len(html) < len(content.page.html):
        content.warnings.append(f"Only the first {len(html)} characters of HTML were read")
    soup = BeautifulSoup(html, "lxml")
    if _limit_depth(soup):
        content.warnings.append("Content nested too deeply was not read")
    _read_metadata(content, soup)
    _remove_invisible_parts(soup)

    _separate_neighbours(soup)

    # Contact details are collected first, because they are often in the footer.
    source_url = str(content.page.url)
    content.profiles = _collect_profiles(soup, source_url)
    _write_out_addresses(soup)
    visible = html_blocks(soup, keep_labels=True)
    content.visible_chars = sum(len(block.text) for block in visible)
    hosts = {urlsplit(str(a["href"]).strip()).hostname or "" for a in _web_links(soup)}
    content.emails = _collect_emails(visible, source_url, hosts)

    _remove_page_chrome(soup)
    _extract_main_content(content, soup)


def _read_metadata(content: _PageContent, soup: BeautifulSoup) -> None:
    def meta(*names: str) -> str:
        for name in names:
            tag = soup.find("meta", attrs={"name": name}) or soup.find(
                "meta", attrs={"property": name}
            )
            if tag and (value := clean_text(str(tag.get("content") or ""))):
                return value[:500]
        return ""

    content.title = (content.title or meta("og:title"))[:300]
    content.description = meta("description", "og:description")
    if soup.html and (language := str(soup.html.get("lang") or "")):
        content.language = language[:20]
    link = soup.find("link", rel="canonical")
    if link and link.get("href"):
        source_url = str(content.page.url)
        canonical = normalize_url(str(link["href"]), source_url)
        # A page must not be able to attribute its content to another site.
        if canonical and is_in_scope(canonical, site_domain(source_url)):
            content.canonical_url = canonical


def _web_links(soup: BeautifulSoup) -> list[Tag]:
    """Return the links to web pages. Addresses that cannot be read are left out."""
    links = []
    for anchor in soup.find_all("a", href=re.compile(r"^\s*https?://", re.IGNORECASE)):
        with suppress(ValueError):
            urlsplit(str(anchor["href"]).strip())
            links.append(anchor)
    return links


def _collect_emails(
    blocks: Sequence[Block], source_url: str, linked_hosts: Iterable[str] = ()
) -> list[EmailMention]:
    """Find the addresses in the text, each with the words around it."""
    linked = {host.removeprefix("www.") for host in linked_hosts}
    mentions: list[EmailMention] = []
    heading = ""
    for block in blocks:
        if block.level:
            heading = block.text
        for email in _find_emails(block.text):
            # An address on its own says little; its heading may say what it is for.
            alone = fingerprint(block.text) == fingerprint(email)
            context = f"{heading}: {block.text}" if alone and heading else block.text
            mentions.append(
                EmailMention(
                    email=email,
                    source_url=source_url,
                    context=context[:MAX_CONTEXT_CHARS],
                    is_domain_linked=any(
                        is_in_scope(f"https://{host}/", email.rpartition("@")[2])
                        for host in linked
                    ),
                )
            )
    return _first_of_each(mentions, lambda mention: mention.email)


def _first_of_each(items: Iterable[T], key: Callable[[T], object]) -> list[T]:
    """Return the first item for each key, in their original order."""
    first: dict[object, T] = {}
    for item in items:
        first.setdefault(key(item), item)
    return list(first.values())


def _linkedin_url(anchor: Tag) -> str | None:
    href = str(anchor["href"]).strip()
    if "linkedin.com" not in href.lower():
        return None
    try:
        return str(_linkedin_profile.validate_python(href))
    except ValidationError:
        return None


def _collect_profiles(soup: BeautifulSoup, source_url: str) -> list[ProfileMention]:
    """Find personal LinkedIn links, each with the text of the card around it."""
    links = [(a, url) for a in soup.find_all("a", href=True) if (url := _linkedin_url(a))]
    # Which profile each element is about, or None if it contains several.
    owners: dict[int, str | None] = {}
    for anchor, url in links:
        for parent in anchor.parents:
            if owners.setdefault(id(parent), url) != url:
                owners[id(parent)] = None
    mentions: list[ProfileMention] = []
    for anchor, url in links:
        card = anchor
        for parent in anchor.parents:
            if owners[id(parent)] != url or parent.name in ("main", "body", "[document]"):
                break  # Any larger element also describes someone else.
            card = parent
            if len(card.get_text()) > MAX_CONTEXT_CHARS:
                break
        context = clean_text(card.get_text(" "))[:MAX_CONTEXT_CHARS]
        mentions.append(ProfileMention(url=url, source_url=source_url, context=context))
    return _first_of_each(mentions, lambda mention: mention.url)


def _write_out_addresses(soup: BeautifulSoup) -> None:
    """Replace email and LinkedIn links by text that includes the address.

    Otherwise the extracted text would say "Connect with Jane" without the link.
    """
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        address = _linkedin_url(anchor)
        if not address and href.lower().startswith("mailto:"):
            address = next(_find_emails(unquote(href[7:].partition("?")[0])), None)
        if address:
            text = clean_text(anchor.get_text(" "))
            shown = text if address in text.lower() else f"{text} ({address})" if text else address
            anchor.replace_with(f" {shown} ")


def _extract_main_content(content: _PageContent, soup: BeautifulSoup) -> None:
    """Extract with Trafilatura, or from the HTML itself if that loses too much."""
    root = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body or soup
    fallback = html_blocks(root)
    headings = {fingerprint(block.text): block.level for block in fallback if block.level}
    try:
        markdown = trafilatura.extract(
            str(soup), output_format="markdown", include_tables=True, include_comments=False
        )
    except Exception as exc:  # Third-party parsing of arbitrary input.
        markdown = None
        logger.warning(
            log_fields("trafilatura_failed", url=content.page.url, error=type(exc).__name__)
        )
    primary = markdown_blocks(markdown or "", headings)

    problem = _find_loss(primary, fallback)
    if problem:
        content.warnings.append(f"Used the fallback extractor: {problem}")
    content.blocks = _titles_as_text(fallback if problem else primary)
    if content.blocks:
        content.method = (
            ExtractionMethod.BEAUTIFULSOUP if problem else ExtractionMethod.TRAFILATURA
        )


def _titles_as_text(blocks: Sequence[Block]) -> list[Block]:
    """Turn headings with nothing below them into list items, such as card titles."""
    return [
        Block(f"- {block.text}")
        if block.level and following.level and following.level <= block.level
        else block
        for block, following in zip(blocks, [*blocks[1:], Block("", 1)])
    ]


def _find_loss(primary: Sequence[Block], fallback: Sequence[Block]) -> str | None:
    """Explain why Trafilatura's result is not good enough, or return ``None``."""
    if not fallback:
        return None
    kept_blocks = {fingerprint(block.text) for block in primary}
    kept = fingerprint(" ".join(block.text for block in primary))
    total = sum(len(fingerprint(block.text)) for block in fallback)
    if len(kept) < MIN_COVERAGE * total:
        return "most of the main text was missing"
    for block in fallback:
        if is_essential(block.text):
            text = fingerprint(block.text)
            if text not in kept_blocks and text not in kept:
                return "text about people or contacts was missing"
    whole = "\n".join(block.text for block in primary)
    for one, two in zip(fallback, fallback[1:]):
        if names_job(one.text) and names_job(two.text):
            end, start = one.text.removeprefix("- ")[-20:], two.text.removeprefix("- ")[:20]
            if f"{end}{start}" in whole or f"{end} {start}" in whole:
                return "entries about different people were joined"
    return None


# --- Preparing one company ---------------------------------------------------


def prepare_company(crawl: CrawlResult, settings: Settings) -> CompanyDocument:
    """Turn a finished crawl into compact documents, most relevant page first.

    The result holds no HTML, so the crawl can be discarded afterwards. Pages that only a
    search has found, and those for single groups of customers, come last and have limits of
    their own, so that they do not change what is kept of the others. Each page for a group
    has the limit for itself, because each is read on its own.
    """
    loaded = [page for page in crawl.pages if page.outcome is PageOutcome.SUCCESS]
    loaded.sort(key=lambda page: (page.for_audience, page.found_by_search, -page.relevance))
    contents = [read_page(page, settings.max_html_chars) for page in loaded]

    repeated = _remove_repeated_blocks(contents)
    passages = [
        passage
        for index, content in enumerate(contents)
        for passage in split_into_passages(index, content.blocks)
    ]
    chosen = [
        passage
        for budget in dict.fromkeys(map(_budget, loaded))
        for passage in choose_passages(
            [p for p in passages if _budget(contents[p.page].page) == budget],
            relevance=[content.page.relevance for content in contents],
            header_tokens=[_header_tokens(content) for content in contents],
            page_limit=settings.max_page_tokens,
            total_limit=settings.max_company_tokens,
        )
    ]
    chosen_set = set(chosen)

    pages = []
    for index, content in enumerate(contents):
        kept = [passage for passage in chosen if passage.page == index]
        left_out = [p for p in passages if p.page == index and p not in chosen_set]
        pages.append(_build_document(content, kept, left_out, repeated[index]))
    document = CompanyDocument(
        website_url=crawl.website_url,
        crawl_metadata=crawl.metadata(),
        pages=pages,
        emails=_first_of_each(
            (m for page in pages if not page.is_extra for m in page.emails),
            lambda m: m.email,
        ),
        linkedin_profiles=_first_of_each(
            (m for page in pages if not page.for_audience for m in page.linkedin_profiles),
            lambda m: m.url,
        ),
        stats=_total_stats(pages),
        navigation=crawl.navigation,
    )
    logger.info(
        log_fields(
            "content_prepared",
            url=document.website_url,
            pages=len(pages),
            html_chars=document.stats.html_chars,
            text_chars=document.stats.text_chars,
            tokens=document.stats.estimated_tokens,
            emails=len(document.emails),
            profiles=len(document.linkedin_profiles),
        )
    )
    return document


def _budget(page: PageResult) -> str:
    """Name the limit that a page's text counts towards."""
    if page.for_audience:
        return str(page.url)
    return "found by a search" if page.found_by_search else "website"


def prepare_page(page: PageResult, settings: Settings) -> PageDocument:
    """Return the text of one loaded page, for a look at it while the crawl goes on.

    ``prepare_company`` prepares it again, together with the company's other pages.
    """
    content = read_page(page, settings.max_html_chars)
    passages = split_into_passages(0, content.blocks)
    chosen = choose_passages(
        passages,
        relevance=[page.relevance],
        header_tokens=[_header_tokens(content)],
        page_limit=settings.max_page_tokens,
        total_limit=settings.max_page_tokens,
    )
    return _build_document(content, chosen, [], 0.0)


def _remove_repeated_blocks(contents: Sequence[_PageContent]) -> list[float]:
    """Keep only the first copy of each text, and return each page's repeated share.

    Pages come most relevant first, so the copy that stays has the best source.
    Short texts are only removed together with their whole section. On their own
    they can be equal by coincidence: two people may both be "Co-founder".
    """
    seen_sections: set[str] = set()
    seen_texts: set[str] = set()
    shares = []
    for content in contents:
        kept: list[Block] = []
        total = repeated = 0
        for section in _sections(content.blocks):
            section_key = fingerprint(" ".join(block.text for block in section))
            is_repeated_section = section_key in seen_sections
            seen_sections.add(section_key)
            for block in section:
                if block.level:
                    kept.append(block)
                    continue
                key = fingerprint(block.text)
                total += len(key)
                is_long = len(block.text) >= MIN_REPEAT_CHARS
                if is_repeated_section or (is_long and key in seen_texts):
                    repeated += len(key)
                else:
                    seen_texts.add(key)
                    kept.append(block)
        content.blocks = kept
        shares.append(repeated / total if total else 0.0)
    return shares


def _sections(blocks: Sequence[Block]) -> Iterator[list[Block]]:
    """Yield each heading together with the text below it."""
    section: list[Block] = []
    for block in blocks:
        if block.level and section:
            yield section
            section = []
        section.append(block)
    if section:
        yield section


def _header_tokens(content: _PageContent) -> int:
    return estimate_tokens(content.title) + estimate_tokens(content.description)


def _build_document(
    content: _PageContent,
    kept: Sequence[Passage],
    left_out: Sequence[Passage],
    repeated_share: float,
) -> PageDocument:
    text = render(kept)
    cleaned_chars = sum(len(block.text) for block in content.blocks)
    lost = sum(is_essential(passage.text) for passage in left_out)
    notes = list(content.warnings)
    if lost:
        notes.append(f"{lost} passages that may name people or contacts exceeded the budget")
    return PageDocument(
        source_url=content.page.url,
        canonical_url=content.canonical_url,
        title=content.title,
        description=content.description,
        language=content.language,
        relevance=content.page.relevance,
        method=content.method,
        quality=_judge_quality(content, cleaned_chars, repeated_share),
        text=text,
        emails=content.emails,
        linkedin_profiles=content.profiles,
        stats=ContentStats(
            html_chars=len(content.page.html),
            cleaned_chars=cleaned_chars,
            text_chars=len(text),
            estimated_tokens=_header_tokens(content) + estimate_tokens(text) if text else 0,
        ),
        warnings=notes,
        found_by_search=content.page.found_by_search,
        for_audience=content.page.for_audience,
    )


def _judge_quality(
    content: _PageContent, cleaned_chars: int, repeated_share: float
) -> ContentQuality:
    if content.failed:
        return ContentQuality.FAILED
    if repeated_share >= DUPLICATE_SHARE:
        return ContentQuality.DUPLICATE
    if not cleaned_chars:
        return ContentQuality.EMPTY
    if cleaned_chars < THIN_TEXT_CHARS:
        return ContentQuality.THIN
    if cleaned_chars < (1 - BOILERPLATE_SHARE) * content.visible_chars:
        return ContentQuality.BOILERPLATE
    return ContentQuality.GOOD


def _total_stats(pages: Sequence[PageDocument]) -> ContentStats:
    return ContentStats(
        html_chars=sum(page.stats.html_chars for page in pages),
        cleaned_chars=sum(page.stats.cleaned_chars for page in pages),
        text_chars=sum(page.stats.text_chars for page in pages),
        estimated_tokens=sum(page.stats.estimated_tokens for page in pages),
    )
