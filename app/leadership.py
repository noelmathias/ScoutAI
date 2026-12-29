"""Deciding whether a page really says that someone works for the company.

Company websites name many people who do not work there: customers in testimonials,
investors, partners. They often have impressive titles, and stand close to the
company's own name. A name, a title and the company on the same page therefore prove
nothing. ``find_statement`` looks for one of three things instead:

* a statement that ties the title to the company: "Jane Doe, General Counsel of Acme",
  "Acme's CEO, Jane Doe";
* a name card, meaning a name and a title in adjacent lines, under a heading such as
  "Leadership" or "The founders";
* a name card whose own text says so: "Jane Doe / CTO / Jane started Acme in 2014".

The last two do not count in sections or on pages about customers, investors or
partners, nor right after a quotation.
"""

import re
from dataclasses import dataclass

from app.pagetext import WORD, PageText, sentences, words_pattern

MAX_CARD_LINE_WORDS = 12  # Longer lines are prose, not part of a name card.
MAX_BIOGRAPHY_BLOCKS = 4

# Words that may stand between a name and its title. Anything else, such as another
# person's name or a verb, means that the title may belong to someone else.
_LINKING_WORDS = frozenset(
    "is are the a an as our its and of at for by who serves currently new inc ltd llc co"
    " corp company also has been ms mr mrs dr".split()
)
# "Jane Doe and the CEO" are two people, and "John Roe, CEO, and Jane Doe" as well.
_SEPARATING_WORDS = frozenset(["and", "by", "for"])
_PRONOUNS = re.compile(r"\((she|he|they)/\w+(/\w+)?\)", re.IGNORECASE)
TITLE_WORDS = frozenset(
    "ceo cto cfo coo cmo cpo cro cio ciso cso chief officer executive founder cofounder co"
    " founding president vice vp svp evp senior head director managing manager general counsel"
    " chair chairman chairwoman chairperson lead principal partner staff interim deputy global"
    " engineering engineer product technology technical operating operations financial finance"
    " marketing revenue sales people design designer architect data security information"
    " strategy growth legal customer success communications developer relations ai".split()
)
_TITLE_BEGINNING = re.compile(
    r"(?<![\w-])(?:co-|(?:deputy|vice|assistant|associate|interim|acting|junior|regional)\s+)+$",
    re.IGNORECASE,
)
_JOB_WORDS = frozenset(
    "ceo cto cfo coo founder cofounder president director officer manager team".split()
)
_NOT_A_JOB = re.compile(
    r"\b(investors?|customers?|clients?|users?|advis[eo]rs?|guests?|authors?|speakers?"
    r"|influencers?|partners? at|ambassadors?|alum(ni|nus|na)?|former|ex)\b(?! (success|support"
    r"|experience|care|service|relations|operations|engineering|marketing|insights?))",
    re.IGNORECASE,
)
_FORMER = re.compile(r"\b(former(ly)?|ex|previously|past|then|was|were|until)\W*$", re.IGNORECASE)

_OTHER_PEOPLE = re.compile(
    r"\b(investors?|invest(ment|ing)|backers?|backed|customers?|clients?|testimonials?|partners?"
    r"|case stud(y|ies)|success stor(y|ies)|advis[eo]rs?|alumni|speakers?|guests?|authors?"
    r"|community|reviews?|trusted|loved|using|building with|say(s|ing)?)\b",
    re.IGNORECASE,
)
_OWN_PEOPLE = re.compile(
    r"((meet|about) )?((the|our) )*(senior )?((co-?)?founders?|founding team|leaders(hip)?"
    r"|(executive|management|leadership) (team|leadership)|management|executives?|team( members)?"
    r"|people|board of directors)( (at|of|behind) .{1,40})?",
    re.IGNORECASE,
)
_LEADING_ROLE = re.compile(
    r"\b(?:(?:co-?)?founders?|c[a-z]o|ciso|chief|president|[se]?vp|head|director"
    r"|general (?:counsel|manager)|managing partner|chair(?:man|woman|person)?)\b",
    re.IGNORECASE,
)
_TOP_ROLE = re.compile(r"founder|\bchief\b|\bc[a-z]o\b|^president\b", re.IGNORECASE)
_ASSISTS = re.compile(r"\b(?:assistant|associate|(?:to|for) the)\b", re.IGNORECASE)
_NAME_PARTICLES = frozenset("van von de der den del di da dos la le bin ibn al el y e".split())


class NotConfirmed(Exception):
    """The page does not show it. The message gives the reason."""


@dataclass(frozen=True, slots=True)
class Statement:
    """The page's own words for who someone is."""

    role: str
    quotes: list[str]


def is_person_name(name: str) -> bool:
    """Accept two to five capitalised words, or names in scripts without capitals."""
    words = name.split()
    if not 1 < len(words) <= 5 or re.search(r"[\d@/|:,&]", name):
        return bool(re.fullmatch(r"[^\W\d_a-zA-Z]{2,12}", name)) and not name.isascii()
    parts = set(re.split(r"\W+", name.lower()))
    if not _JOB_WORDS.isdisjoint(parts) or parts <= TITLE_WORDS:
        return False
    return all(
        not word[0].islower() or word.lower().strip(".") in _NAME_PARTICLES for word in words
    )


def is_leading_role(role: str) -> bool:
    """Tell the title of a founder, an executive or a head of something from other jobs."""
    return bool(_LEADING_ROLE.search(role)) and not _ASSISTS.search(role)


def is_top_role(role: str) -> bool:
    """Recognise founders and chief officers among the leaders."""
    return bool(_TOP_ROLE.search(role)) and is_leading_role(role)


def find_statement(name: str, role: str, page: PageText, brand: str) -> Statement:
    """Find where a page says that ``name`` has the job ``role`` at the company.

    ``brand`` is the regular expression for the company's name.

    Raises:
        NotConfirmed: With the most telling reason.
    """
    # "CEO of Acme" and "Acme's CEO" are the title and the company.
    role = re.sub(rf"\s*(?:,|@|\b(?:at|of)\b)\s*(?:the\s)?{brand}.*", "", role, flags=re.I)
    role = re.sub(rf"^{brand}(?:['’]s)?\s+", "", role, flags=re.IGNORECASE)
    role = re.sub(r"(\s+(and|of|at|for|the)|[\s,&/-]+)+$", "", role)
    if not is_person_name(name) or re.search(brand, name, re.IGNORECASE):
        raise NotConfirmed("not the name of a person")
    if not role.strip() or _NOT_A_JOB.search(role):
        raise NotConfirmed("no job title at the company")

    reason = "the page does not mention this person"
    for index, block in enumerate(page.blocks):
        if not re.search(words_pattern(name), block.text):
            continue
        for text, is_card in _texts_about(name, index, page):
            try:
                span = _find_title(name, role, text, brand)
                quotes = _state_company(text, span, brand)
                if not quotes:
                    if not is_card:
                        raise NotConfirmed("nothing says that the job is at this company")
                    quotes = [text, *_confirm_card(name, index, page, brand)]
            except NotConfirmed as exc:
                reason = str(exc)
            else:
                return Statement(role=text[slice(*span)], quotes=quotes)
    raise NotConfirmed(reason)


def _texts_about(name: str, index: int, page: PageText) -> list[tuple[str, bool]]:
    """Return the sentence with the name, and the name card if it is part of one."""
    block = page.blocks[index]
    pattern = re.compile(words_pattern(name))
    texts = [(s, False) for s in sentences(block.text) if pattern.search(s)]
    if len(block.text.split()) <= MAX_CARD_LINE_WORDS:
        card = block.text
        texts = [(card, True)]
        for following in page.blocks[index + 1 : index + 3]:
            if following.level or len(following.text.split()) > MAX_CARD_LINE_WORDS:
                break
            card = f"{card} {following.text}"
            texts.append((card, True))
    return texts


def _find_title(name: str, role: str, text: str, brand: str) -> tuple[int, int]:
    """Locate the title in a text, if it clearly belongs to the name."""
    person = re.search(words_pattern(name), text)
    titles = list(re.finditer(words_pattern(role), text, re.IGNORECASE))
    if not person or not titles:
        raise NotConfirmed("the job title is not stated next to the name")
    for title in titles:
        start, end = _whole_title(text, *title.span())
        if _FORMER.search(text[:start]):
            raise NotConfirmed("the job is a former one")
        name_first = person.end() <= start
        between = text[person.end() : start] if name_first else text[end : person.start()]
        between = re.sub(rf"{brand}(['’]s?)?", "company", between, flags=re.IGNORECASE)
        words = WORD.findall(_PRONOUNS.sub(" ", between).lower())
        next_to_name = words[:1] if name_first else words[-1:]
        if _SEPARATING_WORDS.isdisjoint(next_to_name) and all(
            word in _LINKING_WORDS or word in TITLE_WORDS for word in words
        ):
            return start, end
    raise NotConfirmed("the job title may belong to someone else")


def _whole_title(text: str, start: int, end: int) -> tuple[int, int]:
    """Extend a title to all of its words.

    "President" must not be taken out of "Vice President", nor "Head of Product" out of
    "Head of Product Marketing": that would be a different, often higher position.
    """
    if beginning := _TITLE_BEGINNING.search(text[:start]):
        start = beginning.start()
    while more := re.match(r"\s+(?:of\s+)?([A-Z][\w-]*)", text[end:]):
        if more[1].lower() not in TITLE_WORDS:
            break
        end += more.end()
    return start, end


def _state_company(text: str, span: tuple[int, int], brand: str) -> list[str]:
    """Return the text if it says itself that the job is at the company.

    Raises:
        NotConfirmed: If it says that the job is elsewhere.
    """
    before, after = text[: span[0]], text[span[1] :]
    more_title = r"(?:\s*(?:,|&|/|and)\s*(?:the\s)?[\w-]+(?:\s[\w-]+)?)?"
    link = r"\s*(?:,|\||\(|[-–—]|@|\bat\b|\bof\b|\bfor\b)\s*(?:the\s)?"
    # Not "Acme customer and CEO", "CEO of Acme customer Phoenix" or "CEO of Acme's partner".
    outsider = r"\s+(?:customers?|clients?|users?|partners?|investors?|resellers?)\b"
    owned = re.search(
        rf"({brand})(?:['’]s?)?(?!{outsider}),?\s+(?:[\w-]+\s+(?:and|&)\s+)?$",
        before,
        re.IGNORECASE,
    )
    named = re.match(rf"{more_title}{link}({brand})(?!['’]|{outsider})", after, re.IGNORECASE)
    for match in (owned, named):
        if match and is_name_like(match[1]):
            return [text]

    elsewhere = re.match(r"\s*(?:,|@|\bat\b|\bof\b)\s*([A-Z][\w-]+)", after)
    if elsewhere and elsewhere[1].lower() not in TITLE_WORDS:
        raise NotConfirmed("the job is at another organisation")
    return []


def _confirm_card(name: str, index: int, page: PageText, brand: str) -> list[str]:
    """Check that a name card is one of the company's own, from what is around it.

    Returns the sentence that says so, or nothing if a heading does.
    """
    headings = page.headings_above(index)
    context = [*headings, (page.url.path or "").replace("-", " ").replace("/", " ")]
    if any(_OTHER_PEOPLE.search(heading) for heading in context):
        raise NotConfirmed("listed among customers, investors or partners")
    if index and re.search(r"^[\"“]|[\"”]$", page.blocks[index - 1].text):
        raise NotConfirmed("quoted in a testimonial")
    if any(_OWN_PEOPLE.fullmatch(heading.strip(" :.!")) for heading in headings):
        return []
    if sentence := _biography_sentence(name, index, page, brand):
        return [sentence]
    raise NotConfirmed("nothing says that the job is at this company")


def _biography_sentence(name: str, index: int, page: PageText, brand: str) -> str | None:
    """Find the sentence under a name card that says the person works here."""
    names = "|".join(re.escape(word) for word in name.split() if len(word) > 2)
    about_them = re.compile(rf"\b(?:{names or re.escape(name)}|he|she|they)\b", re.IGNORECASE)
    works_here = re.compile(
        r"\b(found(s|ed|ing)?|co-?found\w*|start(ed|ing)|launch(ed|ing)|creat(e|ed|ing)|join(s|ed)"
        r"|leads?|led|heads?|runs?|oversees)\b"
        # No comma and no "which uses": the company must be what was founded or joined.
        rf"(?:(?!\b(?:us(?:e|es|ing)|with|which|that|who|from|on)\b)[^.,;:]){{0,60}}?({brand})",
        re.IGNORECASE,
    )
    for block in page.blocks[index + 1 : index + 1 + MAX_BIOGRAPHY_BLOCKS]:
        words = [word.lower() for word in WORD.findall(block.text)]
        is_title = all(word in TITLE_WORDS or word in _LINKING_WORDS for word in words)
        if block.level or (is_person_name(block.text) and not is_title):
            break  # Here begins the text about someone or something else.
        for sentence in sentences(block.text):
            match = works_here.search(sentence)
            if match and about_them.search(sentence) and is_name_like(match[match.lastindex or 0]):
                return sentence
    return None


def is_name_like(brand_text: str) -> bool:
    """Tell "Linear" the company from "linear" the word."""
    return any(character.isupper() or character.isdigit() for character in brand_text)
