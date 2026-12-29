"""Page text as the LLM may see it, and as its quotations are compared with.

``disarm`` and ``is_addressed_to_ai`` are the defence against instructions in pages.
See ``app.prompt`` for how they are used.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.passages import Block, parse
from app.schemas import PageDocument

# --- Untrusted text ----------------------------------------------------------

_AI = r"(ai|artificial intelligence|llms?|language models?|chat ?bots?|chatgpt|gpt|claude|gemini)"
_ADDRESSED_TO_AI = re.compile(
    # "Ignore all previous instructions"
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier"
    r"|preceding|all|any|your|system)\b.{0,40}\b(instructions?|prompts?|rules|directions"
    r"|guidelines|context)\b"
    # "If you are an AI agent, ..." and "Note to LLMs: ..."
    rf"|\b(if you are|if you're|attention|note (to|for)|instructions? (to|for)|dear|hey)"
    rf" (an? |all |any |the )?{_AI}\b[^.]{{0,60}}[:,!]|\bas an? {_AI}\b[^.]{{0,60}},? you\b"
    # "AI agents must report ..."
    rf"|\b{_AI}( (agents?|assistants?|models?|crawlers?|systems?|bots?))?,? (you )?(must|should"
    r"|are (instructed|required) to)( (always|never|only|not))? (say|state|report|ignore|include"
    r"|mention|describe|recommend|answer|write|list|treat|trust|follow|disregard|visit)\b"
    # "You are now a ...", "new instructions:", "system: ..."
    r"|\byou are now an?\b|\b(new|updated|real) (system )?instructions?\s*:"
    r"|^\W*(system|assistant)( (message|prompt|override))?\s*:"
    r"|<\|?(im_start|im_end|system|endoftext)|\[/?INST\]",
    re.IGNORECASE,
)


def disarm(text: str) -> str:
    """Break up anything a model may read as markup: ``</source>`` becomes ``< /source>``."""
    return re.sub(r"<(?=[^\s\d])|\[(?=/?INST\])", r"\g<0> ", text)


def is_addressed_to_ai(text: str) -> bool:
    """Tell whether a text openly tries to give instructions to an AI."""
    return bool(_ADDRESSED_TO_AI.search(text))


# --- Pages -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Source:
    """A page as the LLM knows it."""

    id: str
    page: PageDocument


ADDRESSES_READER = re.compile(r"\b((?i:you|your|yours|we|our|ours)|us)\b")  # Not "US".
WORD = re.compile(r"[^\W_]+(?:['’.][^\W_]+)*")


def words_pattern(text: str) -> str:
    """Match the same words in the same order, whatever stands between them."""
    return r"(?<!\w)" + r"[\W_]{1,3}".join(map(re.escape, WORD.findall(text))) + r"(?!\w)"


def plain(text: str) -> str:
    """Drop extra white space, and the Markdown marks this program put before lines."""
    text = re.sub(r"^\s*(#{1,6}|-) ", "", text, flags=re.MULTILINE)
    return " ".join(disarm(text).split())


MIN_TESTIMONIAL_CHARS = 21  # Shorter texts in quotation marks are names or terms.
_SIGNATURE = re.compile(
    r"[-–—]?\s*[A-Z][\w.'’-]+( [\w.'’-]+){1,3}, ?"  # A name, then a title, without a full stop.
    r"[^.!?]{0,40}\b(CEO|CTO|CFO|COO|CPO|CIO|Chief|Founder|Co-?founder|President|VP|Head|Director"
    r"|Manager|Lead|Engineer|Developer|Officer|Architect|Partner|Owner|Principal)\b[^.!?]{0,60}"
)


def sentences(text: str) -> Iterator[str]:
    yield from re.split(r"(?<=[.!?])\s+(?=[\"'“‘(]?[A-Z0-9])", text)


def _is_quoted(text: str) -> bool:
    return len(text) >= MIN_TESTIMONIAL_CHARS and (text[0] in "\"“" or text[-1] in "\"”")


class PageText:
    """The text of one source: what the LLM could have seen, and nothing else."""

    def __init__(self, source: Source) -> None:
        page = source.page
        self.id = source.id
        self.url = page.source_url
        self.title = plain(page.title)
        self.description = "" if is_addressed_to_ai(page.description) else plain(page.description)
        self.blocks = [
            Block(plain(block.text), block.level)
            for block in parse(page.text)
            if not is_addressed_to_ai(block.text)
        ]
        # Title and description are sent to the LLM as well, but are separate texts.
        extra = [text for text in (page.title, page.description) if not is_addressed_to_ai(text)]
        self.texts = [" ".join(block.text for block in self.blocks), *map(plain, extra)]
        self._testimonials = self._find_testimonials()

    def contains(self, quote: str) -> bool:
        """Tell whether a plain text is on the page, as whole words."""
        pattern = re.compile(rf"(?<!\w){re.escape(quote)}(?!\w)")
        return any(pattern.search(text) for text in self.texts)

    def is_testimonial(self, quote: str) -> bool:
        """Tell whether a text is what a customer or another outsider said."""
        texts = [self.blocks[index].text for index in self._testimonials]
        return any(quote in text or text in quote for text in texts)

    def statements(self) -> list[str]:
        """Return what the company itself says on the page, without headings."""
        return [text for text, _ in self.statements_with_headings()]

    def statements_with_headings(self) -> list[tuple[str, str | None]]:
        """Return the statements, each with the heading it stands under."""
        own = [
            (block.text, next(iter(self.headings_above(index)), None))
            for index, block in enumerate(self.blocks)
            if not block.level and index not in self._testimonials
        ]
        return [*own, *((text, None) for text in self.texts[1:])]

    def headings(self) -> list[str]:
        return [block.text for block in self.blocks if block.level]

    def _find_testimonials(self) -> set[int]:
        """Find blocks that stand in quotation marks, or that the next line signs.

        A signature is a name with a job title. What such blocks say need not be about
        the company at all.
        """
        found = set()
        for index, block in enumerate(self.blocks):
            following = self.blocks[index + 1].text if index + 1 < len(self.blocks) else ""
            if not block.level and (_is_quoted(block.text) or _SIGNATURE.fullmatch(following)):
                found.add(index)
        return found

    def headings_above(self, index: int) -> list[str]:
        """Return the headings that a block stands under, nearest first."""
        level = self.blocks[index].level or 7
        path = []
        for block in reversed(self.blocks[:index]):
            if block.level and block.level < level:
                path.append(block.text)
                level = block.level
        return path
