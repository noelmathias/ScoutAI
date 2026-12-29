"""Splitting text into passages, and choosing the most useful ones for a budget.

Used twice: when preparing pages, to limit what is kept of a company's website, and
when building a prompt, to limit what is sent to the LLM.
"""

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

MAX_PASSAGE_TOKENS = 200  # Up to twice as much if there is no good place to split.
REPEAT_PAGE_PENALTY = 15  # Per passage already chosen from the page, for balance.

# Control characters and invisible ones, which can hide or disguise text.
_INVISIBLE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    "\ufeff\U000e0000-\U000e007f]"
)
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)+")
_TOKEN_PIECE = re.compile(r"[A-Za-z]{1,8}|[0-9]|[!-/:-@\[-`{-~]|\n+")

# --- Text --------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Estimate how many LLM tokens a text takes, without a tokenizer.

    Counts word pieces, digits, symbols and line breaks, and half of all non-ASCII
    characters. On samples of real pages this was between 2% below and 22% above
    the count of the default model, qwen3.5:4b. Four characters per token, the
    usual rule, was up to 42% below.
    """
    pieces = sum(1 for _ in _TOKEN_PIECE.finditer(text))
    non_ascii = len(text) - len(text.encode("ascii", "ignore"))
    return math.ceil(pieces + non_ascii / 2)


def clean_text(text: str) -> str:
    """Collapse whitespace and drop invisible characters."""
    text = " ".join(_INVISIBLE.sub("", text).split())
    return re.sub(r" ([.,;:!?)])", r"\1", text)


def fingerprint(text: str) -> str:
    """Reduce text to its letters and digits, to compare it regardless of layout."""
    return re.sub(r"[\W_]+", "", text).lower()


# --- Usefulness --------------------------------------------------------------

_ESSENTIAL = re.compile(
    r"\b(co-?founders?|founders?|founded by|ceo|cto|cfo|coo|chief \w+ officer|general counsel"
    r"|(leadership|executive|management) team|board of directors)\b|linkedin\.com/in/",
    re.IGNORECASE,
)
_ROLE = re.compile(
    r"\b(president|vp|vice president|head of|managing director|chair(man|woman|person)?)\b",
    re.IGNORECASE,
)
_OVERVIEW = re.compile(
    r"\b(is (a|an|the)|we (are|build|help|make|provide|offer)|our mission|founded in"
    r"|headquartered|platform (for|that|to)|helps?|enables?)\b",
    re.IGNORECASE,
)
_AUDIENCE = re.compile(
    r"\b((used|trusted|loved) by|(built|designed|made) for|customers?|developers?|teams?"
    r"|startups?|enterprises?|business(es)?|companies|organi[sz]ations|agencies|industr(y|ies))\b",
    re.IGNORECASE,
)


def is_essential(text: str) -> bool:
    """Tell whether a text may name the company's leaders or contact details."""
    return bool(_ESSENTIAL.search(text) or EMAIL.search(text))


def names_job(text: str) -> bool:
    """Tell whether a text has the title of a founder, an executive or a head of something."""
    return bool(_ESSENTIAL.search(text) or _ROLE.search(text))


# --- Passages ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Block:
    """A heading (level 1 to 6), or a paragraph, list item or table row (level 0)."""

    text: str
    level: int = 0


@dataclass(slots=True, eq=False)
class Passage:
    """Consecutive text under one heading, kept or left out as a whole."""

    page: int
    headings: tuple[tuple[int, Block], ...]  # The heading path, with positions.
    is_first: bool
    blocks: list[Block] = field(default_factory=list)
    tokens: int = 0  # Without headings, which may be shared with other passages.

    def add(self, block: Block) -> None:
        self.blocks.append(block)
        self.tokens += estimate_tokens(f"{block.text}\n\n")

    @property
    def text(self) -> str:
        return " ".join([*(h.text for _, h in self.headings[-1:]), *(b.text for b in self.blocks)])

    def cost(self, written: set[int]) -> int:
        """Return the tokens this adds to a page that already has some headings."""
        return self.tokens + sum(
            estimate_tokens(f"###### {heading.text}\n\n")
            for position, heading in self.headings
            if position not in written
        )

    def score(self, page_relevance: int) -> float:
        text = self.text
        return (
            100 * is_essential(text)
            + 40 * self.is_first
            + 30 * bool(_OVERVIEW.search(text))
            + 25 * bool(_AUDIENCE.search(text))
            + 20 * bool(_ROLE.search(text))
            + page_relevance
        )


def split_into_passages(page: int, blocks: Sequence[Block]) -> list[Passage]:
    """Group blocks under their headings, splitting long sections.

    A split preferably happens after a full paragraph, so that a name or job title
    is not separated from the text that follows it.
    """
    passages: list[Passage] = []
    path: list[tuple[int, Block]] = []
    current: Passage | None = None
    for position, block in enumerate(_split_long_blocks(blocks)):
        if block.level:
            path = [(p, h) for p, h in path if h.level < block.level] + [(position, block)]
            current = None
            continue
        if (
            current is None
            or (current.tokens >= MAX_PASSAGE_TOKENS and len(current.blocks[-1].text) >= 80)
            or current.tokens + estimate_tokens(block.text) > 2 * MAX_PASSAGE_TOKENS
        ):
            current = Passage(page, tuple(path), is_first=not passages)
            passages.append(current)
        current.add(block)
    return passages


# At most one token per character, split between words where possible.
_SHORT_PIECE = re.compile(rf".{{1,{MAX_PASSAGE_TOKENS}}}(?:\s|$)|.{{1,{MAX_PASSAGE_TOKENS}}}")


def _split_long_blocks(blocks: Sequence[Block]) -> Iterator[Block]:
    """Split blocks that are longer than a passage, between sentences if possible."""
    for block in blocks:
        if block.level or estimate_tokens(block.text) <= MAX_PASSAGE_TOKENS:
            yield block
        else:
            part = ""
            for sentence in re.split(r"(?<=[.!?]) ", block.text):
                for piece in _SHORT_PIECE.findall(sentence):
                    if part and estimate_tokens(f"{part} {piece}") > MAX_PASSAGE_TOKENS:
                        yield Block(part)
                        part = ""
                    part = f"{part} {piece}".strip()
            yield Block(part)


def choose_passages(
    passages: Sequence[Passage],
    relevance: Sequence[int],
    header_tokens: Sequence[int],
    page_limit: int,
    total_limit: int,
) -> list[Passage]:
    """Pick the most useful passages that fit the limits, in their original order.

    ``relevance`` and ``header_tokens`` have one entry per page. A page's header,
    such as its title, is paid for with the first passage chosen from it.
    """
    chosen: set[Passage] = set()
    total_left = total_limit
    page_left = [page_limit] * len(relevance)
    header = list(header_tokens)
    written: list[set[int]] = [set() for _ in relevance]
    # Best first per page, so only the front of each queue needs to be compared.
    queues: list[list[tuple[float, Passage]]] = [[] for _ in relevance]
    for passage in passages:
        queues[passage.page].append((passage.score(relevance[passage.page]), passage))
    for queue in queues:
        queue.reverse()  # Of equally useful passages, the earlier one goes first.
        queue.sort(key=lambda item: item[0])

    while any(queues):
        page = max(
            (index for index, queue in enumerate(queues) if queue),
            key=lambda index: queues[index][-1][0],
        )
        _, passage = queues[page].pop()
        cost = passage.cost(written[page]) + header[page]
        if cost > min(page_left[page], total_left):
            continue
        chosen.add(passage)
        page_left[page] -= cost
        total_left -= cost
        header[page] = 0
        written[page].update(position for position, _ in passage.headings)
        queues[page] = [(score - REPEAT_PAGE_PENALTY, other) for score, other in queues[page]]
    return [passage for passage in passages if passage in chosen]


def render(passages: Sequence[Passage]) -> str:
    """Write passages of one page as Markdown, repeating no heading."""
    lines: list[str] = []
    written: set[int] = set()
    for passage in passages:
        for position, heading in passage.headings:
            if position not in written:
                written.add(position)
                lines.append(f"{'#' * heading.level} {heading.text}")
        lines.extend(block.text for block in passage.blocks)
    return "\n\n".join(lines)


def parse(markdown: str) -> list[Block]:
    """Read back the blocks of a text written by ``render``."""
    blocks = []
    for line in filter(None, markdown.split("\n\n")):
        match = re.fullmatch(r"(#{1,6}) (.+)", line, re.DOTALL)
        blocks.append(Block(match[2], len(match[1])) if match else Block(line))
    return blocks
