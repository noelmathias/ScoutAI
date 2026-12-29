"""Finding approved phrases in free text, word by word.

An overview is written freely, so it cannot be compared as a whole. Instead, every gold
claim lists the phrases that express it, and this module looks for them. It also returns
what no phrase explains. That way, an overview is judged claim by claim, in both
directions: which known facts it states, and which statements nobody has verified.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.evaluation.normalize import text_key

GAP = " ... "  # In a phrase: other words of the same sentence may stand here.

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[^a-z])")
_WORD = re.compile(r"\w+(?:['.-]\w+)*")
_WORD_PART = re.compile(r"\w+")
_NEGATION = re.compile(r"\b(?:not|no|never|without|cannot|neither|nor|\w+n't)\b[^,;:]*$")
_BREAK = re.compile(r"[,;:()]|\b(?:and|or|plus)\b")

# Words that connect a sentence, or say as little as "it offers a platform for teams".
_UNINFORMATIVE = frozenset(
    "and or but plus a an the this that these those it its they their them he she his her we our"
    " you your who which whose what where when while as at by for from in into of on onto over"
    " through to under up via with within across is are was were be been being has have had do"
    " does can will may also all any both each every more most other such so than then offer"
    " offers offering provide provides providing help helps helping enable enables enabling allow"
    " allows allowing let lets letting give gives giving include includes including feature"
    " features featuring support supports supporting make makes making use uses used using build"
    " builds building built create creates creating work works working serve serves serving"
    " combine combines combining deliver delivers delivering platform platforms company companies"
    " product products tool tools service services solution solutions software system systems team"
    " teams user users customer customers people organization organizations organisation"
    " organisations business businesses".split()
)


@dataclass(frozen=True, slots=True)
class Reading:
    """What a text says, in terms of the phrases that were looked for."""

    found: list[int]  # Positions of the claims whose phrases occur.
    unexplained: list[str]  # Everything informative that no phrase covers.


def contains_phrase(text: str, phrase: str) -> bool:
    """Tell whether a text has the words of a phrase, in this order and as whole words."""
    return _pattern(phrase).search(text_key(text)) is not None


def read_claims(text: str, claims: Sequence[Sequence[str]], names: Iterable[str] = ()) -> Reading:
    """Find out which claims a text makes, and what else it says.

    Each claim is a list of phrases; one of them is enough. A phrase does not count after
    a negation. ``names`` are ignored: the company's own name is not a statement.
    """
    patterns = [[_pattern(phrase) for phrase in phrases] for phrases in claims]
    ignored = _UNINFORMATIVE | {
        word for name in names for word in _WORD.findall(text_key(name))
    }
    found: set[int] = set()
    unexplained: list[str] = []
    for sentence in _SENTENCE_END.split(" ".join(text.split())):
        sentence = text_key(sentence)
        covered = [False] * len(sentence)
        for index, alternatives in enumerate(patterns):
            for match in (m for pattern in alternatives for m in pattern.finditer(sentence)):
                if _NEGATION.search(sentence[: match.start()]):
                    continue
                found.add(index)
                for group in range(1, len(match.groups()) + 1):
                    start, end = match.span(group)
                    covered[start:end] = [True] * (end - start)
        unexplained += _fragments(sentence, covered, ignored)
    return Reading(sorted(found), unexplained)


def _pattern(phrase: str) -> re.Pattern[str]:
    """Compile a phrase. Between its words may be anything but letters and digits."""
    parts = [_WORD_PART.findall(text_key(part)) for part in phrase.split(GAP)]
    return re.compile(
        ".*?".join(
            r"(?<!\w)(" + r"\W+".join(map(re.escape, words)) + r")(?!\w)"
            for words in parts
            if words
        )
        or r"(?!)"
    )


def _fragments(sentence: str, covered: list[bool], ignored: frozenset[str]) -> list[str]:
    """Return the informative words that are not covered, together where they belong together.

    A comma, "and", "or" and covered words separate one statement from the next.
    """
    fragments: list[tuple[int, int]] = []
    for word in _WORD.finditer(sentence):
        if all(covered[slice(*word.span())]) or word[0].removesuffix("'s") in ignored:
            continue
        if fragments:
            start, end = fragments[-1]
            between = slice(end, word.start())
            if not any(covered[between]) and not _BREAK.search(sentence[between]):
                fragments[-1] = (start, word.end())
                continue
        fragments.append(word.span())
    return [sentence[start:end] for start, end in fragments]
