"""Finding approved phrases in free text, word by word.

An overview is written freely, so it cannot be compared as a whole. Instead, every gold
claim lists the phrases that express it, and this module looks for them. It also returns
what no phrase explains. That way, an overview is judged claim by claim, in both
directions: which known facts it states, and which statements the benchmark lacks.

Whether a phrase is denied is decided by lists of words, and not by grammar. This is a
heuristic. It misses "storage is not included", for example, and gives no credit for "no
limits: storage and more".
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.evaluation.normalize import text_key

GAP = " ... "  # In a phrase: other words of the same sentence may stand here.

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[^a-z])")
_WORD = re.compile(r"\w+(?:['.-]\w+)*")
_WORD_PART = re.compile(r"\w+")
# "not only" confirms what follows, and the "no" of "no-code" belongs to that word.
_NOT_ONLY = re.compile(r"\b(?:not|\w+n't)\s+(?:only|just|merely|simply|solely)\b")
_NEGATION = re.compile(
    r"\b(?:not|no|never|without|cannot|neither|nor|none|\w+n't|lack(?:s|ed|ing)?|missing"
    r"|exclud(?:e|es|ed|ing)|except|instead of|rather than|fail(?:s|ed)? to|unable to)\b(?!-)"
)
# "Not only lacks A but also B" denies both, so this "but" is no contrast.
_NOT_ONLY_LACKS = re.compile(
    rf"{_NOT_ONLY.pattern}(\s+(?:lack|exclude|fail)(?:s|ed|ing)?\b.*?)\bbut\b(?:\s+also\b)?"
)
# A negation holds for a whole list, across commas, "and" and "or". It ends with a contrast, or
# where a new statement starts: at a pronoun, or at a verb close to the comma or "and". A verb
# that is not listed does not end it, because unearned credit is worse than missing credit.
_PRONOUN = "it|they|we|you"
_VERB = (
    "is|are|has|can|will|does|offers|provides|gives|gets|lets|helps|enables|allows|includes"
    "|supports|makes|uses|builds|creates|delivers|combines|sends|runs|handles|manages|connects"
    "|integrates|automates|simplifies|covers|keeps|serves"
)
_OTHER_WORD = r"(?:(?!(?:and|or|nor|that|which)\b)[\w'.-]+\s+)"
_NEGATION_END = re.compile(
    r";|\b(?:but|however|yet|though|although|while|whereas)\b"
    rf"|(?:,\s*(?:(?:and|then)\s+)?|\band\s+){_OTHER_WORD}{{0,2}}(?:{_PRONOUN}|{_VERB})\b"
    # "Get" and "have" need a subject: "teams get". In "doesn't offer A and get B", both are denied.
    rf"|(?:,\s*(?:(?:and|then)\s+)?|\band\s+)(?!also\b){_OTHER_WORD}{{1,2}}(?:get|have)\b"
    # A colon needs a new statement after it. In "none of these: A, B", it introduces the list.
    rf"|:\s*(?:(?:{_PRONOUN})\b|{_OTHER_WORD}{{1,2}}(?:{_VERB}|get|have)\b)"
)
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

    Each claim is a list of phrases; one of them is enough. A phrase does not count if it is
    denied. ``names`` are ignored: the company's own name is not a statement.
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
        for confirmation in _NOT_ONLY.finditer(sentence):
            covered[slice(*confirmation.span())] = [True] * len(confirmation[0])
        for index, alternatives in enumerate(patterns):
            for match in (m for pattern in alternatives for m in pattern.finditer(sentence)):
                if _is_denied(sentence[: match.start(len(match.groups()))]):
                    continue
                found.add(index)
                for group in range(1, len(match.groups()) + 1):
                    start, end = match.span(group)
                    covered[start:end] = [True] * (end - start)
        unexplained += _fragments(sentence, covered, ignored)
    return Reading(sorted(found), unexplained)


def _is_denied(before: str) -> bool:
    """Tell whether the words before a phrase, in the same sentence, deny it."""
    before = _NOT_ONLY.sub("", _NOT_ONLY_LACKS.sub(r"\1and", before))
    return any(
        not _NEGATION_END.search(before, negation.end())
        for negation in _NEGATION.finditer(before)
    )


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
