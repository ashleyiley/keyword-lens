"""Keyword Lens: a tiny, dependency-free keyword extractor.

Version 0.1 ranks single words by frequency after removing common English
stop words. It is intentionally small and readable for beginners.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass

STOP_WORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by could did do does doing down
    during each few for from further had has have having he her here hers
    herself him himself his how i if in into is it its itself me more most
    my myself no nor not now of off on once only or other our ours ourselves
    out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with you
    your yours yourself yourselves
    """.split()
)

WORD_RE = re.compile(r"[a-z][a-z'-]*[a-z]|[a-z]")


@dataclass(frozen=True)
class Keyword:
    """One extracted keyword with its score."""

    word: str
    count: int
    score: float


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens from *text*."""
    return WORD_RE.findall(text.lower())


def extract_keywords(text: str, top_n: int = 10, min_length: int = 3) -> list[Keyword]:
    """Extract the most frequent meaningful words from *text*.

    Ties are broken alphabetically so results are deterministic.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    if min_length < 1:
        raise ValueError("min_length must be at least 1")

    words = [
        word.strip("'-")
        for word in tokenize(text)
        if len(word.strip("'-")) >= min_length and word.strip("'-") not in STOP_WORDS
    ]
    counts = Counter(words)
    if not counts:
        return []

    highest = max(counts.values())
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        Keyword(word=word, count=count, score=round(count / highest, 4))
        for word, count in ranked[:top_n]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract keywords from English text.")
    parser.add_argument("text", nargs="?", help="Text to analyze. Reads stdin if omitted.")
    parser.add_argument("--top", type=int, default=10, help="How many keywords to return.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of plain text.")
    args = parser.parse_args(argv)

    text = args.text if args.text is not None else sys.stdin.read()
    keywords = extract_keywords(text, top_n=args.top)

    if args.json:
        print(json.dumps([asdict(keyword) for keyword in keywords], indent=2))
    else:
        for keyword in keywords:
            print(f"{keyword.word}\t{keyword.count}\t{keyword.score:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
