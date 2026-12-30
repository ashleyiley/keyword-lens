"""Keyword Lens: a tiny, dependency-free keyword extractor.

Version 0.2 adds two-word phrases (bigrams) and a TF-IDF mode that ranks
the distinctive words of each document in a small collection. It is
intentionally small and readable for beginners.
"""

from __future__ import annotations

import argparse
import json
import math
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
    """One extracted keyword (or two-word phrase) with its score."""

    word: str
    count: int
    score: float


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens from *text*."""
    return WORD_RE.findall(text.lower())


def _meaningful_words(text: str, min_length: int) -> list[str]:
    return [
        word
        for word in (token.strip("'-") for token in tokenize(text))
        if len(word) >= min_length and word not in STOP_WORDS
    ]


def _validate(top_n: int, min_length: int) -> None:
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    if min_length < 1:
        raise ValueError("min_length must be at least 1")


def extract_keywords(
    text: str,
    top_n: int = 10,
    min_length: int = 3,
    include_bigrams: bool = False,
) -> list[Keyword]:
    """Extract the most frequent meaningful words from *text*.

    With ``include_bigrams=True``, adjacent pairs of meaningful words
    (two-word phrases such as "machine learning") compete in the same
    ranking. Ties are broken alphabetically so results are deterministic.
    """
    _validate(top_n, min_length)

    words = _meaningful_words(text, min_length)
    counts: Counter[str] = Counter(words)
    if include_bigrams:
        # Build phrases within each sentence only, so the last word of
        # one sentence never pairs with the first word of the next.
        for sentence in re.split(r"[.!?;\n]+", text):
            sentence_words = _meaningful_words(sentence, min_length)
            counts.update(
                f"{first} {second}"
                for first, second in zip(sentence_words, sentence_words[1:])
            )
    if not counts:
        return []

    highest = max(counts.values())
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        Keyword(word=word, count=count, score=round(count / highest, 4))
        for word, count in ranked[:top_n]
    ]


def extract_keywords_tfidf(
    documents: list[str], top_n: int = 10, min_length: int = 3
) -> list[list[Keyword]]:
    """Rank each document's distinctive words with TF-IDF.

    A word scores highly when it is frequent in its own document (term
    frequency) but rare across the other documents (inverse document
    frequency), so words shared by every document sink in the ranking.
    Returns one ranked list per input document, in input order.
    """
    _validate(top_n, min_length)
    if len(documents) < 2:
        raise ValueError("TF-IDF needs at least two documents to compare")

    doc_words = [_meaningful_words(document, min_length) for document in documents]
    doc_counts = [Counter(words) for words in doc_words]
    document_frequency: Counter[str] = Counter()
    for counts in doc_counts:
        document_frequency.update(counts.keys())

    total = len(documents)
    results: list[list[Keyword]] = []
    for words, counts in zip(doc_words, doc_counts):
        if not counts:
            results.append([])
            continue
        scored = []
        for word, count in counts.items():
            term_frequency = count / len(words)
            # Smoothed IDF: log((1 + N) / (1 + df)) + 1, always positive.
            inverse_document_frequency = (
                math.log((1 + total) / (1 + document_frequency[word])) + 1
            )
            scored.append(
                Keyword(
                    word=word,
                    count=count,
                    score=round(term_frequency * inverse_document_frequency, 4),
                )
            )
        scored.sort(key=lambda item: (-item.score, item.word))
        results.append(scored[:top_n])
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract keywords from English text.")
    parser.add_argument(
        "text",
        nargs="*",
        help="Text to analyze. With --tfidf, pass two or more documents. "
        "Reads stdin if omitted.",
    )
    parser.add_argument("--top", type=int, default=10, help="How many keywords to return.")
    parser.add_argument(
        "--bigrams",
        action="store_true",
        help="Also rank two-word phrases, e.g. 'machine learning'.",
    )
    parser.add_argument(
        "--tfidf",
        action="store_true",
        help="Rank distinctive words per document with TF-IDF "
        "(needs at least two document arguments).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON instead of plain text.")
    args = parser.parse_args(argv)

    if args.tfidf:
        if len(args.text) < 2:
            parser.error("--tfidf needs at least two document arguments")
        per_document = extract_keywords_tfidf(args.text, top_n=args.top)
        if args.json:
            print(
                json.dumps(
                    [[asdict(keyword) for keyword in keywords] for keywords in per_document],
                    indent=2,
                )
            )
        else:
            for index, keywords in enumerate(per_document, start=1):
                print(f"Document {index}:")
                for keyword in keywords:
                    print(f"{keyword.word}\t{keyword.count}\t{keyword.score:.4f}")
        return 0

    text = " ".join(args.text) if args.text else sys.stdin.read()
    keywords = extract_keywords(text, top_n=args.top, include_bigrams=args.bigrams)

    if args.json:
        print(json.dumps([asdict(keyword) for keyword in keywords], indent=2))
    else:
        for keyword in keywords:
            print(f"{keyword.word}\t{keyword.count}\t{keyword.score:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
