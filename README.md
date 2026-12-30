# Keyword Lens

A tiny, dependency-free keyword extractor for English text. Paste in a
paragraph and Keyword Lens ranks the words that carry the topic, ignoring
common stop words such as "the", "and", and "of".

**Live demo:** https://huggingface.co/spaces/ashleyiley889/keyword-lens

## Why this project?

Keyword extraction is a friendly first step into natural language processing:
the whole algorithm fits in one readable Python file, needs no downloads or
API keys, and still produces genuinely useful output for notes, articles, and
dataset exploration.

## Quick start

Requires Python 3.10 or newer. There is nothing to install.

```bash
python keyword_lens.py "Cats chase mice. Dogs chase cats, and cats nap."
```

Output (word, count, normalized score):

```text
cats	3	1.00
chase	2	0.67
dogs	1	0.33
mice	1	0.33
nap	1	0.33
```

Rank two-word phrases alongside single words with `--bigrams`:

```bash
python keyword_lens.py --bigrams --top 5 \
  "Machine learning models learn from data. Machine learning models improve with more data."
```

Compare several documents with `--tfidf` to surface each document's
distinctive words instead of the words they all share:

```bash
python keyword_lens.py --tfidf --top 3 \
  "Cats sleep all day. Cats nap in warm places." \
  "Dogs bark all day. Dogs run in open fields."
```

Read from standard input and emit JSON instead:

```bash
echo "Data pipelines move data. Clean data makes better models." \
  | python keyword_lens.py --top 5 --json
```

## Use it as a library

```python
from keyword_lens import extract_keywords

for keyword in extract_keywords("Models learn from data. Better data, better models."):
    print(keyword.word, keyword.count, keyword.score)
```

## How it works (v0.2)

1. Lowercase the text and split it into word tokens.
2. Drop short tokens and a built-in list of English stop words.
3. Rank the remaining words by frequency; ties break alphabetically so the
   output is deterministic.
4. Normalize each score by the highest count, giving a value between 0 and 1.
5. With `--bigrams`, adjacent pairs of meaningful words join the same ranking.
   Phrases never cross a sentence boundary.
6. With `--tfidf`, each word is scored by its frequency in its own document
   times a smoothed inverse document frequency, so shared words sink and
   distinctive words rise.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- **v0.1:** frequency ranking, CLI, JSON output, tests, web demo.
- **v0.2 (current):** two-word phrases (bigrams) and a TF-IDF mode for multiple documents.
- **v0.3:** batch mode for CSV files with a summary report.
- **v0.4:** evaluation notes comparing the modes on a small public dataset.

## License

MIT. See [LICENSE](LICENSE).
