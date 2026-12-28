import unittest

from keyword_lens import extract_keywords, tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_keeps_apostrophes(self) -> None:
        self.assertEqual(tokenize("Don't stop, BELIEVING!"), ["don't", "stop", "believing"])


class ExtractKeywordsTests(unittest.TestCase):
    def test_ranks_by_frequency_and_removes_stop_words(self) -> None:
        text = "Cats chase mice. Dogs chase cats, and cats nap."
        result = extract_keywords(text, top_n=3)
        self.assertEqual([item.word for item in result], ["cats", "chase", "dogs"])
        self.assertEqual(result[0].count, 3)
        self.assertEqual(result[0].score, 1.0)

    def test_ties_are_alphabetical(self) -> None:
        result = extract_keywords("banana apple cherry", top_n=3)
        self.assertEqual([item.word for item in result], ["apple", "banana", "cherry"])

    def test_empty_or_stop_word_only_text(self) -> None:
        self.assertEqual(extract_keywords(""), [])
        self.assertEqual(extract_keywords("the and of to"), [])

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            extract_keywords("hello world", top_n=0)
        with self.assertRaises(ValueError):
            extract_keywords("hello world", min_length=0)


if __name__ == "__main__":
    unittest.main()
