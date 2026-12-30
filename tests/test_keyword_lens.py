import unittest

from keyword_lens import extract_keywords, extract_keywords_tfidf, tokenize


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

    def test_bigrams_rank_alongside_words(self) -> None:
        text = "Machine learning models learn. Machine learning works."
        result = extract_keywords(text, top_n=5, include_bigrams=True)
        phrases = {item.word: item.count for item in result}
        self.assertEqual(phrases["machine learning"], 2)
        self.assertEqual(phrases["machine"], 2)

    def test_bigrams_do_not_cross_sentence_boundaries(self) -> None:
        text = "Models learn from data. Machine learning needs data."
        result = extract_keywords(text, top_n=20, include_bigrams=True)
        phrases = {item.word for item in result if " " in item.word}
        self.assertIn("machine learning", phrases)
        self.assertNotIn("data machine", phrases)

    def test_bigrams_off_by_default(self) -> None:
        result = extract_keywords("machine learning machine learning", top_n=5)
        self.assertTrue(all(" " not in item.word for item in result))


class TfidfTests(unittest.TestCase):
    def test_distinctive_words_outrank_shared_words(self) -> None:
        documents = [
            "Cats sleep all day. Cats nap.",
            "Dogs bark all day. Dogs run.",
        ]
        first, second = extract_keywords_tfidf(documents, top_n=10)
        self.assertEqual(first[0].word, "cats")
        self.assertEqual(second[0].word, "dogs")
        # "day" appears in both documents, so TF-IDF pushes it down.
        shared = next(item for item in first if item.word == "day")
        self.assertLess(shared.score, first[0].score)

    def test_one_result_list_per_document(self) -> None:
        results = extract_keywords_tfidf(["alpha beta", "gamma delta", "the and of"])
        self.assertEqual(len(results), 3)
        self.assertEqual(results[2], [])

    def test_needs_at_least_two_documents(self) -> None:
        with self.assertRaises(ValueError):
            extract_keywords_tfidf(["only one document here"])


if __name__ == "__main__":
    unittest.main()
