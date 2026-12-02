import unittest
from models.ngram import NGramModel


class TestNGramModel(unittest.TestCase):
    def setUp(self):
        self.model = NGramModel(n=3)
        self.model.train(["for", "i", "in", "range"] * 2)

    # Frequency counts should reflect the training data.
    def test_training_counts(self):
        self.assertEqual(self.model.counts[("i", "in")]["range"], 2)

    # "range" is correct given the context
    def test_prediction(self):
        self.assertEqual(self.model.predict(["i", "in"]), "range")

    # Unseen contexts should use shorter contexts in the vocublary
    def test_backoff(self):
        self.assertEqual(self.model.predict(["unknown", "in"]), "range")

    # Check vocabulary should be "for", "i", "in", "range", "<UNK>" after setUp()
    def test_vocabulary(self):
        self.assertEqual(
            self.model.vocabulary,
            {"for", "i", "in", "range", "<UNK>"},
        )

    # Unseen combinations should have nonzero probability
    def test_smoothing(self):
        self.assertGreater(self.model.probability("for", ["i", "in"]), 0)

    # Out of vocabulary tokens are given baseline probability and are mapped to <UNK>
    def test_unknown_token(self):
        self.assertGreater(self.model.probability("unseen", ["i", "in"]), 0)

    # The sum of probabilities for all tokens given a context should always be 1
    def test_probability_distribution(self):
        total = sum(
            self.model.probability(token, ["i", "in"])
            for token in self.model.vocabulary
        )

        self.assertAlmostEqual(total, 1.0)

    # Should predict the most frequent token without context
    def test_unigram(self):
        model = NGramModel(n=1)
        model.train(["a", "a", "a"])

        self.assertEqual(model.predict([]), "a")

    # Created n-grams should not be created across separate training sequences,
    def test_multiple_training_sequences(self):
        model = NGramModel(n=2)
        model.train(["a", "b"])
        model.train(["c", "d"])

        self.assertEqual(
            model.counts[("b",)]["c"], 0
        )  # b leading c shouldn't exist, they are from different sequences

    # Contexts longer than n-1 should be truncated to n-1
    def test_variable_order(self):
        self.assertEqual(
            self.model.get_context(["for", "i"], n=2),
            ("i",),
        )

    # Invalid configurations such as exceeding the model's maximum order should raise ValueError
    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            self.model.predict(["i", "in"], n=4)

    # Untrained models are handled properly, returning None for predictions
    def test_empty_model(self):
        model = NGramModel()

        self.assertIsNone(model.predict([]))

    # N-gram order must be positive
    def test_invalid_n(self):
        with self.assertRaises(ValueError):
            NGramModel(n=0)

    # Smoothing parameter must be positive
    def test_invalid_alpha(self):
        with self.assertRaises(ValueError):
            NGramModel(alpha=0)


if __name__ == "__main__":
    unittest.main()
