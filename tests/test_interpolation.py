import unittest

from models.word_ngram import WordNGramModel


class TestInterpolation(unittest.TestCase):
    def setUp(self):
        self.model = WordNGramModel(n=3)

    # An untrained model should return None when using interpolation
    def test_empty_model(self):
        self.assertIsNone(self.model.predict_interpolated([]))

    # Unigram prediction should simply return the most frequently occurring word
    def test_unigram(self):
        self.model.counts[()].update({"result": 10, "value": 5})

        self.assertEqual(
            self.model.predict_interpolated([], n=1),
            "result",
        )

    # Predictions should start with the given prefix regardless of their interpolated probabilities
    def test_prefix(self):
        self.model.counts[()].update({"value": 10, "result": 2})

        self.assertEqual(
            self.model.predict_interpolated([], prefix="res"),
            "result",
        )

    # Return None when no words in the model start with the given prefix
    def test_unknown_prefix(self):
        self.model.counts[()]["result"] = 10

        self.assertIsNone(self.model.predict_interpolated([], prefix="xyz"))

    # Only valid identifiers should be considered for prediction even if other tokens occur more frequently
    def test_identifier_filter(self):
        self.model.counts[()].update({"<NEWLINE>": 100, "=": 50, "value": 5})

        self.assertEqual(
            self.model.predict_interpolated([]),
            "value",
        )

    # Interpolation should allow more frequently observed contexts to influence predictions made from sparse contexts
    def test_sparse_context(self):
        self.model.counts[()].update({"range": 100, "items": 10})

        self.model.counts[("in",)].update({"range": 1, "items": 2})

        # Without interpolation we would just use the most frequent word in the longest context
        self.assertEqual(
            self.model.predict_word(["in"]),
            "items",
        )

        self.assertEqual(
            self.model.predict_interpolated(["in"], k=5),
            "range",
        )

    # Longer contexts should have more influence when they have been observed sufficiently frequently
    def test_frequent_context(self):
        self.model.counts[()].update({"range": 1000, "items": 500})

        self.model.counts[("in",)].update({"range": 10, "items": 200})

        self.assertEqual(
            self.model.predict_interpolated(["in"], k=5),
            "items",
        )

    # We should still be able to make predictions from shorter contexts when the given context is unknown
    def test_unknown_context(self):
        self.model.counts[()]["result"] = 10

        self.assertEqual(
            self.model.predict_interpolated(["unknown"]),
            "result",
        )

    # Increasing k should increase the influence of shorter contexts on the final prediction
    def test_interpolation_weight(self):
        self.model.counts[()].update({"range": 100, "items": 10})

        self.model.counts[("in",)].update({"range": 1, "items": 2})

        # A small k value should make us rely more on the longest context
        self.assertEqual(
            self.model.predict_interpolated(["in"], k=0.1),
            "items",
        )

        # A large k value should make us rely more on shorter contexts
        self.assertEqual(
            self.model.predict_interpolated(["in"], k=100),
            "range",
        )

    # The interpolation constant k must be positive
    def test_invalid_weight(self):
        with self.assertRaises(ValueError):
            self.model.predict_interpolated([], k=0)

        with self.assertRaises(ValueError):
            self.model.predict_interpolated([], k=-1)


if __name__ == "__main__":
    unittest.main()
