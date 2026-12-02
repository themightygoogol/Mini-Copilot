import unittest

from models.char_ngram import CharNGramModel


class TestCharNGramModel(unittest.TestCase):
    def setUp(self):
        self.model = CharNGramModel(n=5)
        self.model.train_code("return value\n" * 5)

    # The model's vocabulary should contain only individual characters, no words except for the <UNK> token
    def test_vocabulary(self):
        for token in self.model.vocabulary:
            if token != "<UNK>":
                self.assertEqual(len(token), 1)

    # Character frequency counts should reflect the training data, should be 5 for 5 training sequences
    def test_character_counts(self):
        self.assertEqual(
            self.model.counts[("r", "e", "t", "u")]["r"],
            5,
        )

    # Complete a partially typed word correctly
    def test_prefix_completion(self):
        self.assertEqual(
            self.model.predict_word("", prefix="ret"),
            "return",
        )

    # Predict entire word based on preceding character frequency counts
    def test_word_prediction(self):
        self.assertEqual(
            self.model.predict_word("return "),
            "value",
        )

    # Stop generating when the next character cannot form an identifier (End of identifier)
    def test_word_boundary(self):
        self.assertEqual(
            self.model.predict_word("", prefix="return"),
            "return",
        )

    # Test identifiers containing underscores and numbers
    def test_identifier_characters(self):
        model = CharNGramModel(n=5)
        model.train_code("value_1 = 10\n" * 5)

        self.assertEqual(
            model.predict_word("", prefix="value"),
            "value_1",
        )

    # Invalid identifier prefixes should return None
    def test_invalid_prefix(self):
        self.assertIsNone(self.model.predict_word("", prefix="123"))

    # Maximum word length should be the hard limit set
    def test_max_length(self):
        model = CharNGramModel(n=2)
        model.train_code("abababababab")

        prediction = model.predict_word(
            "",
            prefix="a",
            max_length=10,
        )

        self.assertEqual(len(prediction), 10)

    # Maximum word length must be positive.
    def test_invalid_max_length(self):
        with self.assertRaises(ValueError):
            self.model.predict_word("", max_length=0)

    # An untrained model should return None when predicting without a prefix
    def test_empty_model(self):
        model = CharNGramModel()

        self.assertIsNone(model.predict_word(""))


if __name__ == "__main__":
    unittest.main()
