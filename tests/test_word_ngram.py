import unittest

from models.word_ngram import WordNGramModel, tokenize_code


class TestWordNGramModel(unittest.TestCase):
    def setUp(self):
        self.model = WordNGramModel(n=3)

        # Sample syntax
        self.model.train_code(
            "for i in range(10):\n"
            "    print(i)\n"
            "for i in range(5):\n"
            "    print(i)\n"
        )

    # Different string types should be separate tokens
    def test_tokenization(self):
        self.assertEqual(
            tokenize_code("value1 = 25.5"),
            ["value1", "=", "25.5", "<NEWLINE>"],
        )

    # Entirety of comment should not be tokenized
    def test_comments(self):
        self.assertNotIn(
            "# comment",
            tokenize_code("x = 1 # comment"),
        )

    # Everything within quotes should combine to a single token
    def test_string_token(self):
        self.assertIn(
            '"hello world"',
            tokenize_code('x = "hello world"'),
        )

    # Check for structural tokens
    def test_indentation(self):
        tokens = tokenize_code("if x:\n    print(x)\n")

        self.assertIn("<INDENT>", tokens)
        self.assertIn("<DEDENT>", tokens)
        self.assertIn("<NEWLINE>", tokens)

    # Non-terminating line breaks should have no effects (differences in formatting)
    def test_nl(self):
        self.assertEqual(
            tokenize_code("x = [1, 2]"),
            tokenize_code("x = [\n    1,\n    2\n]"),
        )

    # Prior tokens should survive incomplete code error
    def test_incomplete_code(self):
        self.assertEqual(
            tokenize_code("print("),
            ["print", "("],
        )

    # Predict the correct word using the preceding context
    def test_word_prediction(self):
        self.assertEqual(
            self.model.predict_word(["i", "in"]),
            "range",
        )

    # Correct token when both prefix and context are provided
    def test_prefix(self):
        self.assertEqual(
            self.model.predict_word(["i", "in"], prefix="ran"),
            "range",
        )

    # Return None when no word matches the prefix
    def test_unknown_prefix(self):
        self.assertIsNone(self.model.predict_word(["i", "in"], prefix="zzz"))

    # Check isIdentifier() filters properly
    def test_word_only(self):
        prediction = self.model.predict_word(["range"])

        self.assertIsNotNone(prediction)
        self.assertTrue(prediction.isidentifier())

    # Should predict '(' but not return it since it is not a valid candidate so there are no candidates and it backs off to a shorter context containing valid words
    def test_candidate_backoff(self):
        model = WordNGramModel(n=2)
        model.train(["range", "(", "range", "("])

        self.assertEqual(
            model.predict_word(["range"]),
            "range",
        )


if __name__ == "__main__":
    unittest.main()
