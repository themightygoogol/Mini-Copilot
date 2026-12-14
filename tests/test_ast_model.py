import unittest
from unittest.mock import patch

from models.ast_model import ASTModel


class TestASTModel(unittest.TestCase):
    def setUp(self):
        self.model = ASTModel()

    # Unclosed parentheses should be closed so the source can be parsed
    def test_repair_parentheses(self):
        source = "print(value"

        self.assertEqual(
            self.model.repair_code(source),
            "print(value)",
        )

    # Nested delimiters must be closed in the reverse order in which they were opened
    def test_repair_nested_delimiters(self):
        source = "print([value"

        self.assertEqual(
            self.model.repair_code(source),
            "print([value])",
        )

    # Source code with balanced delimiters should remain unchanged
    def test_balanced_delimiters(self):
        source = "print(value)"

        self.assertEqual(
            self.model.repair_code(source),
            source,
        )

    # The structural context should contain the AST path leading to the word being predicted
    def test_structural_context(self):
        context = self.model.get_context("def calculate():\n    return ")

        self.assertEqual(
            context,
            ("Module", "FunctionDef", "Return", "Name"),
        )

    # We should still be able to retrieve structural context from incomplete source code
    def test_incomplete_code(self):
        context = self.model.get_context("def calculate(")

        self.assertTrue(context)

    # Training should populate the model's vocabulary and structural frequency counts
    def test_training(self):
        self.model.train_code("result = value\n")

        self.assertIn("result", self.model.vocabulary)
        self.assertIn("value", self.model.vocabulary)
        self.assertGreater(len(self.model.counts), 0)

    # Shorter structural contexts must also be recorded so we have contexts to back off to
    def test_training_backoff(self):
        self.model.train_code("result = value\n")

        self.assertIn((), self.model.counts)
        self.assertGreater(self.model.counts[()]["result"], 0)

    # A syntactically valid prediction should return True
    def test_valid_syntax(self):
        self.assertTrue(
            self.model.is_syntax_valid(
                "def calculate():\n    return ",
                "result",
            )
        )

    # Predictions that violate python's syntax should return False
    def test_invalid_syntax(self):
        self.assertFalse(self.model.is_syntax_valid("value = ", "return"))

    # Syntax should be validated with respect to the original suffix when provided
    def test_original_suffix(self):
        self.assertTrue(
            self.model.is_syntax_valid(
                "value = ",
                "result",
                "\n",
            )
        )

    # Predict the most frequently occurring word associated with the given structural context
    def test_prediction(self):
        source = "def calculate():\n    return "
        context = self.model.get_context(source)

        self.model.counts[context]["result"] = 5
        self.model.counts[context]["value"] = 2

        self.assertEqual(
            self.model.predict_word(source),
            "result",
        )

    # Predicted words must start with the given prefix regardless of their frequency
    def test_prefix(self):
        source = "def calculate():\n    return "
        context = self.model.get_context(source)

        self.model.counts[context]["value"] = 10
        self.model.counts[context]["result"] = 2

        self.assertEqual(
            self.model.predict_word(source, prefix="res"),
            "result",
        )

    # Back off to a shorter structural context when the original context has no candidates
    def test_backoff(self):
        source = "def calculate():\n    return "
        context = self.model.get_context(source)

        self.model.counts[context[1:]]["result"] = 3

        self.assertEqual(
            self.model.predict_word(source),
            "result",
        )

    # An untrained AST model should return None
    def test_empty_model(self):
        self.assertIsNone(self.model.predict_word("value = "))

    # Return None when there are no words that start with the given prefix
    def test_unknown_prefix(self):
        self.model.counts[()]["result"] = 5

        self.assertIsNone(self.model.predict_word("value = ", prefix="xyz"))

    # The number of syntax checks should not exceed the specified maximum
    def test_max_attempts(self):
        self.model.counts[()].update({"first": 5, "second": 4, "third": 3})

        # Force syntax validation to fail so we can test the maximum number of attempts
        with patch.object(
            self.model,
            "is_syntax_valid",
            return_value=False,
        ) as syntax_check:
            prediction = self.model.predict_word(
                "value = ",
                max_attempts=2,
            )

            self.assertEqual(syntax_check.call_count, 2)
            self.assertEqual(prediction, "first")

    # Words that have already been checked shouldn't be checked again when backing off
    def test_duplicate_candidates(self):
        source = "value = "
        context = self.model.get_context(source)

        self.model.counts[context]["result"] = 5
        self.model.counts[()]["result"] = 10

        with patch.object(
            self.model,
            "is_syntax_valid",
            return_value=False,
        ) as syntax_check:
            self.model.predict_word(source)

            self.assertEqual(syntax_check.call_count, 1)


if __name__ == "__main__":
    unittest.main()
