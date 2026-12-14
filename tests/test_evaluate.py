import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rapidfuzz.distance import Levenshtein

from evaluate import (
    generate_test_cases,
    get_word_context,
    check_syntax,
    evaluate_model,
)


class TestEvaluation(unittest.TestCase):
    # Edit distance should reflect the minimum number of operations required to get to the actual word
    def test_edit_distance(self):
        self.assertEqual(Levenshtein.distance("return", "return"), 0)

        self.assertEqual(Levenshtein.distance("retur", "return"), 1)

        self.assertEqual(Levenshtein.distance("rank", "range"), 2)

    # A missing prediction should have an edit distance equal to the length of the actual word
    def test_missing_prediction_distance(self):
        self.assertEqual(Levenshtein.distance("", "return"), 6)

    # Extract preceding tokens without including artificial tokens introduced at the end of incomplete source code
    def test_word_context(self):
        self.assertEqual(
            get_word_context("for i in "),
            ["for", "i", "in"],
        )

    # Predictions that produce syntactically valid source code should return True
    def test_syntax_valid(self):
        self.assertTrue(check_syntax("value = ", "result", "\n"))

    # Predictions that produce syntactically invalid source code should return False
    def test_syntax_invalid(self):
        self.assertFalse(check_syntax("value = ", "return", "\n"))

    # Missing predictions shouldn't be considered syntactically valid
    def test_missing_prediction_syntax(self):
        self.assertFalse(check_syntax("value = ", None, "\n"))

    # The number of sampled words should not exceed the specified sample size
    def test_sample_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            path.write_text("result = value + number\n")

            with patch("evaluate.TEST_DIR", Path(directory)):
                cases = generate_test_cases(2)

            self.assertEqual(len(cases), 2)

    # Using the same random seed should allow us to reproduce the exact same test cases
    def test_reproducible_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            path.write_text("result = value + number\n")

            with patch("evaluate.TEST_DIR", Path(directory)):
                first = generate_test_cases(2)
                second = generate_test_cases(2)

            self.assertEqual(first, second)

    # The preceding context, target word and suffix should reconstruct the original source code
    def test_source_reconstruction(self):
        source = "result = value + number\n"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.py"
            path.write_text(source)

            with patch("evaluate.TEST_DIR", Path(directory)):
                cases = generate_test_cases(10)

            for case in cases:
                reconstructed = case["context"] + case["target"] + case["suffix"]

                self.assertEqual(reconstructed, source)

    # Verify accuracy, coverage and average edit distance with one correct and one missing prediction
    def test_evaluation_metrics(self):
        cases = [
            {
                "id": 1,
                "context": "value = ",
                "target": "result",
                "suffix": "\n",
            },
            {
                "id": 2,
                "context": "value = ",
                "target": "number",
                "suffix": "\n",
            },
        ]

        # Force the first prediction to be correct and the second to return None
        with patch(
            "evaluate.predict",
            side_effect=["result", None],
        ):
            result = evaluate_model(
                None,
                "word",
                4,
                cases,
                "complete",
                Mock(),
            )

        # Only one out of two words was predicted and predicted correctly
        self.assertEqual(result["test_cases"], 2)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 50)
        self.assertEqual(result["coverage"], 50)

        # The correct prediction has a distance of 0 and the missing prediction has a distance of 6
        self.assertEqual(result["mean_edit_distance"], 3)

    # Single character words should be excluded from partial completion because the prefix would give away the entire word
    def test_partial_single_character_exclusion(self):
        cases = [
            {
                "id": 1,
                "context": "value = ",
                "target": "x",
                "suffix": "\n",
            }
        ]

        result = evaluate_model(
            None,
            "word",
            4,
            cases,
            "partial",
            Mock(),
        )

        self.assertEqual(result["test_cases"], 0)


if __name__ == "__main__":
    unittest.main()
