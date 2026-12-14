import argparse
import ast
import csv
import io
import pickle
import random
import time
import tokenize
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from models.word_ngram import tokenize_code

TEST_DIR = Path("data/test")
MODEL_DIR = Path("trained_models")
RESULTS_DIR = Path("results")

SEED = 42
SAMPLES_PER_FILE = 20

MODEL_FILES = {
    "character": "char_ngram.pkl",
    "word": "word_ngram.pkl",
    "ast": "ast_model.pkl",
}


# Extract words from the test data that we want our models to predict
def generate_test_cases(samples_per_file):
    rng = random.Random(SEED)
    cases = []

    for path in sorted(TEST_DIR.rglob("*.py")):
        source = path.read_text(encoding="utf-8")

        offsets = [0]

        # Get character offsets so we can convert token positions to positions in the source string
        for line in source.splitlines(keepends=True):
            offsets.append(offsets[-1] + len(line))

        # Only use NAME tokens since we're predicting words rather than other syntactic elements
        targets = [
            token
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.NAME
        ]

        # Some files may contain less words than our specified sample size
        sample_size = min(samples_per_file, len(targets))
        selected = rng.sample(targets, sample_size)
        selected.sort(key=lambda token: token.start)

        for token in selected:
            row, column = token.start
            position = offsets[row - 1] + column

            target = token.string

            # Separate the actual word from its preceding and following context
            # We should only use preceding context for prediction to avoid exposing future tokens
            context = source[:position]
            suffix = source[position + len(target) :]

            cases.append(
                {
                    "id": len(cases) + 1,
                    "file": str(path.relative_to(TEST_DIR)),
                    "line": row,
                    "column": column,
                    "context": context,
                    "target": target,
                    "suffix": suffix,
                }
            )

    return cases


# Extract the tokens preceding the word we want to predict
def get_word_context(source):
    marker = "__mini_copilot_evaluation_cursor__"

    # Make sure our placeholder doesn't already exist in the source code
    while marker in source:
        marker += "_"

    # We need a placeholder to avoid artificial NEWLINE and DEDENT tokens
    tokens = tokenize_code(source + marker)

    if marker not in tokens:
        return None

    marker_index = tokens.index(marker)

    return tokens[:marker_index]


# Each model requires context to be represented differently
def predict(
    model,
    model_type,
    context,
    prefix,
    n,
    interpolate=False,
    k=5,
):
    if model_type == "character":
        return model.predict_word(
            context,
            n=n,
            prefix=prefix,
        )

    if model_type == "word":
        tokens = get_word_context(context)

        if tokens is None:
            return None

        if interpolate:
            return model.predict_interpolated(
                tokens,
                n=n,
                prefix=prefix,
                k=k,
            )

        return model.predict_word(
            tokens,
            n=n,
            prefix=prefix,
        )

    if model_type == "ast":
        return model.predict_word(
            context,
            prefix=prefix,
        )

    raise ValueError("Unknown model type")


# Check if the predicted word is syntactically valid within the original source code
def check_syntax(context, prediction, suffix):
    if prediction is None:
        return False

    try:
        ast.parse(context + prediction + suffix)
        return True

    except SyntaxError:
        return False


# Evaluate a specific model configuration based on our testing criteria
def evaluate_model(
    model,
    model_type,
    n,
    cases,
    scenario,
    writer,
    interpolate=False,
    k=5,
):
    correct = 0
    total_distance = 0
    predictions_made = 0
    total_time = 0
    syntax_valid = 0

    # We can't partially complete single character words without giving away the entire word
    if scenario == "partial":
        cases = [case for case in cases if len(case["target"]) > 1]

    for i, case in enumerate(cases, start=1):
        if model_type == "ast" and i % 10 == 0:
            print(f"AST: {i}/{len(cases)} ({scenario})", flush=True)
        target = case["target"]
        context = case["context"]
        suffix = case["suffix"]

        # We want to test predicting an entire word and completing a partially typed word
        prefix = target[0] if scenario == "partial" else ""

        start = time.perf_counter()

        prediction = predict(
            model,
            model_type,
            context,
            prefix,
            n,
            interpolate=interpolate,
            k=k,
        )
        elapsed = (time.perf_counter() - start) * 1000
        total_time += elapsed

        # Treat unsuccessful predictions as empty strings for calculating edit distance
        predicted_word = prediction or ""

        is_correct = predicted_word == target

        if is_correct:
            correct += 1

        # Minimum number of insertions, deletions and substitutions required
        # to change the predicted word to the actual word
        distance = Levenshtein.distance(predicted_word, target)
        total_distance += distance

        if prediction:
            predictions_made += 1

        valid = ""

        # Only use the original suffix after prediction to verify syntax
        # Otherwise the AST model would have access to code that hasn't been typed yet
        if model_type == "ast":
            valid = check_syntax(
                context,
                prediction,
                suffix,
            )

            if valid:
                syntax_valid += 1

        # Keep individual prediction results so we can analyze specific cases later
        writer.writerow(
            {
                "case_id": case["id"],
                "model": model_type,
                "n": n,
                "scenario": scenario,
                "prefix": prefix,
                "target": target,
                "prediction": predicted_word,
                "correct": 1 if is_correct else 0,
                "edit_distance": distance,
                "latency_ms": elapsed,
                "syntax_valid": valid,
            }
        )

    total = len(cases)

    # Calculate accuracy, average edit distance, coverage and average prediction time
    # Coverage is the proportion of test cases for which the model returned a prediction
    return {
        "model": model_type,
        "n": n,
        "scenario": scenario,
        "test_cases": total,
        "correct": correct,
        "accuracy": correct / total * 100 if total else 0,
        "mean_edit_distance": total_distance / total if total else 0,
        "coverage": predictions_made / total * 100 if total else 0,
        "mean_latency_ms": total_time / total if total else 0,
        "syntax_compliance": (
            syntax_valid / total * 100 if model_type == "ast" and total else ""
        ),
    }


# Save the locations of all sampled words so our experiment can be reproduced
def save_test_cases(cases):
    fields = [
        "id",
        "file",
        "line",
        "column",
        "target",
    ]

    with open(
        RESULTS_DIR / "test_cases.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(cases)


# Save the overall results for each model configuration
def save_results(results):
    with open(
        RESULTS_DIR / "model_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0]),
        )

        writer.writeheader()
        writer.writerows(results)


def main():
    global RESULTS_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=int,
        default=SAMPLES_PER_FILE,
    )
    parser.add_argument(
        "--model",
        choices=["all", "character", "word", "ast"],
        default="all",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
    )

    parser.add_argument(
        "--interpolate",
        action="store_true",
    )

    parser.add_argument(
        "--k",
        type=float,
        default=5,
    )

    args = parser.parse_args()

    RESULTS_DIR = args.output

    if args.samples < 1:
        parser.error("Samples must be positive")

    RESULTS_DIR.mkdir(exist_ok=True)

    # Generate the test cases once so all models are evaluated on the same words
    cases = generate_test_cases(args.samples)

    if not cases:
        raise ValueError("No test cases found")

    save_test_cases(cases)

    print(f"Generated {len(cases)} test cases")

    results = []

    prediction_fields = [
        "case_id",
        "model",
        "n",
        "scenario",
        "prefix",
        "target",
        "prediction",
        "correct",
        "edit_distance",
        "latency_ms",
        "syntax_valid",
    ]

    with open(
        RESULTS_DIR / "predictions.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=prediction_fields,
        )

        writer.writeheader()

        # Load each model separately since our trained n-gram models are quite large
        for model_type, filename in MODEL_FILES.items():
            # Skip models that we don't want to evaluate
            if args.model != "all" and args.model != model_type:
                continue
            print(f"\nLoading {model_type} model", flush=True)

            with open(MODEL_DIR / filename, "rb") as model_file:
                model = pickle.load(model_file)

            # Evaluate all 10 orders for character and word n-grams
            # The AST model doesn't have an n-gram order
            orders = [None] if model_type == "ast" else range(1, model.n + 1)

            for n in orders:
                for scenario in ["complete", "partial"]:
                    result = evaluate_model(
                        model,
                        model_type,
                        n,
                        cases,
                        scenario,
                        writer,
                        interpolate=args.interpolate,
                        k=args.k,
                    )

                    results.append(result)

                    print(
                        f"{model_type} | "
                        f"n={n} | "
                        f"{scenario} | "
                        f"Accuracy: {result['accuracy']:.2f}% | "
                        f"Edit distance: "
                        f"{result['mean_edit_distance']:.3f} | "
                        f"Coverage: {result['coverage']:.2f}% | "
                        f"Latency: {result['mean_latency_ms']:.3f} ms",
                        flush=True,
                    )

                    # Save results as we go in case evaluation terminates early
                    file.flush()
                    save_results(results)

            # Free the current model before loading the next one
            del model

    print("\nEvaluation complete")
    print(f"Results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
