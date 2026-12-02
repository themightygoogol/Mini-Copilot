import argparse
import pickle
import time
from pathlib import Path

from models.ast_model import ASTModel
from models.char_ngram import CharNGramModel
from models.word_ngram import WordNGramModel

TRAIN_DIR = Path("data/train")
MODEL_DIR = Path("trained_models")


def train_model(model, filename, ast_samples):
    files = sorted(TRAIN_DIR.rglob("*.py"))

    if not files:
        raise ValueError("No training files found")

    start = time.perf_counter()

    for i, path in enumerate(files, start=1):
        source = path.read_text(encoding="utf-8")

        # AST has maximum samples parameter, others don't
        if isinstance(model, ASTModel):
            model.train_code(source, max_samples=ast_samples)
        else:
            model.train_code(source)

        print(f"[{i}/{len(files)}] {path.name}", flush=True)

    elapsed = time.perf_counter() - start

    # Save the trained model so we don't need to retrain it every time
    output_path = MODEL_DIR / filename

    # Serialize the trained model to pkl file type
    # Serialization: converting an object into a format that can be stored and reconstructed when needed
    with open(output_path, "wb") as file:
        pickle.dump(model, file)

    print(f"\nModel saved to {output_path}")

    # Stats for measuring performance
    print(f"Training time: {elapsed:.2f} seconds")
    print(f"Vocabulary size: {len(model.vocabulary)}")
    print(f"Number of contexts: {len(model.counts)}")

    size = output_path.stat().st_size / (1024**2)
    print(f"Model size: {size:.2f} MB\n")


def main():
    # Terminal parameters
    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--ast-samples", type=int, default=10)

    # Default fall back values
    parser.add_argument(
        "--model",
        choices=["all", "word", "char", "ast"],
        default="all",
    )

    args = parser.parse_args()

    if not 1 <= args.n <= 10:
        parser.error("N must be between 1 and 10")

    if args.ast_samples < 1:
        parser.error("AST samples must be positive")

    MODEL_DIR.mkdir(exist_ok=True)

    # Train models separately to reduce peak memory usage
    if args.model in ["all", "word"]:
        print("\nTraining word n-gram model")
        train_model(
            WordNGramModel(n=args.n),
            "word_ngram.pkl",
            args.ast_samples,
        )

    if args.model in ["all", "char"]:
        print("\nTraining character n-gram model")
        train_model(
            CharNGramModel(n=args.n),
            "char_ngram.pkl",
            args.ast_samples,
        )

    if args.model in ["all", "ast"]:
        print("\nTraining AST model")
        train_model(
            ASTModel(),
            "ast_model.pkl",
            args.ast_samples,
        )

    print("\nTraining complete")


if __name__ == "__main__":
    main()
