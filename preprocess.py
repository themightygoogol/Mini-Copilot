import ast
import hashlib
import json
import shutil
import tokenize
from itertools import combinations
from pathlib import Path

RAW_DIR = Path("data/raw")
TRAIN_DIR = Path("data/train")
TEST_DIR = Path("data/test")

TRAIN_RATIO = 0.7

EXCLUDED_DIRS = {
    ".git",
    ".github",
    "__pycache__",
    "build",
    "dist",
    "venv",
    ".venv",
}

EXCLUDED_FILES = {
    "setup.py",
}


# Since repositories vary in size, aim for a 70/30 split by characters
def get_repository_size(repository):
    char_count = 0
    seen = set()

    for path in sorted(repository.rglob("*.py")):
        if not is_valid_file(path, repository):
            continue

        try:
            with tokenize.open(path) as file:
                source = file.read()

            if not source.strip():
                continue

            ast.parse(source)

        except (SyntaxError, UnicodeError, ValueError, OSError):
            continue

        file_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()

        if file_hash in seen:
            continue

        seen.add(file_hash)
        char_count += len(source)

    return char_count


# Split train and test data by repositories to reduce data leakage between datasets
def split_repositories(repositories):
    sizes = {repository: get_repository_size(repository) for repository in repositories}

    total_size = sum(sizes.values())
    target_size = total_size * TRAIN_RATIO

    train_count = int(len(repositories) * TRAIN_RATIO)

    # Find the combination of repositories that is closest to the target size
    # Combinations gets every combination of repositories of size train_count
    train_repos = min(
        combinations(repositories, train_count),
        key=lambda repos: abs(sum(sizes[repo] for repo in repos) - target_size),
    )

    test_repos = [repo for repo in repositories if repo not in train_repos]

    return list(train_repos), test_repos


def is_valid_file(path, repo):
    relative_path = path.relative_to(repo)

    if any(part in EXCLUDED_DIRS for part in relative_path.parts):
        return False

    if path.name in EXCLUDED_FILES:
        return False

    return True


def process_repository(repo, destination, seen):
    file_count = 0
    char_count = 0

    for path in sorted(repo.rglob("*.py")):

        if not is_valid_file(path, repo):
            continue

        try:
            with tokenize.open(path) as file:
                source = file.read()

            # Ignore empty files
            if not source.strip():
                continue

            # Verify that the Python syntax is valid
            ast.parse(source)

        except (SyntaxError, UnicodeError, ValueError, OSError):
            print(f"Skipping invalid file: {path}")
            continue

        # Detect duplicate source files
        file_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()

        if file_hash in seen:
            continue

        seen.add(file_hash)

        relative_path = path.relative_to(repo)

        output_path = destination / repo.name / relative_path

        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_path.write_text(source, encoding="utf-8")

        file_count += 1
        char_count += len(source)

    return file_count, char_count


def preprocess():
    repositories = sorted(
        [
            path
            for path in RAW_DIR.iterdir()
            if path.is_dir() and (path / ".git").exists()
        ]
    )

    if len(repositories) < 10:
        raise ValueError("At least 10 repositories are required.")

    train_repos, test_repos = split_repositories(repositories)

    # Remove previously processed data
    for directory in [TRAIN_DIR, TEST_DIR]:

        if directory.exists():
            shutil.rmtree(directory)

        directory.mkdir(parents=True)

    seen = set()

    statistics = {}

    for name, repos, destination in [
        ("train", train_repos, TRAIN_DIR),
        ("test", test_repos, TEST_DIR),
    ]:
        total_files = 0
        total_chars = 0

        print(f"\n{name.upper()} SET")

        for repo in repos:
            files, chars = process_repository(repo, destination, seen)

            total_files += files
            total_chars += chars

            print(f"{repo.name}: {files} files, {chars} characters")

        statistics[name] = {
            "repositories": [repo.name for repo in repos],
            "files": total_files,
            "characters": total_chars,
        }

    with open("data/split.json", "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nDATASET SUMMARY")

    for name, stats in statistics.items():
        print(f"\n{name.upper()}")
        print("Repositories:", len(stats["repositories"]))
        print("Python files:", stats["files"])
        print("Characters:", stats["characters"])

    total = statistics["train"]["characters"] + statistics["test"]["characters"]

    if total:
        train_percent = statistics["train"]["characters"] / total * 100

        print(f"\nTraining characters: {train_percent:.2f}%")
        print(f"Testing characters: {100-train_percent:.2f}%")


if __name__ == "__main__":
    preprocess()
