import subprocess
import json
from pathlib import Path

RAW_DIR = Path("data/raw")

repos = [
    "pallets/click",
    "pallets/itsdangerous",
    "pallets/markupsafe",
    "mahmoud/boltons",
    "python-humanize/humanize",
    "more-itertools/more-itertools",
    "tkem/cachetools",
    "un33k/python-slugify",
    "tartley/colorama",
    "pytoolz/toolz",
]


def collect_data():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    sources = []

    for repo in repos:
        name = repo.split("/")[-1]
        url = f"https://github.com/{repo}.git"
        destination = RAW_DIR / name

        if destination.exists():
            print(f"Skipping {name}, already downloaded")
        else:
            print(f"Downloading {name}...")

            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(destination)], check=True
            )

        commit = subprocess.check_output(
            ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True
        ).strip()

        sources.append({"name": name, "url": url, "commit": commit})

    with open("data/sources.json", "w") as file:  # logs
        json.dump(sources, file, indent=4)

    print(
        f"\nCollected {len(sources)} repositories: {', '.join([s['name'] for s in sources])}"
    )


if __name__ == "__main__":
    collect_data()
