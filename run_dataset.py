import subprocess
from pathlib import Path


def preprocess(page, output):
    subprocess.run([
        "build/htr_preprocess",
        "--input", page,
        "--output_dir", output,
    ], check=True)


if __name__ == "__main__":
    pages = sorted(Path("dataset/pages").glob("*.jpg"))
    if not pages:
        raise SystemExit("No pages found in dataset/pages")
    for page in pages:
        preprocess(page, Path("results") / page.stem)
