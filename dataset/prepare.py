import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

pages = {
    "AF_011", "AF_016", "AF_031", "AF_083",
    "AS_013", "AS_056", "AS_059",
    "EU_144", "EU_184", "EU_292", "EU_307", "EU_319",
    "NA_030", "NA_066",
}


def transcription(words):
    lines = {}
    for word in words:
        line = word["line_idx"]
        x = word["polygon"]["x0"]
        lines.setdefault(line, []).append((x, word["text"].strip()))
    text = []
    for line in sorted(lines):
        text.append(" ".join(word for x, word in sorted(lines[line])))
    return "\n".join(text) + "\n"


def prepare():
    source = pq.ParquetFile("build/gnhk/data/test-00000-of-00001.parquet")
    images = Path("dataset/pages")
    references = Path("dataset/references")
    images.mkdir(exist_ok=True)
    references.mkdir(exist_ok=True)
    for batch in source.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            name = Path(row["filename"]).stem
            if name.removeprefix("eng_") not in pages:
                continue
            with Image.open(io.BytesIO(row["image"]["bytes"])) as photo:
                photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                photo.convert("RGB").save(images / f"{name}.jpg", quality=95)
            text = transcription(json.loads(row["annotations"]))
            (references / f"{name}.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    prepare()
