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


def read_lines(words, scale):
    groups = {}
    for word in words:
        groups.setdefault(word["line_idx"], []).append(word)
    text = []
    boxes = []
    for index in sorted(groups):
        line = sorted(groups[index], key=lambda word: word["polygon"]["x0"])
        text.append(" ".join(word["text"].strip() for word in line))
        xs = [word["polygon"][f"x{i}"] for word in line for i in range(4)]
        ys = [word["polygon"][f"y{i}"] for word in line for i in range(4)]
        boxes.append([round(min(xs) * scale), round(min(ys) * scale),
                      round(max(xs) * scale), round(max(ys) * scale)])
    return "\n".join(text) + "\n", boxes


def prepare():
    source = pq.ParquetFile("build/gnhk/data/test-00000-of-00001.parquet")
    images = Path("dataset/pages")
    references = Path("dataset/references")
    images.mkdir(exist_ok=True)
    references.mkdir(exist_ok=True)
    boxes = {}
    for batch in source.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            name = Path(row["filename"]).stem
            if name.removeprefix("eng_") not in pages:
                continue
            with Image.open(io.BytesIO(row["image"]["bytes"])) as photo:
                width = photo.width
                photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                photo.convert("RGB").save(images / f"{name}.jpg", quality=95)
                scale = photo.width / width
            text, boxes[name] = read_lines(json.loads(row["annotations"]), scale)
            (references / f"{name}.txt").write_text(text, encoding="utf-8")
    Path("dataset/line_boxes.json").write_text(json.dumps(boxes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    prepare()
