import argparse
import csv
import json
from pathlib import Path

from predict import line_images, load_model, read_line, recognize, save_text


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(prediction, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (expected != actual)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def errors(reference, prediction):
    ref = " ".join(reference.split())
    hyp = " ".join(prediction.split())
    return [
        edit_distance(ref, hyp), len(ref),
        edit_distance(ref.split(), hyp.split()), len(ref.split()),
    ]


def annotated_lines(name, boxes, processor, model):
    from PIL import Image

    with Image.open(f"dataset/pages/{name}.jpg") as page:
        return [read_line(page.crop(box), processor, model) for box in boxes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotated", action="store_true")
    args = parser.parse_args()
    output = Path("results")
    if args.annotated:
        boxes = json.loads(Path("dataset/line_boxes.json").read_text())
        output = output / "annotated"
    references = sorted(Path("dataset/references").glob("*.txt"))
    if not references:
        raise SystemExit("No references found. Run from the project directory.")
    processor, model = load_model()
    rows = []
    for path in references:
        if args.annotated:
            lines = annotated_lines(path.stem, boxes[path.stem], processor, model)
            save_text(lines, output / path.name)
        else:
            folder = output / path.stem
            images = line_images(folder / "lines")
            lines = recognize(images, processor, model)
            save_text(lines, folder / "recognized.txt")
        reference = path.read_text(encoding="utf-8")
        counts = errors(reference, " ".join(lines))
        rows.append([path.stem, len(reference.splitlines()), len(lines), *counts])
        print(f"{path.stem}: read {len(lines)} lines", flush=True)

    totals = [sum(column) for column in zip(*(row[1:] for row in rows))]
    rows.append(["Total", *totals])
    with open(output / "scores.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["page", "reference_lines", "input_lines", "char_edits",
                         "reference_chars", "word_edits", "reference_words", "CER", "WER"])
        for row in rows:
            cer = row[3] / row[4]
            wer = row[5] / row[6]
            writer.writerow([*row, f"{cer:.2%}", f"{wer:.2%}"])
    print(f"Overall CER {cer:.2%}, WER {wer:.2%}")


if __name__ == "__main__":
    main()
