import argparse
from pathlib import Path


def load_model():
    from huggingface_hub import snapshot_download
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    folder = snapshot_download(
        "microsoft/trocr-base-handwritten",
        revision="eaacaf452b06415df8f10bb6fad3a4c11e609406",
        allow_patterns=["*.json", "merges.txt", "model.safetensors"],
        local_dir="build/trocr-base-handwritten",
    )
    processor = TrOCRProcessor.from_pretrained(folder, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(folder, use_safetensors=True)
    model.eval()
    return processor, model


def line_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing line directory: {folder}")
    images = [p for p in folder.glob("line_*.png") if p.stem[5:].isdigit()]
    return sorted(images, key=lambda p: int(p.stem[5:]))


def read_line(image, processor, model):
    pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
    tokens = model.generate(pixels, max_new_tokens=128, use_cache=True)
    return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


def recognize(images, processor, model):
    from PIL import Image

    lines = []
    for path in images:
        with Image.open(path) as image:
            lines.append(read_line(image, processor, model))
    return lines


def save_text(lines, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=Path("output/lines"))
    parser.add_argument("--output", type=Path, default=Path("output/recognized.txt"))
    args = parser.parse_args()
    images = line_images(args.input_dir)
    lines = recognize(images, *load_model()) if images else []
    save_text(lines, args.output)
    print(f"Saved {len(lines)} lines to {args.output}")
