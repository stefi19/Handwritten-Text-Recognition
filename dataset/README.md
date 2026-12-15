# GNHK handwriting examples

These 14 English page images and their 82 reference lines come from the test split of [GNHK, GoodNotes Handwriting Kollection](https://github.com/GoodNotes/GNHK-dataset). Alex W. C. Lee, Jonathan Chung and Marco Lee introduced the dataset in *GNHK: A Dataset for English Handwriting in the Wild* at ICDAR 2021.

The [original data](https://www.goodnotes.com/gnhk), these adapted images and references, and the derived images in [results](../results/) are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The source is the [page-level repackaging by radhakrishnadeshpande](https://huggingface.co/datasets/radhakrishnadeshpande/gnhk-pagelevel/tree/0189a76ad06a7df77f21b1fb6fb1fd12414b00f3).

## What is included

- `pages/` contains upright, mostly single-column examples from four regions. The selection includes uneven lighting, ruled paper and colored backgrounds. These were selected by inspecting the inputs before running the pipeline. Scores on this small set do not represent the full test split.
- `references/` contains one text file per image. The importer groups words by the source line index, sorts each group from left to right and separates words with spaces. It preserves annotation spelling and punctuation, which can include mistakes.
- `line_boxes.json` contains the outer bounds of each group of word polygons in page pixels, ordered left, top, right, bottom. Only the diagnostic run uses these line locations.
- `prepare.py` records the selected IDs and preprocessing. Images retain their aspect ratio, fit within 1280 × 1280 pixels and are saved as JPEGs without camera metadata. The C++ program gets the page image alone. It never uses the word boxes or reference text.

## Full dataset

The complete download consists of 515 training and 172 test pages, including original word annotations. To fetch all three Parquet files (about 1.06 GB) into the ignored `build/gnhk/data/` folder and regenerate this subset, run from the project root using Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r dataset/requirements.txt
python dataset/download.py
python dataset/prepare.py
```

The normal demo runs directly on the checked-in pages. The full collection includes personal documents, so only the reviewed examples are copied into Git.
