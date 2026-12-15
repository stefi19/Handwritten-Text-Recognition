# Handwritten text recognition with C++ and TrOCR

The C++ program straightens a photograph of handwriting, finds the lines and saves one 32-pixel-high grayscale image per line. [predict.py](predict.py) runs [Microsoft TrOCR Base Handwritten](https://huggingface.co/microsoft/trocr-base-handwritten) on those images in numeric order and writes a text file.

The [project presentation](docs/Handwritten%20Text%20Recognition%20Using%20OpenCV%20C%2B%2B%20and%20Deep%20Learning.pdf) describes the full system. This repository implements the C++ image pipeline and the pretrained TrOCR benchmark. Training a custom CRNN remains future work.

## Build and try it

On macOS, install CMake and OpenCV 4 with `brew install cmake opencv` if needed. Run these commands from the repository root.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/htr_preprocess --input build/validation/synthetic.png --output_dir output
```

The tests create the tilted three-line example used in the last command. Open `output/debug/06_detected_lines.png` to see the boxes, then look in `output/lines/` for the three crops. To try your own page, replace the input path.

```bash
./build/htr_preprocess --input "my page.jpg" --output_dir my_results
```

If CMake cannot find OpenCV, add `-DOpenCV_DIR="$(brew --prefix opencv)/lib/cmake/opencv4"` to the first command.

| Option | Effect |
| --- | --- |
| `--input FILE` | Read a page from disk. Required. |
| `--output_dir DIR` | Save the `debug/` and `lines/` folders under this directory. Defaults to `output`. |
| `--threshold adaptive` | Choose a threshold around each pixel. This is the default for uneven lighting. |
| `--threshold otsu` | Choose one threshold for the entire page. |
| `--no-deskew` | Skip angle estimation and rotation. |
| `--close` | Fill small horizontal breaks in the ink. This may also join nearby letters. |

Reusing an output directory replaces debug images and deletes older `lines/line_<digits>.png` files, even for a blank page. Use a separate directory for each page you want to keep.

## Read handwriting with TrOCR

Use Python 3.12 from the repository root. The first run downloads about 1.33 GB of pretrained weights into `build/trocr-base-handwritten/`. Inference runs locally on the CPU. The model was fine-tuned on IAM handwriting and expects one text line at a time.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./build/htr_preprocess --input dataset/pages/eng_AS_013.jpg --output_dir output
python predict.py --input_dir output/lines --output output/recognized.txt
cat output/recognized.txt
```

If macOS offloads files from a synced Desktop, keep the virtual environment outside iCloud Drive. A local environment such as `~/.venvs/htr` can replace `.venv` in the first two commands.

The two arguments shown for `predict.py` are the defaults. After the first download, `HF_HUB_OFFLINE=1 python predict.py` uses the cached model without contacting Hugging Face. Input files are sorted by the number in `line_00.png`, `line_01.png` and so on. With no numbered crops the script writes an empty file. Check the boxes in `output/debug/06_detected_lines.png` before relying on the text.

## Results on real handwriting

The [dataset folder](dataset/) includes 14 reviewed GNHK test pages, 82 reference lines and scripts to fetch the full 687-page dataset. The images and annotations are adapted from [Lee, Chung and Lee, ICDAR 2021](https://github.com/GoodNotes/GNHK-dataset) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Input to the same TrOCR checkpoint | Images | Character error rate | Word error rate |
| --- | ---: | ---: | ---: |
| [Previous C++ crops](https://github.com/stefi19/Handwritten-Text-Recognition/blob/5d86230ac69a1963070bb0d5446ca7f3bedac7ac/results/scores.csv) | 74 | 76.66% | 100.00% |
| [Current C++ crops](results/scores.csv) | 82 | 14.26% | 47.72% |
| [Crops from annotated locations](results/annotated/scores.csv) | 82 | 13.33% | 50.40% |

The automatic run uses the default C++ settings. The comparison uses the dataset's word polygons to form one rectangle per line and crops it directly from the color page. It bypasses deskewing, line detection and grayscale normalization. The difference measures the combined effect of those steps. The comparison requires known line positions and cannot be used to predict text from a new page.

The C++ detector matched the reference line count on 14 of 14 pages, up from 1 of 14. On [eng_AS_059](results/eng_AS_059/debug/06_detected_lines.png), ignoring notebook rules reduced 22 crops to 13. On [eng_AF_031](results/eng_AF_031/debug/06_detected_lines.png), separating touching lines recovered seven crops from a single merged box.

We used these pages to tune the detector. It reads only the photographs, but scores on new pages may differ. Even with the right line count, boxes can clip faint letters or include background. Compare the [automatic text](results/eng_EU_144/recognized.txt) with the [reference](dataset/references/eng_EU_144.txt) to see how TrOCR handles the handwritten times.

To reproduce the results from the repository root, build the executable and activate the environment above. These commands refresh the tracked examples.

```bash
python run_dataset.py
python evaluate.py
python evaluate.py --annotated
python -m unittest discover -s tests -p 'test_*.py'
```

Each page has its own `results/<page>/debug/`, `lines/` and `recognized.txt`. The annotated comparison writes to `results/annotated/`. Both score files contain per-page edit counts. Scoring collapses whitespace to single spaces and keeps case and punctuation. It computes edit distance per page, adds the edits and divides by the total number of reference characters or words. Insertions count as errors, so a word error rate of 100% can include correct words and individual pages can exceed 100%. These results describe the checked-in sample only.

## How the code works

Start in [main.cpp](cpp/src/main.cpp). The program keeps two images of the same page. The **mask** tells us where the ink is. The **grayscale image** supplies the actual pixels we save, so the letters keep their shades of gray.

The loops follow the [Lab1 exercises](https://github.com/stefi19/Peek-a-Cube/blob/main/main.cpp). In `Mat_<uchar>`, `img(i, j)` means row `i`, column `j`. A `Point` uses the opposite order, so the same pixel is `Point(j, i)`. OpenCV provides the image containers, geometry, file reading and writing, and the red rectangles and numbers on the preview. The image processing itself uses C++ loops.

### 1. Find the ink

In [preprocessing.cpp](cpp/src/preprocessing.cpp), `convertToGrayscale` reads blue, green and red as in Lab 2. A weighted average gives one intensity per pixel. Green has the largest weight.

`removeNoise` uses the Gaussian filter from Labs 9 and 11. It averages neighboring pixels across a row, then down a column. Each pass uses weights `1/4, 2/4, 1/4`. Applying both passes gives the same weights as the 3×3 kernel.

`binarizeImage` marks dark ink with 255 and paper with 0. This reverses the black foreground used in the Lab 5 exercises.

- Adaptive thresholding compares each pixel with the Gaussian average of a 31×31 neighborhood minus 15. For example, if the local average is 190, a value of 175 or less counts as ink.
- Otsu uses the 256-bin histogram from Lab 3. It tries each split into dark and light groups. The score is the product of the two group sizes and the squared difference between their mean intensities. The largest score wins.

### 2. Straighten the page

First, `removePageLines` in [segmentation.cpp](cpp/src/segmentation.cpp) scans each row for long horizontal marks. It removes them from the mask, keeping pixels where a letter crosses a rule. The grayscale image stays intact.

We label connected pixels with a queue, then scan each column. A vertical run is a sequence of ink pixels in that column. We count runs at least 4 to 10 pixels tall, depending on the page size. We discard groups with fewer than three such runs and long, thin vertical edges. This keeps notebook rules and page borders from dominating the angle estimate.

`estimateSkewAngle` tries angles from −12° to +12°. It predicts which row each ink pixel would land on and counts the pixels in each row. When the lines are horizontal, more ink lands in the same rows. Squaring the row counts and adding them gives a larger score for that alignment.

The search first uses 0.5° steps and then 0.1° steps near the best angle. Only this search samples the page at a reduced width.

`deskewImage` rotates both full-size images together. It works backward from each output pixel to its source position. The mask takes the nearest pixel to keep values at 0 or 255. Grayscale uses a weighted average of four neighbors. The larger canvas leaves room for the corners.

With `--close`, `closeSmallGaps` applies dilation and then erosion from Lab 7. It checks just three pixels in the same row, so it can fill gaps of one or two pixels without growing letters vertically.

### 3. Find the lines

In [segmentation.cpp](cpp/src/segmentation.cpp), `bfs_traversal` starts at one ink pixel and uses a queue to visit its eight neighbors, including diagonals. It counts pixels and remembers the extreme coordinates. This gives each connected stroke an area and a box. `removeSmallComponents` discards specks smaller than three pixels.

`segmentLines` follows four steps.

1. Count the ink pixels in each row, as in the Lab 4 horizontal projection. Use a threshold of 25% of the busiest nearby row, with a minimum of about 5% of the page peak and at least three pixels. This lets a short last line pass while ignoring thin connections between fuller lines.
2. Scan from top to bottom. A band can contain up to five consecutive weak rows. Keep bands at least eight pixels tall with at least 40 ink pixels in active rows.
3. Assign each connected stroke to the band it overlaps most. Attach any remaining detached marks within eight rows of a line.
4. If two boxes overlap by more than a quarter of the shorter box's height, split them halfway between the bands. Add up to three pixels of margin on each side.

### 4. Save the lines

`normalizeLine` finds the ink bounds in the mask and keeps up to two extra source pixels for soft edges. It crops the same region from the grayscale image. A 100×50 crop becomes 56×28, then a two-pixel white frame makes it 60×32. Shrinking averages the area covered by each new pixel so thin strokes contribute. Enlarging uses the same four-neighbor interpolation as rotation.

The defaults are in [preprocessing.h](cpp/include/preprocessing.h) and [segmentation.h](cpp/include/segmentation.h). If two lines merge, check the projection and try a smaller `maxGap`. If one line splits, try a larger value. Touching lines, curved baselines, ruled paper and multiple columns can still produce incorrect boxes.

## Inspect the results

```text
output/
├── debug/
│   ├── 01_grayscale.png
│   ├── 02_denoised.png
│   ├── 03_binary.png
│   ├── 04_deskewed.png
│   ├── 04_deskewed_binary.png
│   ├── 05_projection.png
│   └── 06_detected_lines.png
└── lines/
    ├── line_00.png
    ├── line_01.png
    └── ...
```

The first binary image shows the threshold result before cleanup. The second shows the exact mask used to locate the lines. Each bar in the projection corresponds to the same row in the deskewed page.

## Tests

[The C++ tests](tests/pipeline_tests.cpp) check channel order, Gaussian weights, local and global thresholds, diagonal connectivity, gap closing, projection counts, detached dots, overlapping strokes, ruled pages, short final lines, borders, blank pages, resizing, padding and rotation in both directions. OpenCV drawing functions create the test fixtures.

Two [HTRPipeline samples](https://github.com/githubharald/HTRPipeline/tree/master/data) gave 5 and 11 lines with both threshold modes. The first page also gave 5 lines when tilted by ±7°. These two additional checks measure line counts only.

To repeat the two sample runs after building, download the images to the ignored build directory.

```bash
mkdir -p build/validation
for i in 1 2; do
  curl -fL "https://raw.githubusercontent.com/githubharald/HTRPipeline/master/data/sample_${i}.png" \
    -o "build/validation/sample_${i}.png"
  ./build/htr_preprocess --input "build/validation/sample_${i}.png" --output_dir "build/sample_${i}"
done
```
