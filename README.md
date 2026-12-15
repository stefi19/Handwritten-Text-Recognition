# Handwritten text recognition in C++

Give the program a page of dark handwriting on light paper. It straightens the page, finds each line and saves one grayscale PNG per line in reading order. Every image is 32 pixels high. Its width depends on the writing.

The [project presentation](docs/Handwritten%20Text%20Recognition%20Using%20OpenCV%20C%2B%2B%20and%20Deep%20Learning.pdf) describes the full system. Slides 12–14 cover this C++ stage. The proposed Python model would read the line images and turn them into text. This repository currently stops at the images.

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

`estimateSkewAngle` tries angles from −12° to +12°. It predicts which row each ink pixel would land on and counts the pixels in each row. When the lines are horizontal, more ink lands in the same rows. Squaring the row counts and adding them gives a larger score for that alignment.

The search first uses 0.5° steps and then 0.1° steps near the best angle. Only this search samples the page at a reduced width.

`deskewImage` rotates both full-size images together. It works backward from each output pixel to its source position. The mask takes the nearest pixel to keep values at 0 or 255. Grayscale uses a weighted average of four neighbors. The larger canvas leaves room for the corners.

With `--close`, `closeSmallGaps` applies dilation and then erosion from Lab 7. It checks just three pixels in the same row, so it can fill gaps of one or two pixels without growing letters vertically.

### 3. Find the lines

In [segmentation.cpp](cpp/src/segmentation.cpp), `bfs_traversal` starts at one ink pixel and uses a queue to visit its eight neighbors, including diagonals. It counts pixels and remembers the extreme coordinates. This gives each connected stroke an area and a box. `removeSmallComponents` discards specks smaller than three pixels.

`segmentLines` follows four steps.

1. Count the ink pixels in each row, as in the Lab 4 horizontal projection. A row is active if it has at least three ink pixels and reaches 5% of the busiest row, rounded to the nearest pixel.
2. Scan from top to bottom. A band can contain up to five consecutive weak rows. Keep bands at least eight pixels tall with at least 40 ink pixels.
3. Expand each band to include complete strokes. If one stroke crosses two bands, merge them. Attach detached dots and punctuation to the closest line within eight rows.
4. Add up to three pixels of margin, sharing the empty space between neighboring lines.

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

[The C++ tests](tests/pipeline_tests.cpp) check channel order, Gaussian weights, local and global thresholds, diagonal connectivity, gap closing, projection counts, detached dots, overlapping strokes, borders, blank pages, resizing, padding and rotation in both directions. OpenCV drawing functions create the test fixtures.

Two [HTRPipeline samples](https://github.com/githubharald/HTRPipeline/tree/master/data) gave 5 and 11 lines with both threshold modes. The first page also gave 5 lines when tilted by ±7°. These checks measure line counts only. There is no transcription accuracy measurement yet.

To repeat the two sample runs after building, download the images to the ignored build directory.

```bash
mkdir -p build/validation
for i in 1 2; do
  curl -fL "https://raw.githubusercontent.com/githubharald/HTRPipeline/master/data/sample_${i}.png" \
    -o "build/validation/sample_${i}.png"
  ./build/htr_preprocess --input "build/validation/sample_${i}.png" --output_dir "build/sample_${i}"
done
```
