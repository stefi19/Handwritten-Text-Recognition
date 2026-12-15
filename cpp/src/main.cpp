#include "preprocessing.h"
#include "segmentation.h"

#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

void printUsage() {
    cout << "Usage: ./htr_preprocess --input image.png --output_dir output\n"
         << "       [--threshold adaptive|otsu] [--no-deskew] [--close]\n";
}

void saveImage(const fs::path &path, const Mat &image) {
    if (!imwrite(path.string(), image)) {
        throw runtime_error("Could not save image: " + path.string());
    }
}

void removeOldLines(const fs::path &linesDir) {
    // Remove only previous numbered line exports, including after a blank input.
    for (const fs::directory_entry& entry : fs::directory_iterator(linesDir)) {
        string name = entry.path().filename().string();
        bool numberedLine = name.size() > 9 && name.substr(0, 5) == "line_" &&
                            name.substr(name.size() - 4) == ".png";
        for (int i = 5; numberedLine && i < (int)name.size() - 4; i++) {
            if (name[i] < '0' || name[i] > '9') {
                numberedLine = false;
            }
        }
        if (entry.is_regular_file() && numberedLine) {
            fs::remove(entry.path());
        }
    }
}

int main(int argc, char** argv) {
    string inputPath;
    string outputDir = "output";
    bool useOtsu = false;
    bool useDeskew = true;
    bool useClosing = false;

    for (int i = 1; i < argc; i++) {
        string argument = argv[i];
        if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        }
        if (argument == "--no-deskew") {
            useDeskew = false;
        } else if (argument == "--close") {
            useClosing = true;
        } else if ((argument == "--input" || argument == "--output_dir" ||
                    argument == "--threshold") && i + 1 < argc) {
            string value = argv[++i];
            if (argument == "--input") {
                inputPath = value;
            } else if (argument == "--output_dir") {
                outputDir = value;
            } else if (value == "otsu") {
                useOtsu = true;
            } else if (value == "adaptive") {
                useOtsu = false;
            } else {
                cerr << "Threshold must be adaptive or otsu.\n";
                return 1;
            }
        } else {
            cerr << "Unknown option or missing value: " << argument << '\n';
            printUsage();
            return 1;
        }
    }
    if (inputPath.empty() || outputDir.empty()) {
        printUsage();
        return 1;
    }

    try {
        Mat_<Vec3b> image = imread(inputPath, IMREAD_COLOR);
        if (image.empty()) {
            cerr << "Could not read image: " << inputPath << '\n';
            return 1;
        }

        // 1. Find the ink. Keep a grayscale copy for the final line images.
        Mat_<uchar> gray = convertToGrayscale(image);
        Mat_<uchar> denoised = removeNoise(gray);
        Mat_<uchar> binary = binarizeImage(denoised, useOtsu);
        Mat_<uchar> clean = removeSmallComponents(binary);

        // 2. Straighten both images by the same angle.
        double angle = 0;
        if (useDeskew) {
            angle = estimateSkewAngle(clean);
        }
        Mat deskewedGray, deskewedBinary;
        deskewImage(denoised, clean, angle, deskewedGray, deskewedBinary);
        if (useClosing) {
            deskewedBinary = closeSmallGaps(deskewedBinary);
        }
        if (angle != 0 || useClosing) {
            deskewedBinary = removeSmallComponents(deskewedBinary);
        }

        // 3. Locate the lines from top to bottom.
        vector<Rect> lines = segmentLines(deskewedBinary);
        vector<int> projection = computeHorizontalProjection(deskewedBinary);

        // 4. Save the intermediate steps and one grayscale image per line.
        fs::path debugDir = fs::path(outputDir) / "debug";
        fs::path linesDir = fs::path(outputDir) / "lines";
        fs::create_directories(debugDir);
        fs::create_directories(linesDir);

        removeOldLines(linesDir);

        saveImage(debugDir / "01_grayscale.png", gray);
        saveImage(debugDir / "02_denoised.png", denoised);
        saveImage(debugDir / "03_binary.png", binary);
        saveImage(debugDir / "04_deskewed.png", deskewedGray);
        saveImage(debugDir / "04_deskewed_binary.png", deskewedBinary);
        saveImage(debugDir / "05_projection.png", drawHorizontalProjection(projection));
        saveImage(debugDir / "06_detected_lines.png", drawDetectedLines(deskewedGray, lines));

        for (int i = 0; i < (int)lines.size(); i++) {
            Mat_<uchar> normalized = normalizeLine(deskewedGray, deskewedBinary, lines[i]);
            ostringstream name;
            name << "line_" << setw(2) << setfill('0') << i << ".png";
            saveImage(linesDir / name.str(), normalized);
        }

        cout << "Deskew correction angle: " << fixed << setprecision(2) << angle << " degrees\n";
        cout << "Total detected lines: " << lines.size() << '\n';
        cout << "Saved results to: " << outputDir << '\n';
    } catch (const exception& error) {
        cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
