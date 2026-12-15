#include "segmentation.h"
#include "preprocessing.h"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <queue>

struct ComponentInfo {
    int area;
    Rect bbox;
};

static ComponentInfo bfs_traversal(const Mat_<uchar> &img, Mat_<int> &labels,
                                   int i, int j, int label) {
    queue<Point> Q;
    Q.push(Point(j, i));
    labels(i, j) = label;
    int area = 0;
    int left = j, right = j, top = i, bottom = i;
    const Point directions[] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1},
                                {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
    while (!Q.empty()) {
        Point p = Q.front();
        Q.pop();
        area++;
        left = min(left, p.x);
        right = max(right, p.x);
        top = min(top, p.y);
        bottom = max(bottom, p.y);

        for (Point dir : directions) {
            Point neighbor = p + dir;
            int x = neighbor.x, y = neighbor.y;
            if (x < 0 || x >= img.cols || y < 0 || y >= img.rows) {
                continue;
            }
            if (img(y, x) != 0 && labels(y, x) == 0) {
                labels(y, x) = label;
                Q.push(neighbor);
            }
        }
    }
    return {area, Rect(left, top, right - left + 1, bottom - top + 1)};
}

static vector<ComponentInfo> bfs_connected_components(const Mat_<uchar> &img, Mat_<int> &labels) {
    labels = Mat_<int>(img.rows, img.cols, 0);
    vector<ComponentInfo> components(1);
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            if (img(i, j) != 0 && labels(i, j) == 0) {
                int label = (int)components.size();
                components.push_back(bfs_traversal(img, labels, i, j, label));
            }
        }
    }
    return components;
}

Mat_<uchar> removeSmallComponents(const Mat_<uchar> &binary, int minArea) {
    Mat_<int> labels;
    vector<ComponentInfo> components = bfs_connected_components(binary, labels);
    Mat_<uchar> clean(binary.rows, binary.cols, (uchar)0);
    for (int i = 0; i < binary.rows; i++) {
        for (int j = 0; j < binary.cols; j++) {
            int label = labels(i, j);
            if (label != 0 && components[label].area >= minArea) {
                clean(i, j) = 255;
            }
        }
    }
    return clean;
}

static Mat_<uchar> removeHorizontalRules(const Mat_<uchar> &binary) {
    Mat_<uchar> clean = binary.clone();
    int minLength = max(40, binary.cols / 20);
    for (int i = 0; i < binary.rows; i++) {
        int start = 0;
        for (int j = 0; j <= binary.cols; j++) {
            if (j < binary.cols && binary(i, j) != 0) {
                continue;
            }
            if (j - start >= minLength) {
                for (int x = start; x < j; x++) {
                    if (i < 4 || i + 4 >= clean.rows || binary(i - 4, x) == 0 || binary(i + 4, x) == 0) {
                        clean(i, x) = 0;
                    }
                }
            }
            start = j + 1;
        }
    }

    return clean;
}

Mat_<uchar> removePageLines(const Mat_<uchar> &binary) {
    Mat_<uchar> clean = removeHorizontalRules(binary);
    Mat_<int> labels;
    vector<ComponentInfo> components = bfs_connected_components(clean, labels);
    int minStroke = clamp(min(binary.rows, binary.cols) / 100, 4, 10);
    vector<int> verticalRuns(components.size(), 0);
    for (int j = 0; j < clean.cols; j++) {
        int length = 0;
        for (int i = 0; i < clean.rows; i++) {
            if (clean(i, j) == 0) {
                length = 0;
            } else {
                length++;
                if (length == minStroke) {
                    verticalRuns[labels(i, j)]++;
                }
            }
        }
    }

    for (int i = 0; i < clean.rows; i++) {
        for (int j = 0; j < clean.cols; j++) {
            int label = labels(i, j);
            Rect box = components[label].bbox;
            bool pageEdge = box.height > 24 && box.height > 6 * box.width;
            if (verticalRuns[label] < 3 || pageEdge) {
                clean(i, j) = 0;
            }
        }
    }
    return clean;
}

vector<int> computeHorizontalProjection(const Mat_<uchar> &binary) {
    vector<int> projection(binary.rows, 0);
    for (int i = 0; i < binary.rows; i++) {
        for (int j = 0; j < binary.cols; j++) {
            if (binary(i, j) != 0) {
                projection[i]++;
            }
        }
    }
    return projection;
}

static vector<Rect> findBands(const vector<int> &projection, int width, int rowThreshold,
                              int maxGap, int minLineHeight, int minLinePixels) {
    vector<Rect> bands;
    int rows = (int)projection.size();
    int i = 0;
    while (i < rows) {
        if (projection[i] < rowThreshold) {
            i++;
            continue;
        }

        int start = i;
        int last = i;
        while (i < rows) {
            if (projection[i] >= rowThreshold) {
                last = i;
            } else if (i - last > maxGap) {
                break;
            }
            i++;
        }
        int pixels = 0;
        for (int row = start; row <= last; row++) {
            pixels += projection[row];
        }
        int height = last - start + 1;
        if (height >= minLineHeight && pixels >= minLinePixels) {
            bands.push_back(Rect(0, start, width, height));
        }
    }
    return bands;
}

static int verticalOverlap(Rect a, Rect b) {
    return min(a.y + a.height, b.y + b.height) - max(a.y, b.y);
}

static vector<Rect> findLineBounds(const vector<Rect> &bands,
                                   const vector<ComponentInfo> &components, int componentGap) {
    vector<Rect> bounds(bands.size());
    vector<Rect> detached;
    for (int i = 1; i < (int)components.size(); i++) {
        Rect box = components[i].bbox;
        int best = -1;
        int bestOverlap = 0;
        for (int j = 0; j < (int)bands.size(); j++) {
            int overlap = verticalOverlap(box, bands[j]);
            if (overlap > bestOverlap) {
                best = j;
                bestOverlap = overlap;
            }
        }
        if (best >= 0) {
            bounds[best] = bounds[best] | box;
        } else {
            detached.push_back(box);
        }
    }

    for (Rect box : detached) {
        int best = -1;
        int bestGap = componentGap + 1;
        for (int j = 0; j < (int)bounds.size(); j++) {
            if (bounds[j].empty()) {
                continue;
            }
            int gap = max(0, -verticalOverlap(box, bounds[j]));
            if (gap < bestGap) {
                bestGap = gap;
                best = j;
            }
        }
        if (best != -1) {
            bounds[best] = bounds[best] | box;
        }
    }

    return bounds;
}

static vector<Rect> separateLines(const vector<Rect> &bands, const vector<Rect> &bounds) {
    vector<Rect> lines;
    int previous = -1;
    for (int i = 0; i < (int)bounds.size(); i++) {
        Rect box = bounds[i];
        if (box.empty()) {
            continue;
        }
        if (previous != -1 && verticalOverlap(lines.back(), box) > min(lines.back().height, box.height) / 4) {
            int middle = (bands[previous].y + bands[previous].height + bands[i].y) / 2;
            Rect both = lines.back() | box;
            lines.back() = Rect(both.x, both.y, both.width, middle - both.y);
            box = Rect(both.x, middle, both.width, both.y + both.height - middle);
        }
        lines.push_back(box);
        previous = i;
    }
    return lines;
}

static vector<Rect> addMargins(const vector<Rect> &lines, Size size, int margin) {
    vector<Rect> padded;
    for (int i = 0; i < (int)lines.size(); i++) {
        int topLimit = 0;
        int bottomLimit = size.height;
        if (i > 0) {
            int middle = (lines[i - 1].y + lines[i - 1].height + lines[i].y) / 2;
            topLimit = min(lines[i].y, middle);
        }
        if (i + 1 < (int)lines.size()) {
            int middle = (lines[i].y + lines[i].height + lines[i + 1].y) / 2;
            bottomLimit = max(lines[i].y + lines[i].height, middle);
        }
        int left = max(0, lines[i].x - margin);
        int right = min(size.width, lines[i].x + lines[i].width + margin);
        int top = max(topLimit, lines[i].y - margin);
        int bottom = min(bottomLimit, lines[i].y + lines[i].height + margin);
        padded.push_back(Rect(left, top, right - left, bottom - top));
    }
    return padded;
}

vector<Rect> segmentLines(const Mat_<uchar> &binary, int minRowPixels, int maxGap,
                          int minLineHeight, int minLinePixels, int componentGap,
                          int margin, double rowThresholdRatio) {
    vector<int> projection = computeHorizontalProjection(binary);
    int peak = 0;
    for (int count : projection) {
        peak = max(peak, count);
    }
    int radius = max(12, binary.rows / 30);
    vector<int> active = projection;
    for (int i = 0; i < binary.rows; i++) {
        int localPeak = 0;
        for (int j = max(0, i - radius); j <= min(binary.rows - 1, i + radius); j++) {
            localPeak = max(localPeak, projection[j]);
        }
        int threshold = (int)round(max(peak / 5, localPeak) * rowThresholdRatio);
        if (projection[i] < threshold) {
            active[i] = 0;
        }
    }
    vector<Rect> bands = findBands(active, binary.cols, minRowPixels, maxGap,
                                   minLineHeight, minLinePixels);
    if (bands.empty()) {
        return {};
    }
    Mat_<int> labels;
    vector<ComponentInfo> components = bfs_connected_components(binary, labels);
    vector<Rect> bounds = findLineBounds(bands, components, componentGap);
    vector<Rect> lines = separateLines(bands, bounds);
    return addMargins(lines, binary.size(), margin);
}

static uchar averagePixel(const Mat_<uchar> &img, int i, int j, int height, int width) {
    double top = (double)i * img.rows / height;
    double bottom = (double)(i + 1) * img.rows / height;
    double left = (double)j * img.cols / width;
    double right = (double)(j + 1) * img.cols / width;
    double sum = 0;
    for (int y = (int)top; y < bottom; y++) {
        double h = min(bottom, y + 1.0) - max(top, (double)y);
        for (int x = (int)left; x < right; x++) {
            double w = min(right, x + 1.0) - max(left, (double)x);
            sum += img(y, x) * w * h;
        }
    }
    return round(sum / ((bottom - top) * (right - left)));
}

Mat_<uchar> normalizeLine(const Mat_<uchar> &gray, const Mat_<uchar> &binary,
                          Rect region, int targetHeight, int padding) {
    CV_Assert(targetHeight > 2 * padding && padding >= 0);
    region = region & Rect(0, 0, gray.cols, gray.rows);
    int left = region.x + region.width;
    int right = -1;
    int top = region.y + region.height;
    int bottom = -1;
    for (int y = region.y; y < region.y + region.height; y++) {
        for (int x = region.x; x < region.x + region.width; x++) {
            if (binary(y, x) != 0) {
                left = min(left, x);
                right = max(right, x);
                top = min(top, y);
                bottom = max(bottom, y);
            }
        }
    }
    if (right == -1) {
        return {};
    }

    left = max(region.x, left - 2);
    right = min(region.x + region.width - 1, right + 2);
    top = max(region.y, top - 2);
    bottom = min(region.y + region.height - 1, bottom + 2);
    Rect crop(left, top, right - left + 1, bottom - top + 1);
    int height = targetHeight - 2 * padding;
    int width = max(1, (int)round((double)crop.width * height / crop.height));
    Mat_<uchar> line = gray(crop);
    Mat_<uchar> result(targetHeight, width + 2 * padding, (uchar)255);

    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            if (height < line.rows) {
                result(i + padding, j + padding) = averagePixel(line, i, j, height, width);
            } else {
                double y = (i + 0.5) * line.rows / height - 0.5;
                double x = (j + 0.5) * line.cols / width - 0.5;
                result(i + padding, j + padding) = bilinearPixel(line, y, x);
            }
        }
    }
    return result;
}

Mat_<Vec3b> drawHorizontalProjection(const vector<int> &projection, int width) {
    Mat_<Vec3b> histogram((int)projection.size(), width, Vec3b(255, 255, 255));
    int peak = 0;
    for (int count : projection) {
        peak = max(peak, count);
    }
    if (peak == 0) {
        return histogram;
    }
    for (int i = 0; i < histogram.rows; i++) {
        int length = (int)ceil((double)projection[i] * width / peak);
        for (int j = 0; j < length; j++) {
            histogram(i, j) = Vec3b(60, 60, 60);
        }
    }
    return histogram;
}

Mat_<Vec3b> drawDetectedLines(const Mat_<uchar> &gray, const vector<Rect> &lines) {
    Mat_<Vec3b> display(gray.rows, gray.cols);
    for (int i = 0; i < gray.rows; i++) {
        for (int j = 0; j < gray.cols; j++) {
            uchar value = gray(i, j);
            display(i, j) = Vec3b(value, value, value);
        }
    }
    for (int i = 0; i < (int)lines.size(); i++) {
        rectangle(display, lines[i], Scalar(0, 0, 255), 1);
        Point position(lines[i].x, max(12, lines[i].y - 3));
        putText(display, to_string(i), position, FONT_HERSHEY_SIMPLEX,
                0.4, Scalar(0, 0, 255), 1);
    }
    return display;
}
