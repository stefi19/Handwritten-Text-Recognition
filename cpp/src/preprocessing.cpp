#include "preprocessing.h"

#include <algorithm>
#include <cmath>
#include <vector>

// Lab 2. OpenCV reads the channels in blue, green, red order.
Mat_<uchar> convertToGrayscale(const Mat_<Vec3b> &img) {
    Mat_<uchar> gray(img.rows, img.cols);
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            uchar B = img(i, j)[0];
            uchar G = img(i, j)[1];
            uchar R = img(i, j)[2];
            gray(i, j) = round(0.299 * R + 0.587 * G + 0.114 * B);
        }
    }
    return gray;
}

// Lab 11. A Gaussian filter can be applied first on rows, then on columns.
static vector<double> createGaussianKernel1D(int w) {
    if (w == 3) {
        return {0.25, 0.5, 0.25};  // Lab 9's 3x3 kernel in two passes
    }
    vector<double> kernel(w);
    double sigma = 0.3 * (w / 2 - 1) + 0.8;
    double sum = 0;
    for (int j = 0; j < w; j++) {
        double x = j - w / 2;
        kernel[j] = exp(-x * x / (2 * sigma * sigma));
        sum += kernel[j];
    }
    for (int j = 0; j < w; j++) {
        kernel[j] /= sum;
    }
    return kernel;
}

static Mat_<uchar> applyGaussian1D(const Mat_<uchar> &img, int w) {
    vector<double> kernel = createGaussianKernel1D(w);
    Mat_<double> temp(img.rows, img.cols);
    Mat_<uchar> result(img.rows, img.cols);

    // Repeat the nearest pixel at the edges so white paper stays white.
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            double sum = 0;
            for (int v = 0; v < w; v++) {
                int j2 = clamp(j + v - w / 2, 0, img.cols - 1);
                sum += img(i, j2) * kernel[v];
            }
            temp(i, j) = sum;
        }
    }
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            double sum = 0;
            for (int u = 0; u < w; u++) {
                int i2 = clamp(i + u - w / 2, 0, img.rows - 1);
                sum += temp(i2, j) * kernel[u];
            }
            result(i, j) = round(sum);
        }
    }
    return result;
}

Mat_<uchar> removeNoise(const Mat_<uchar> &gray) {
    return applyGaussian1D(gray, 3);
}

// Lab 3. Count how often each gray level occurs.
static vector<int> calchist(const Mat_<uchar> &img) {
    vector<int> hist(256, 0);
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            hist[img(i, j)]++;
        }
    }
    return hist;
}

static int otsuThreshold(const Mat_<uchar> &gray) {
    vector<int> hist = calchist(gray);
    double totalSum = 0;
    for (int i = 0; i < 256; i++) {
        totalSum += (double)i * hist[i];
    }

    // Try every split between dark ink and light paper.
    int darkCount = 0;
    double darkSum = 0;
    double bestScore = 0;
    int threshold = 0;
    for (int t = 0; t < 255; t++) {
        darkCount += hist[t];
        darkSum += (double)t * hist[t];
        int lightCount = gray.rows * gray.cols - darkCount;
        if (darkCount == 0 || lightCount == 0) {
            continue;
        }
        double darkMean = darkSum / darkCount;
        double lightMean = (totalSum - darkSum) / lightCount;
        double difference = lightMean - darkMean;
        double score = (double)darkCount * lightCount * difference * difference;
        if (score > bestScore) {
            bestScore = score;
            threshold = t;
        }
    }
    return threshold;
}

Mat_<uchar> binarizeImage(const Mat_<uchar> &gray, bool useOtsu, int blockSize, double thresholdC) {
    Mat_<uchar> binary(gray.rows, gray.cols);
    Mat_<uchar> localMean;
    int globalThreshold = 0;
    if (useOtsu) {
        globalThreshold = otsuThreshold(gray);
    } else {
        CV_Assert(blockSize > 1 && blockSize % 2 == 1);
        localMean = applyGaussian1D(gray, blockSize);
    }

    // Ink is white in the mask, so we can count it in each row.
    for (int i = 0; i < gray.rows; i++) {
        for (int j = 0; j < gray.cols; j++) {
            double threshold = useOtsu ? globalThreshold : localMean(i, j) - thresholdC;
            binary(i, j) = gray(i, j) <= threshold ? 255 : 0;
        }
    }
    return binary;
}

static double computeProjectionScore(const vector<Point> &points, Size size,
                                     double angle) {
    double radians = angle * CV_PI / 180.0;
    double sine = sin(radians);
    double cosine = cos(radians);
    double centerX = (size.width - 1) / 2.0;
    double centerY = (size.height - 1) / 2.0;
    int height = (int)ceil(hypot(size.width, size.height)) + 2;
    vector<int> projection(height, 0);

    for (int i = 0; i < (int)points.size(); i++) {
        double x = points[i].x - centerX;
        double y = points[i].y - centerY;
        int row = (int)round(-sine * x + cosine * y + (height - 1) / 2.0);
        projection[row]++;
    }

    // Aligned text concentrates foreground into fewer rows, increasing sum(H[y]^2).
    double score = 0;
    for (int y = 0; y < height; y++) {
        score += (double)projection[y] * projection[y];
    }
    return score;
}

double estimateSkewAngle(const Mat_<uchar> &binary, double maxAngle, double angleStep,
                         int maxWidth) {
    CV_Assert(maxAngle >= 0 && maxAngle <= 45 && angleStep > 0 && maxWidth > 0);
    // Sample the mask at a smaller resolution only while testing angles.
    int width = min(binary.cols, maxWidth);
    double scale = (double)width / binary.cols;
    int height = max(1, (int)round(binary.rows * scale));
    Size size(width, height);
    vector<Point> points;
    for (int i = 0; i < height; i++) {
        int row = (int)((double)i * binary.rows / height);
        for (int j = 0; j < width; j++) {
            int col = (int)((double)j * binary.cols / width);
            if (binary(row, col) != 0) {
                points.push_back(Point(j, i));
            }
        }
    }
    if (points.size() < 40 || maxAngle == 0) {
        return 0;
    }

    double bestAngle = 0;
    double bestScore = computeProjectionScore(points, size, 0);
    for (double angle = -maxAngle; angle <= maxAngle + 0.0001; angle += angleStep) {
        double score = computeProjectionScore(points, size, angle);
        if (score > bestScore) {
            bestScore = score;
            bestAngle = angle;
        }
    }

    double start = max(-maxAngle, bestAngle - angleStep);
    double end = min(maxAngle, bestAngle + angleStep);
    for (double angle = start; angle <= end + 0.0001; angle += angleStep / 5) {
        double score = computeProjectionScore(points, size, angle);
        if (score > bestScore) {
            bestScore = score;
            bestAngle = angle;
        }
    }
    return bestAngle;
}

// Interpolate between two pixels on each row, then between the rows.
uchar bilinearPixel(const Mat_<uchar> &img, double y, double x) {
    x = clamp(x, 0.0, img.cols - 1.0);
    y = clamp(y, 0.0, img.rows - 1.0);
    int left = (int)x;
    int top = (int)y;
    int right = min(left + 1, img.cols - 1);
    int bottom = min(top + 1, img.rows - 1);
    double dx = x - left;
    double dy = y - top;
    double a = (1 - dx) * img(top, left) + dx * img(top, right);
    double b = (1 - dx) * img(bottom, left) + dx * img(bottom, right);
    return round((1 - dy) * a + dy * b);
}

void deskewImage(const Mat_<uchar> &gray, const Mat_<uchar> &binary, double angle,
                 Mat &deskewedGray, Mat &deskewedBinary) {
    if (abs(angle) < 0.01) {
        deskewedGray = gray.clone();
        deskewedBinary = binary.clone();
        return;
    }

    double radians = angle * CV_PI / 180.0;
    double cosine = cos(radians);
    double sine = sin(radians);
    int width = (int)ceil(gray.cols * abs(cosine) + gray.rows * abs(sine)) + 2;
    int height = (int)ceil(gray.rows * abs(cosine) + gray.cols * abs(sine)) + 2;
    Mat_<uchar> rotatedGray(height, width, (uchar)255);
    Mat_<uchar> rotatedBinary(height, width, (uchar)0);

    // Work backwards from each output pixel so the rotation leaves no holes.
    for (int i = 0; i < height; i++) {
        for (int j = 0; j < width; j++) {
            double x = j - (width - 1) / 2.0;
            double y = i - (height - 1) / 2.0;
            double srcX = x * cosine - y * sine + (gray.cols - 1) / 2.0;
            double srcY = x * sine + y * cosine + (gray.rows - 1) / 2.0;
            int row = round(srcY);
            int col = round(srcX);
            if (row >= 0 && row < gray.rows && col >= 0 && col < gray.cols) {
                rotatedGray(i, j) = bilinearPixel(gray, srcY, srcX);
                rotatedBinary(i, j) = binary(row, col);
            }
        }
    }
    deskewedGray = rotatedGray;
    deskewedBinary = rotatedBinary;
}

// Lab 7. Use only the left and right neighbors to avoid joining rows.
Mat_<uchar> closeSmallGaps(const Mat_<uchar> &binary) {
    Mat_<uchar> dilated(binary.rows, binary.cols);
    Mat_<uchar> closed(binary.rows, binary.cols);
    for (int i = 0; i < binary.rows; i++) {
        for (int j = 0; j < binary.cols; j++) {
            int left = max(0, j - 1);
            int right = min(binary.cols - 1, j + 1);
            dilated(i, j) = max({binary(i, left), binary(i, j), binary(i, right)});
        }
    }
    for (int i = 0; i < binary.rows; i++) {
        for (int j = 0; j < binary.cols; j++) {
            int left = max(0, j - 1);
            int right = min(binary.cols - 1, j + 1);
            closed(i, j) = min({dilated(i, left), dilated(i, j), dilated(i, right)});
        }
    }
    return closed;
}
