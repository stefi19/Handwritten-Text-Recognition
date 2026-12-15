#pragma once

#include <opencv2/core.hpp>
#include <vector>

using namespace std;
using namespace cv;

Mat_<uchar> removeSmallComponents(const Mat_<uchar> &binary, int minArea = 3);
Mat_<uchar> removePageLines(const Mat_<uchar> &binary);
vector<int> computeHorizontalProjection(const Mat_<uchar> &binary);
vector<Rect> segmentLines(const Mat_<uchar> &binary, int minRowPixels = 3,
                          int maxGap = 5, int minLineHeight = 8,
                          int minLinePixels = 40, int componentGap = 8,
                          int margin = 3, double rowThresholdRatio = 0.25);
Mat_<uchar> normalizeLine(const Mat_<uchar> &gray, const Mat_<uchar> &binary,
                          Rect region, int targetHeight = 32, int padding = 2);
Mat_<Vec3b> drawHorizontalProjection(const vector<int> &projection, int width = 400);
Mat_<Vec3b> drawDetectedLines(const Mat_<uchar> &gray, const vector<Rect> &lines);
