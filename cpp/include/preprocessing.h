#pragma once

#include <opencv2/core.hpp>

using namespace std;
using namespace cv;

Mat_<uchar> convertToGrayscale(const Mat_<Vec3b> &img);
Mat_<uchar> removeNoise(const Mat_<uchar> &gray);
Mat_<uchar> binarizeImage(const Mat_<uchar> &gray, bool useOtsu = false,
                          int blockSize = 31, double thresholdC = 15);
double estimateSkewAngle(const Mat_<uchar> &binary, double maxAngle = 12,
                         double angleStep = 0.5, int maxWidth = 1000);
uchar bilinearPixel(const Mat_<uchar> &img, double y, double x);
void deskewImage(const Mat_<uchar> &gray, const Mat_<uchar> &binary, double angle,
                 Mat &deskewedGray, Mat &deskewedBinary);
Mat_<uchar> closeSmallGaps(const Mat_<uchar> &binary);
