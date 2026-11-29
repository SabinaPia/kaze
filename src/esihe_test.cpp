#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <string>
#include "ESIHE.h"

int main(int argc, char** argv)
{
    // Image path from the command line, or a default one
    std::string path = (argc > 1) ? argv[1] : "datasets/DNIM/night.jpg";

    // Load as grayscale (CV_8UC1, as required by ESIHE)
    cv::Mat src = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (src.empty()) {
        std::cerr << "Could not open image: " << path << std::endl;
        return -1;
    }

    // Apply ESIHE preprocessing
    cv::Mat dst = libKAZE::ESIHE(src);

    // Save results
    cv::Mat side_by_side;
    cv::hconcat(src, dst, side_by_side);

    //compare average brightness before and after ESIHE
    std::cout << "Original mean: " << cv::mean(src)[0]
              << " | ESIHE mean: " << cv::mean(dst)[0] << std::endl;

    // Resizable window, scaled down to a maximum width (display only)
    const int max_w = 1400;
    double scale = std::min(1.0, (double)max_w / side_by_side.cols);
    int w = (int)(side_by_side.cols * scale);
    int h = (int)(side_by_side.rows * scale);

    // Screen resolution
    const int screen_w = 1400;
    const int screen_h = 600;

    cv::namedWindow("Original | ESIHE", cv::WINDOW_NORMAL);
    cv::resizeWindow("Original | ESIHE", w, h);
    cv::moveWindow("Original | ESIHE", (screen_w - w) / 2, (screen_h - h) / 2);
    cv::imshow("Original | ESIHE", side_by_side);
    cv::waitKey(0);

    return 0;
}