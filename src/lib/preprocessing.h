#ifndef PREPROCESSING_H_
#define PREPROCESSING_H_

#include <opencv2/opencv.hpp>
#include <string>

namespace preprocessing {

enum class Method { None, HE, ESIHE, HE_ESIHE };

// Individual techniques (all expect CV_8UC1)
cv::Mat HE(const cv::Mat& grayscale);        // cv::equalizeHist
cv::Mat ESIHE(const cv::Mat& grayscale);     // wrapper over libKAZE::ESIHE
cv::Mat HE_ESIHE(const cv::Mat& grayscale);  // HE followed by ESIHE

// Helpers to select a method by name
bool parse_method(const std::string& text, Method& method);
const char* name(Method method);
cv::Mat apply(Method method, const cv::Mat& grayscale);

}

#endif