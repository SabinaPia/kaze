#include "preprocessing.h"
#include "ESIHE.h"

#include <algorithm>
#include <cctype>

namespace preprocessing {

cv::Mat HE(const cv::Mat& grayscale) {
  CV_Assert(!grayscale.empty() && grayscale.type() == CV_8UC1);
  cv::Mat equalized;
  cv::equalizeHist(grayscale, equalized);
  return equalized;
}

cv::Mat ESIHE(const cv::Mat& grayscale) {
  return libKAZE::ESIHE(grayscale);
}

cv::Mat HE_ESIHE(const cv::Mat& grayscale) {
  return ESIHE(HE(grayscale));
}

bool parse_method(const std::string& text, Method& method) {
  std::string t = text;
  std::transform(t.begin(), t.end(), t.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (t == "none")           method = Method::None;
  else if (t == "he")        method = Method::HE;
  else if (t == "esihe")     method = Method::ESIHE;
  else if (t == "he_esihe")  method = Method::HE_ESIHE;
  else return false;
  return true;
}

const char* name(Method method) {
  switch (method) {
    case Method::HE:       return "HE";
    case Method::ESIHE:    return "ESIHE";
    case Method::HE_ESIHE: return "HE_ESIHE";
    default:               return "none";
  }
}

cv::Mat apply(Method method, const cv::Mat& grayscale) {
  switch (method) {
    case Method::HE:       return HE(grayscale);
    case Method::ESIHE:    return ESIHE(grayscale);
    case Method::HE_ESIHE: return HE_ESIHE(grayscale);
    default:               return grayscale.clone();
  }
}

}