#include "ESIHE.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace libKAZE {

cv::Mat ESIHE(const cv::Mat& grayscale) {
  CV_Assert(grayscale.type() == CV_8UC1);
  CV_Assert(!grayscale.empty());

  const int levels = 256;
  const double pixel_count = static_cast<double>(grayscale.total());
  std::vector<double> histogram(levels, 0.0);

  for (int y = 0; y < grayscale.rows; ++y) {
    const unsigned char* row = grayscale.ptr<unsigned char>(y);
    for (int x = 0; x < grayscale.cols; ++x)
      histogram[row[x]] += 1.0;
  }

  const int clip_limit = static_cast<int>(std::floor(pixel_count / levels + 0.5));
  std::vector<double> clipped(levels, 0.0);
  double clipped_total = 0.0;
  for (int i = 0; i < levels; ++i) {
    clipped[i] = std::min(histogram[i], static_cast<double>(clip_limit));
    clipped_total += clipped[i];
  }
  if (clipped_total == 0.0) {
    clipped = histogram;
    clipped_total = pixel_count;
  }

  double weighted_sum = 0.0;
  for (int i = 0; i < levels; ++i)
    weighted_sum += histogram[i] * i;

  const double exposure = weighted_sum / pixel_count / levels;
  // Keep both sub-histograms in range, including extreme exposure values.
  const int split = std::max(0, std::min(levels - 2,
      static_cast<int>(std::floor(levels * (1.0 - exposure) + 0.5))));

  double lower_total = 0.0;
  double upper_total = 0.0;
  for (int i = 0; i <= split; ++i)
    lower_total += clipped[i];
  for (int i = split + 1; i < levels; ++i)
    upper_total += clipped[i];

  std::vector<double> lower_cdf(levels, 0.0);
  std::vector<double> upper_cdf(levels, 0.0);
  double cumulative = 0.0;
  for (int i = 0; i <= split; ++i) {
    cumulative += clipped[i];
    if (lower_total > 0.0)
      lower_cdf[i] = cumulative / lower_total;
  }

  cumulative = 0.0;
  for (int i = split + 1; i < levels; ++i) {
    cumulative += clipped[i];
    if (upper_total > 0.0)
      upper_cdf[i] = cumulative / upper_total;
  }

  cv::Mat enhanced(grayscale.size(), CV_8UC1);
  for (int y = 0; y < grayscale.rows; ++y) {
    const unsigned char* source = grayscale.ptr<unsigned char>(y);
    unsigned char* destination = enhanced.ptr<unsigned char>(y);
    for (int x = 0; x < grayscale.cols; ++x) {
      const int value = source[x];
      double mapped;
      if (value <= split) {
        mapped = lower_total > 0.0 ? split * lower_cdf[value] : value;
      }
      else {
        mapped = upper_total > 0.0
            ? (split + 1) + (levels - 1 - split) * upper_cdf[value]
            : value;
      }
      destination[x] = static_cast<unsigned char>(
          std::max(0.0, std::min(255.0, std::floor(mapped + 0.5))));
    }
  }

  return enhanced;
}

}
