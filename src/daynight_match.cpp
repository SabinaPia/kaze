#include "./lib/KAZE.h"
#include "./lib/preprocessing.h"

#include <algorithm>
#include <cctype>
#include <iostream>

using namespace std;

static bool g_show = true;
static bool g_csv = false;

const float MAX_H_ERROR = 3;  // Maximum error in pixels to accept an inlier
const float DRATIO = .80;  // NNDR matching value

/* ************************************************************************* */

static void save_descriptors_csv(const string& name, const vector<cv::KeyPoint>& k, const cv::Mat& d) {
  ofstream f(name);
  for (size_t i = 0; i < k.size(); i++) {
    f << k[i].pt.x << "," << k[i].pt.y << "," << k[i].size;
    for (int j = 0; j < d.cols; j++) f << "," << d.at<float>((int)i, j);
    f << "\n";
  }
}

static void save_keypoints(const string& name, const cv::Mat& gray,
                           const vector<cv::KeyPoint>& kpts, bool rich) {
  cv::Mat out;
  cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
  int flags = cv::DrawMatchesFlags::DRAW_OVER_OUTIMG;
  if (rich) flags |= cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS;
  cv::drawKeypoints(out, kpts, out, cv::Scalar(0, 255, 0), flags);
  cv::imwrite(name, out);
}

// Accepts a number (e.g. 9) or a name (e.g. GSURF)
static bool parse_descriptor(const string& text, DESCRIPTOR_TYPE& desc) {
  if (!text.empty() && all_of(text.begin(), text.end(), ::isdigit)) {
    int v = atoi(text.c_str());
    if (v < SURF_UPRIGHT || v > GSURF_EXTENDED) return false;
    desc = DESCRIPTOR_TYPE(v);
    return true;
  }
  string t = text;
  transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return toupper(c); });
  if (t == "SURF_UPRIGHT")         desc = SURF_UPRIGHT;
  else if (t == "SURF")            desc = SURF;
  else if (t == "SURF_EXTENDED")   desc = SURF_EXTENDED;
  else if (t == "MSURF_UPRIGHT")   desc = MSURF_UPRIGHT;
  else if (t == "MSURF")           desc = MSURF;
  else if (t == "MSURF_EXTENDED")  desc = MSURF_EXTENDED;
  else if (t == "GSURF_UPRIGHT")   desc = GSURF_UPRIGHT;
  else if (t == "GSURF")           desc = GSURF;
  else if (t == "GSURF_EXTENDED")  desc = GSURF_EXTENDED;
  else return false;
  return true;
}

static void show_usage() {
  cout << "Usage: daynight_match <day_image> <night_image> [homography.txt] [options]\n"
       << "  The second image is treated as the night image and preprocessed.\n"
       << "  --preprocess <none|he|esihe|he_esihe>   (default: he_esihe)\n"
       << "  --csv                                   print one CSV line instead of the report\n"
       << "  --no_display                            do not open windows\n"
       << "  --soffset, --omax, --dthreshold, --sderivatives, --nsublevels,\n"
       << "  --diffusivity <n>, --descriptor <n|NAME>, --use_fed <0|1>,\n"
       << "  --save_scale_space <0|1>, --verbose\n";
}

static int parse_input_options(KAZEOptions& options, string& img_path1, string& img_path2,
                               string& homography_path, preprocessing::Method& method,
                               int argc, char* argv[]) {
  if (argc < 3 || !strcmp(argv[1], "--help")) {
    show_usage();
    return -1;
  }

  img_path1 = argv[1];
  img_path2 = argv[2];

  int i = 3;
  if (i < argc && strncmp(argv[i], "--", 2) != 0) {
    homography_path = argv[i];
    i++;
  }

  for (; i < argc; i++) {
    string opt = argv[i];

    // Options without value
    if (opt == "--verbose")    { options.verbosity = true; continue; }
    if (opt == "--no_display") { g_show = false; continue; }
    if (opt == "--csv")        { g_csv = true; continue; }
    if (opt == "--help")       { show_usage(); return -1; }

    // Options with value
    if (i + 1 >= argc) {
      cerr << "Missing value for option " << opt << endl;
      return -1;
    }
    string val = argv[++i];

    if (opt == "--soffset")              options.soffset = atof(val.c_str());
    else if (opt == "--omax")            options.omax = atof(val.c_str());
    else if (opt == "--dthreshold")      options.dthreshold = atof(val.c_str());
    else if (opt == "--sderivatives")    options.sderivatives = atof(val.c_str());
    else if (opt == "--nsublevels")      options.nsublevels = atoi(val.c_str());
    else if (opt == "--diffusivity")     options.diffusivity = DIFFUSIVITY_TYPE(atoi(val.c_str()));
    else if (opt == "--save_scale_space") options.save_scale_space = (bool)atoi(val.c_str());
    else if (opt == "--use_fed")         options.use_fed = (bool)atoi(val.c_str());
    else if (opt == "--descriptor") {
      if (!parse_descriptor(val, options.descriptor)) {
        cerr << "Invalid descriptor: " << val << endl;
        return -1;
      }
    }
    else if (opt == "--preprocess") {
      if (!preprocessing::parse_method(val, method)) {
        cerr << "Invalid preprocessing method: " << val << endl;
        return -1;
      }
    }
    else {
      cerr << "Unknown option: " << opt << endl;
      return -1;
    }
  }
  return 0;
}

/* ************************************************************************* */
int main(int argc, char* argv[]) {

  KAZEOptions options;
  options.diffusivity = COMPOSITE_CHARBONNIER_G2;  // 8
  options.descriptor  = SURF_UPRIGHT;              // 0

  cv::Mat img1, img1_32, img2, img2_32, img1_rgb, img2_rgb;
  cv::Mat desc1, desc2, HG;
  string img_path1, img_path2, homography_path;
  preprocessing::Method method = preprocessing::Method::HE_ESIHE;
  float ratio = 0.0;
  vector<cv::KeyPoint> kpts1, kpts2;
  vector<vector<cv::DMatch> > dmatches;
  int nkpts1 = 0, nkpts2 = 0, nmatches = 0, ninliers = 0, noutliers = 0;
  double t1 = 0.0, t2 = 0.0, tkaze = 0.0, tmatch = 0.0;

  if (parse_input_options(options, img_path1, img_path2, homography_path, method, argc, argv))
    return -1;

  // Read both images as grayscale
  img1 = cv::imread(img_path1, 0);
  if (img1.data == NULL) {
    cerr << "Error loading image: " << img_path1 << endl;
    return -1;
  }
 
  img2 = cv::imread(img_path2, 0);
  if (img2.data == NULL) {
    cerr << "Error loading image: " << img_path2 << endl;
    return -1;
  }


  // Read both images in color (only for the color matching visualization)
  cv::Mat img1_color = cv::imread(img_path1, cv::IMREAD_COLOR);
  cv::Mat img2_color = cv::imread(img_path2, cv::IMREAD_COLOR);
  if (img1_color.empty() || img2_color.empty()) {
    cerr << "Error loading color images" << endl;
    return -1;
  }

  cv::Mat he_img      = preprocessing::apply(preprocessing::Method::HE, img2);
  cv::Mat esihe_img   = preprocessing::apply(preprocessing::Method::ESIHE, img2);
  cv::Mat he_esihe_img = preprocessing::apply(preprocessing::Method::HE_ESIHE, img2);

  /*
  cv::imwrite("day_gray_cpp.png",     img1);
  cv::imwrite("night_gray_cpp.png",     img2);
  cv::imwrite("night_he_cpp.png",       he_img);
  cv::imwrite("night_esihe_cpp.png",    esihe_img);
  cv::imwrite("night_he_esihe_cpp.png", he_esihe_img);
  */
  // The second image is the night image: apply the selected preprocessing
  // (on the 8-bit image, before the float conversion)
  img2 = preprocessing::apply(method, img2);

  img1.convertTo(img1_32, CV_32F, 1.0/255.0, 0);
  img2.convertTo(img2_32, CV_32F, 1.0/255.0, 0);

  // Ground truth homography (RANSAC if not available)
  bool use_ransac = false;
  if (homography_path.empty() || read_homography(homography_path, HG) == false)
    use_ransac = true;

  options.img_width = img1.cols;
  options.img_height = img1.rows;
  libKAZE::KAZE evolution1(options);

  options.img_width = img2.cols;
  options.img_height = img2.rows;
  libKAZE::KAZE evolution2(options);

  t1 = cv::getTickCount();

  evolution1.Create_Nonlinear_Scale_Space(img1_32);
  evolution1.Feature_Detection(kpts1);
  //save_keypoints("day_1_detection.png", img1, kpts1, false);
  evolution1.Compute_Descriptors(kpts1, desc1);
  //save_keypoints("day_2_descriptor_rich.png", img1, kpts1, true);
  //save_descriptors_csv("descriptors_day.csv", kpts1, desc1);  

  evolution2.Create_Nonlinear_Scale_Space(img2_32);
  evolution2.Feature_Detection(kpts2);
  //save_keypoints("night_1_detection.png", img2, kpts2, false);
  evolution2.Compute_Descriptors(kpts2, desc2);
  //save_keypoints("night_2_descriptor_rich.png", img2, kpts2, true);
  //save_descriptors_csv("descriptors_night.csv", kpts2, desc2);

  t2 = cv::getTickCount();
  tkaze = 1000.0*(t2-t1) / cv::getTickFrequency();

  nkpts1 = kpts1.size();
  nkpts2 = kpts2.size();

  // ---- Evaluation ----
  const float UMBRAL_PX = 3.0f, SMIN = 0.5f, SMAX = 2.0f;
  const float PLACEBO_DX = 40.f, PLACEBO_DY = 25.f;

  // GT correspondence: centers within <= 3 px and size ratio (night/day) in [0.5, 2.0]
   auto es_corr = [&](const cv::KeyPoint& a, const cv::KeyPoint& b, float dx, float dy) {
    float ex = a.pt.x - (b.pt.x + dx), ey = a.pt.y - (b.pt.y + dy);
    if (ex*ex + ey*ey > UMBRAL_PX*UMBRAL_PX) return false;
    float r = b.size / std::max(a.size, 1e-12f);
    return r >= SMIN && r <= SMAX;
  };

  // N = day keypoints with at least one matching pair in the night image
  auto contar_N = [&](float dx, float dy) {
    int n = 0;
    for (size_t i = 0; i < kpts1.size(); i++)
      for (size_t j = 0; j < kpts2.size(); j++)
        if (es_corr(kpts1[i], kpts2[j], dx, dy)) { n++; break; }
    return n;
  };

  int N  = contar_N(0.f, 0.f);
  int N0 = contar_N(PLACEBO_DX, PLACEBO_DY);

  // Matching (L2, k=2, ratio test)
  vector<cv::Point2f> matches, inliers;
  cv::Ptr<cv::DescriptorMatcher> matcher_l2 = cv::DescriptorMatcher::create("BruteForce");

  t1 = cv::getTickCount();
  if (desc1.rows > 0 && desc2.rows >= 2)
    matcher_l2->knnMatch(desc1, desc2, dmatches, 2);

  for (size_t i = 0; i < dmatches.size(); i++) {
    if (dmatches[i].size() < 2) continue;
    const cv::DMatch& m = dmatches[i][0];
    if (!(m.distance < DRATIO * dmatches[i][1].distance)) continue;

    const cv::KeyPoint& a = kpts1[m.queryIdx];   // day
    const cv::KeyPoint& b = kpts2[m.trainIdx];   // night
    matches.push_back(a.pt);
    matches.push_back(b.pt);
    if (es_corr(a, b, 0.f, 0.f)) {               // match correct GT
      inliers.push_back(a.pt);
      inliers.push_back(b.pt);
    }
  }
  t2 = cv::getTickCount();
  tmatch = 1000.0*(t2-t1) / cv::getTickFrequency();

  nmatches  = matches.size()/2;                  // Nf
  ninliers  = inliers.size()/2;                  // Nc
  noutliers = nmatches - ninliers;
  ratio = nmatches > 0 ? 100.0*((float)ninliers/(float)nmatches) : 0.f;   // precision (%)

  float repetibilidad = nkpts1 ? (float)N  / nkpts1 : 0.f;
  float rep_placebo   = nkpts1 ? (float)N0 / nkpts1 : 0.f;
  float recall        = N      ? (float)ninliers / N : 0.f;

  if (g_csv) {
   // image1,image2,preprocess,kpts1,kpts2,matches,inliers,outliers,ratio,kaze_ms,match_ms,N,repetibilidad,rep_placebo,recall
    cout << img_path1 << "," << img_path2 << "," << preprocessing::name(method) << ","
         << nkpts1 << "," << nkpts2 << "," << nmatches << "," << ninliers << ","
         << noutliers << "," << ratio << "," << tkaze << "," << tmatch << "," 
         << N << "," << repetibilidad << "," << rep_placebo << "," << recall << endl;
  }
  else {
    cout << "Preprocessing (night image): " << preprocessing::name(method) << endl;
    cout << "Number of Keypoints Image 1: " << nkpts1 << endl;
    cout << "Number of Keypoints Image 2: " << nkpts2 << endl;
    cout << "KAZE Features Extraction Time (ms): " << tkaze << endl;
    cout << "Matching Descriptors Time (ms): " << tmatch << endl;
    cout << "Number of Matches: " << nmatches << endl;
    cout << "Number of Inliers: " << ninliers << endl;
    cout << "Number of Outliers: " << noutliers << endl;
    cout << "Inliers Ratio: " << ratio << endl;
    cout << "N (day with pair in night): " << N << endl;
    cout << "Repeatability: " << repetibilidad << endl;
    cout << "Recall: " << recall << endl << endl;
  }

  if (g_show) {
    cvtColor(img1, img1_rgb, cv::COLOR_GRAY2BGR);
    cvtColor(img2, img2_rgb, cv::COLOR_GRAY2BGR);  // already preprocessed

    draw_keypoints(img1_rgb, kpts1);
    draw_keypoints(img2_rgb, kpts2);

    cv::Mat canvas = cv::Mat::zeros(std::max(img1.rows, img2.rows),
                                    img1.cols + img2.cols, CV_8UC3);
    img1_rgb.copyTo(canvas(cv::Rect(0, 0, img1.cols, img1.rows)));
    img2_rgb.copyTo(canvas(cv::Rect(img1.cols, 0, img2.cols, img2.rows)));

    for (size_t i = 0; i + 1 < inliers.size(); i += 2) {
      cv::Point2f p1 = inliers[i];
      cv::Point2f p2 = inliers[i + 1] + cv::Point2f((float)img1.cols, 0.f);
      cv::line(canvas, p1, p2, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    }

    cv::Mat canvas_color = cv::Mat::zeros(std::max(img1_color.rows, img2_color.rows),
                                          img1_color.cols + img2_color.cols, CV_8UC3);
    img1_color.copyTo(canvas_color(cv::Rect(0, 0, img1_color.cols, img1_color.rows)));
    img2_color.copyTo(canvas_color(cv::Rect(img1_color.cols, 0, img2_color.cols, img2_color.rows)));

    cv::RNG rng(12345);
    for (size_t i = 0; i + 1 < inliers.size(); i += 2) {
      cv::Point2f p1 = inliers[i];
      cv::Point2f p2 = inliers[i + 1] + cv::Point2f((float)img1_color.cols, 0.f);
      cv::Scalar color(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
      cv::line(canvas_color, p1, p2, cv::Scalar(0, 255, 0), 1, cv::LINE_AA); // cv::Scalar(0, 255, 0) original -> color
    }
    //cv::imwrite("matches_color.png", canvas_color);

    //cv::namedWindow("Image 1 gray", cv::WINDOW_NORMAL);
    cv::namedWindow("Image 1", cv::WINDOW_NORMAL);
    cv::namedWindow("Image 2 (preprocessed)", cv::WINDOW_NORMAL);
    cv::namedWindow("Matches", cv::WINDOW_NORMAL);
    cv::namedWindow("Matches (color)", cv::WINDOW_NORMAL);
    cv::resizeWindow("Matches", 1200, 400);
    cv::resizeWindow("Matches (color)", 1200, 400);

    //cv::imshow("Image 1 gray", img1);
    cv::imshow("Image 1", img1_rgb);
    cv::imshow("Image 2 (preprocessed)", img2_rgb);
    cv::imshow("Matches", canvas);
    cv::imshow("Matches (color)", canvas_color);

    cv::waitKey(0);
  }

  return 0;
}