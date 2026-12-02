#include "line_follower/bev_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace line_follower
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

void stamp_bev_circle(
  std::array<uint8_t, kBevCells> & grid,
  double d_center,
  double y_center,
  double radius_m,
  uint8_t cell_val)
{
  const int r_cells = static_cast<int>(std::ceil(radius_m / kBevRes));
  int cr = 0, cc = 0;
  if (!BevDwaPlanner::metric_to_cell(d_center, y_center, cr, cc)) {
    // Allow partial overlap even if center is slightly outside
    cr = static_cast<int>(std::floor((d_center - kBevDMin) / kBevRes));
    cc = static_cast<int>(std::floor((kBevYMax - y_center) / kBevRes));
  }
  const double r2 = radius_m * radius_m;
  for (int dr = -r_cells; dr <= r_cells; ++dr) {
    const int r = cr + dr;
    if (r < 0 || r >= kBevRows) {
      continue;
    }
    const double dm = (kBevDMin + (static_cast<double>(r) + 0.5) * kBevRes) - d_center;
    for (int dc = -r_cells; dc <= r_cells; ++dc) {
      const int c = cc + dc;
      if (c < 0 || c >= kBevCols) {
        continue;
      }
      const double ym = (kBevYMax - (static_cast<double>(c) + 0.5) * kBevRes) - y_center;
      if (dm * dm + ym * ym <= r2) {
        const size_t idx = static_cast<size_t>(r * kBevCols + c);
        // Never downgrade +30s no_entry to +10s cone
        if (grid[idx] != BEV_OBS_NO_ENTRY) {
          grid[idx] = cell_val;
        }
      }
    }
  }
}

// True red-pixel test on original BGR pixels, using the same HSV thresholds as the
// ROI red mask. Used by the "cone body standing above the blob" check (Task 4(2)).
int count_red_in_rect(
  const cv::Mat & frame_bgr,
  const cv::Rect & rect,
  const BevMapperConfig & cfg)
{
  const cv::Rect clipped = rect & cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
  if (clipped.width <= 0 || clipped.height <= 0) {
    return 0;
  }
  cv::Mat hsv;
  cv::cvtColor(frame_bgr(clipped), hsv, cv::COLOR_BGR2HSV);
  cv::Mat m1, m2, red;
  cv::inRange(
    hsv,
    cv::Scalar(cfg.red_h_low_1, cfg.red_s_min, cfg.red_v_min),
    cv::Scalar(cfg.red_h_high_1, 255, 255),
    m1);
  cv::inRange(
    hsv,
    cv::Scalar(cfg.red_h_low_2, cfg.red_s_min, cfg.red_v_min),
    cv::Scalar(cfg.red_h_high_2, 255, 255),
    m2);
  cv::bitwise_or(m1, m2, red);
  return cv::countNonZero(red);
}

// Task 5: 2D flood fill from the bottom-centre white road seed, blocked by the
// hard-wall mask (blue mat | dark tape border), hardened for on-car use:
//  - seal 1-pixel tape pinholes with a 3x3 dilation BEFORE filling (validated
//    digit sticker boxes are re-carved out AFTER dilation so their ink stays open);
//  - run the BFS at HALF resolution with ONE preallocated index queue (RDK X5 ARM:
//    ~50k cells instead of ~200k, a single small allocation per frame);
//  - use a 4-neighbourhood so a diagonal tape gap can never leak the flood onto
//    the bright reflective floor beyond the border.
// Traversal still fills any non-wall cell (small road holes / digit ink), matching the
// original design; the leak is stopped at its ROOT by the sealed barrier, not by a
// white_full>0 gate (an overexposed grey floor is itself L>=75, so such a gate would
// not help and would re-break hole filling). The half-res mask is upscaled with
// INTER_NEAREST for the downstream full-resolution LUT projection.
void flood_fill_road(
  const cv::Mat & white_full,
  const cv::Mat & hard_wall_mask,
  const std::vector<cv::Rect> & digit_exempt_rects,
  int r_top,
  cv::Mat & road_span)
{
  const int img_w = white_full.cols;
  const int rows = white_full.rows;
  road_span.create(rows, img_w, CV_8UC1);
  road_span.setTo(cv::Scalar(0));
  if (rows <= 0 || img_w <= 0) {
    return;
  }

  // Digit sticker boxes: never mark their dark ink as wall; allow them to be
  // filled as part of the road span. Rect coordinates are full-image pixels.
  cv::Mat exempt(rows, img_w, CV_8UC1, cv::Scalar(0));
  for (const auto & rect : digit_exempt_rects) {
    if (rect.width <= 6 || rect.height <= 6 || rect.width > static_cast<int>(0.35 * img_w)) {
      continue;
    }
    const int x1 = std::clamp(rect.x + 2, 0, img_w);
    const int x2 = std::clamp(rect.x + rect.width - 2, 0, img_w);
    const int y1 = std::clamp(rect.y - r_top + 2, 0, rows);
    const int y2 = std::clamp(rect.y + rect.height - r_top - 2, 0, rows);
    if (x2 > x1 && y2 > y1) {
      exempt(cv::Rect(x1, y1, x2 - x1, y2 - y1)).setTo(cv::Scalar(1));
    }
  }

  // Seal 1-pixel holes in the black tape / blue border, then re-open the
  // validated digit boxes (dilation would otherwise grow the border back in).
  const cv::Mat k_wall = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::Mat wall_dilated;
  cv::dilate(hard_wall_mask, wall_dilated, k_wall);
  wall_dilated.setTo(cv::Scalar(0), exempt);

  // Conservative half-res downsample: a small cell is WALL if ANY of its 2x2
  // source pixels is wall (max-pool OR, never drop a thin border), and is
  // seed-eligible if ANY source pixel is white road or a digit box.
  const int sw = (img_w + 1) / 2;
  const int sh = (rows + 1) / 2;
  cv::Mat wall_s(sh, sw, CV_8UC1, cv::Scalar(0));
  cv::Mat seed_s(sh, sw, CV_8UC1, cv::Scalar(0));
  for (int sy = 0; sy < sh; ++sy) {
    for (int sx = 0; sx < sw; ++sx) {
      uint8_t wall = 0;
      uint8_t seed = 0;
      for (int dy = 0; dy < 2; ++dy) {
        const int y = sy * 2 + dy;
        if (y >= rows) { continue; }
        for (int dx = 0; dx < 2; ++dx) {
          const int x = sx * 2 + dx;
          if (x >= img_w) { continue; }
          const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(img_w) + static_cast<size_t>(x);
          wall |= wall_dilated.data[idx];
          seed |= white_full.data[idx];
          if (exempt.data[idx] != 0) { seed = 255; }
        }
      }
      const size_t sidx = static_cast<size_t>(sy) * static_cast<size_t>(sw) + static_cast<size_t>(sx);
      wall_s.data[sidx] = wall;
      seed_s.data[sidx] = seed;
    }
  }

  cv::Mat road_s(sh, sw, CV_8UC1, cv::Scalar(0));
  std::vector<int> queue;
  queue.reserve(static_cast<size_t>(sh) * static_cast<size_t>(sw));
  auto enqueue = [&](int idx) {
    if (road_s.data[idx] != 0 || wall_s.data[idx] != 0) {
      return;
    }
    road_s.data[idx] = 255;
    queue.push_back(idx);
  };

  // Single seed: the road pixel nearest the bottom-centre exit. A reflective
  // patch beyond the (now sealed) tape is a different component, never reached.
  const int cx = sw / 2;
  const int cy = sh - 1;
  long long best_d2 = (1LL << 60);
  int sx = -1;
  int sy = -1;
  for (int y = 0; y < sh; ++y) {
    for (int x = 0; x < sw; ++x) {
      const size_t sidx = static_cast<size_t>(y) * static_cast<size_t>(sw) + static_cast<size_t>(x);
      if (wall_s.data[sidx] != 0 || seed_s.data[sidx] == 0) {
        continue;
      }
      const long long dx = static_cast<long long>(x) - static_cast<long long>(cx);
      const long long dy = static_cast<long long>(cy) - static_cast<long long>(y);
      const long long d2 = dx * dx + 4 * dy * dy;
      if (d2 < best_d2) {
        best_d2 = d2;
        sx = x;
        sy = y;
      }
    }
  }
  if (sx >= 0) {
    enqueue(sy * sw + sx);
  }

  constexpr int dx4[4] = {-1, 1, 0, 0};
  constexpr int dy4[4] = {0, 0, -1, 1};
  for (size_t head = 0; head < queue.size(); ++head) {
    const int idx = queue[head];
    const int x = idx % sw;
    const int y = idx / sw;
    for (int k = 0; k < 4; ++k) {
      const int nx = x + dx4[k];
      const int ny = y + dy4[k];
      if (nx < 0 || nx >= sw || ny < 0 || ny >= sh) {
        continue;
      }
      enqueue(ny * sw + nx);
    }
  }

  cv::resize(road_s, road_span, cv::Size(img_w, rows), 0.0, 0.0, cv::INTER_NEAREST);
}

void extract_red_obstacles_common(
  const cv::Mat & frame_bgr,
  const cv::Mat & lower_hsv,
  const cv::Mat & road_span,
  int r_top,
  const GroundProjector & projector,
  const BevMapperConfig & cfg,
  std::array<uint8_t, kBevCells> * opt_out_grid,
  std::vector<EdgeObstacleBox> * opt_out_obstacles,
  std::vector<BevRedOverlayBox> & out_red_boxes,
  const std::vector<cv::Rect> * digit_exempt_rects = nullptr)
{
  const int img_w = frame_bgr.cols;
  const int img_h = frame_bgr.rows;
  const int full_roi_h = lower_hsv.rows;
  if (full_roi_h <= 0 || road_span.empty()) {
    return;
  }

  cv::Mat rmask1, rmask2, red_mask;
  cv::inRange(
    lower_hsv,
    cv::Scalar(cfg.red_h_low_1, cfg.red_s_min, cfg.red_v_min),
    cv::Scalar(cfg.red_h_high_1, 255, 255),
    rmask1);
  cv::inRange(
    lower_hsv,
    cv::Scalar(cfg.red_h_low_2, cfg.red_s_min, cfg.red_v_min),
    cv::Scalar(cfg.red_h_high_2, 255, 255),
    rmask2);
  cv::bitwise_or(rmask1, rmask2, red_mask);

  // Gate candidate red blobs to road_span (generous horizontal padding keeps border/close
  // cones intact even when border crawling stopped right at the cone's front/inner rim)
  cv::Mat road_gate;
  const int pad_x = std::clamp(cfg.cone_road_gate_pad_px, 4, 48);
  const cv::Mat k_gate = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * pad_x + 1, 15));
  cv::dilate(road_span, road_gate, k_gate);

  const cv::Mat k_open = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  const cv::Mat k_close = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(11, 9));
  cv::Mat red_clean, red_grouped;
  cv::morphologyEx(red_mask, red_clean, cv::MORPH_OPEN, k_open);
  // Exempt validated flat colored/noisy bonus digits so reddish sticker art never poses as +30s no-entry!
  if (digit_exempt_rects != nullptr) {
    for (const auto & dr : *digit_exempt_rects) {
      if (dr.width <= 6 || dr.height <= 6 || dr.width >= static_cast<int>(0.26 * img_w)) {
        continue;
      }
      const cv::Rect roi_local =
        cv::Rect(dr.x - 2, dr.y - r_top - 2, dr.width + 4, dr.height + 4) &
        cv::Rect(0, 0, img_w, full_roi_h);
      if (roi_local.width <= 0 || roi_local.height <= 0) {
        continue;
      }
      bool cone_above = false;
      const int check_h = std::min(36, std::max(0, dr.y - 4));
      if (check_h >= 12) {
        const cv::Rect above_box(
          std::clamp(dr.x, 0, img_w - 1),
          std::max(0, dr.y - check_h),
          std::clamp(dr.width, 1, img_w - std::clamp(dr.x, 0, img_w - 1)),
          check_h);
        if (count_red_in_rect(frame_bgr, above_box, cfg) >= std::max(24, dr.width / 2)) {
          cone_above = true;
        }
      }
      if (!cone_above) {
        red_clean(roi_local).setTo(cv::Scalar(0));
        // Clear pale/pastel-pink fringe around YOLO digit boxes while preserving deep crimson red
        const int pad_x = std::clamp(dr.width / 6, 3, 6);
        const int pad_y = std::clamp(dr.height / 6, 3, 6);
        const cv::Rect halo_local =
          cv::Rect(
            dr.x - pad_x, dr.y - r_top - pad_y,
            dr.width + 2 * pad_x, dr.height + 2 * pad_y) &
          cv::Rect(0, 0, img_w, full_roi_h);
        for (int py = halo_local.y; py < halo_local.y + halo_local.height; ++py) {
          uint8_t * rc_row = red_clean.ptr<uint8_t>(py);
          const cv::Vec3b * hsv_row = lower_hsv.ptr<cv::Vec3b>(py);
          const cv::Vec3b * bgr_row = frame_bgr.ptr<cv::Vec3b>(r_top + py);
          for (int px = halo_local.x; px < halo_local.x + halo_local.width; ++px) {
            if (rc_row[px] == 0) {
              continue;
            }
            const int s_val = static_cast<int>(hsv_row[px][1]);
            const int v_val = static_cast<int>(hsv_row[px][2]);
            const int rb_diff =
              static_cast<int>(bgr_row[px][2]) - static_cast<int>(bgr_row[px][0]);
            if (v_val >= 155 && (s_val < 145 || rb_diff < 75)) {
              rc_row[px] = 0;
            }
          }
        }
      }
    }
  }
  cv::morphologyEx(red_clean, red_grouped, cv::MORPH_CLOSE, k_close);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(red_grouped, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  std::vector<cv::Rect> blobs;
  for (const auto & cnt : contours) {
    if (cv::contourArea(cnt) < cfg.min_red_area_px) {
      continue;
    }
    const cv::Rect r = cv::boundingRect(cnt);
    if (r.width < 6 || r.height < 6) {
      continue;
    }
    blobs.push_back(r);
  }

  // Merge fragmented strips belonging to the same hollow red no-entry patch or split cone
  bool merged = true;
  while (merged && blobs.size() >= 2) {
    merged = false;
    for (size_t i = 0; i < blobs.size() && !merged; ++i) {
      for (size_t j = i + 1; j < blobs.size(); ++j) {
        const cv::Rect & a = blobs[i];
        const cv::Rect & b = blobs[j];
        const int dx = std::max(0, std::max(a.x - (b.x + b.width), b.x - (a.x + a.width)));
        const int dy = std::max(0, std::max(a.y - (b.y + b.height), b.y - (a.y + a.height)));
        const bool base_merge = (dx <= 22 && dy <= 16);
        const int min_w = std::min(a.width, b.width);
        const double ua = static_cast<double>(a.x) + 0.5 * static_cast<double>(a.width);
        const double ub = static_cast<double>(b.x) + 0.5 * static_cast<double>(b.width);
        const bool horiz_overlap = (dx == 0);
        const bool cone_split_merge =
          (horiz_overlap || std::abs(ua - ub) <= std::max(24.0, 0.7 * static_cast<double>(min_w))) &&
          dy <= 34;
        if (base_merge || cone_split_merge) {
          const cv::Rect u = a | b;
          if (u.width <= static_cast<int>(0.55 * img_w)) {
            blobs[i] = u;
            blobs.erase(blobs.begin() + static_cast<std::ptrdiff_t>(j));
            merged = true;
            break;
          }
        }
      }
    }
  }

  struct ClassifiedRedBlob
  {
    cv::Rect r_roi;
    bool is_3d_cone{false};
  };
  std::vector<ClassifiedRedBlob> classified_blobs;
  classified_blobs.reserve(blobs.size());

  for (const auto & r_roi : blobs) {
    const int band_y0 = std::clamp(r_roi.y + r_roi.height / 2, 0, full_roi_h - 1);
    const int band_y1 = std::clamp(r_roi.y + r_roi.height, band_y0 + 1, full_roi_h);
    const int band_x0 = std::clamp(r_roi.x, 0, img_w - 1);
    const int band_x1 = std::clamp(r_roi.x + r_roi.width, band_x0 + 1, img_w);
    const cv::Rect lower_half(band_x0, band_y0, band_x1 - band_x0, band_y1 - band_y0);
    if (cv::countNonZero(road_gate(lower_half)) < 6) {
      continue;
    }

    const int raw_red_px = cv::countNonZero(red_clean(r_roi));
    const double fill_ratio =
      static_cast<double>(raw_red_px) / std::max(1.0, static_cast<double>(r_roi.area()));
    const double aspect_hw =
      static_cast<double>(r_roi.height) / std::max(1.0, static_cast<double>(r_roi.width));

    bool red_above_roi = false;
    if (r_roi.y <= 4 && r_top >= 12) {
      const int check_h = std::min(24, r_top);
      const cv::Rect above_rect(
        std::clamp(r_roi.x, 0, img_w - 1),
        r_top - check_h,
        std::clamp(r_roi.width, 1, img_w - r_roi.x),
        check_h);
      cv::Mat above_hsv, am1, am2, am;
      cv::cvtColor(frame_bgr(above_rect), above_hsv, cv::COLOR_BGR2HSV);
      cv::inRange(
        above_hsv,
        cv::Scalar(cfg.red_h_low_1, cfg.red_s_min, cfg.red_v_min),
        cv::Scalar(cfg.red_h_high_1, 255, 255),
        am1);
      cv::inRange(
        above_hsv,
        cv::Scalar(cfg.red_h_low_2, cfg.red_s_min, cfg.red_v_min),
        cv::Scalar(cfg.red_h_high_2, 255, 255),
        am2);
      cv::bitwise_or(am1, am2, am);
      red_above_roi = (cv::countNonZero(am) >= std::max(12, above_rect.area() / 10));
    }

    bool is_3d_cone = red_above_roi || (aspect_hw > 0.68 && fill_ratio > 0.30);

    // Tall red cone clipped by left/right frame border or extending continuously above road top
    const bool touches_side_edge = (r_roi.x <= 4) || ((r_roi.x + r_roi.width) >= img_w - 4);
    if (!is_3d_cone && touches_side_edge && r_roi.height >= 35) {
      is_3d_cone = true;
    }

    if (!is_3d_cone) {
      const int band_top = std::max(0, r_top + r_roi.y - 90);
      const int band_bot = std::min(img_h, r_top + r_roi.y);
      if (band_bot > band_top) {
        const int strip_x = std::clamp(r_roi.x, 0, img_w - 1);
        const int strip_w = std::clamp(r_roi.width, 1, img_w - strip_x);
        cv::Rect above_rect(strip_x, band_top, strip_w, band_bot - band_top);
        const int red_above_count = count_red_in_rect(frame_bgr, above_rect, cfg);
        const int red_here = cv::countNonZero(red_clean(r_roi));
        const int threshold = std::max(24, (r_roi.width * 18) / 10);
        if (red_above_count >= threshold &&
          red_above_count >= std::max(12, red_here / 2))
        {
          is_3d_cone = true;
        } else if (red_above_count >= std::max(18, strip_w / 2) && r_roi.height >= 28 &&
          (static_cast<double>(r_roi.height) / std::max(1, r_roi.width)) > 0.55)
        {
          is_3d_cone = true;
        }
      }
    }
    // Reject flat pale/pastel-pink printed digit cards while keeping deep crimson red tape & 3D cones
    if (!is_3d_cone && raw_red_px >= 6) {
      double sum_s = 0.0;
      double sum_v = 0.0;
      double sum_rb = 0.0;
      int cnt_px = 0;
      for (int py = r_roi.y; py < r_roi.y + r_roi.height; ++py) {
        const uint8_t * rc_row = red_clean.ptr<uint8_t>(py);
        const cv::Vec3b * hsv_row = lower_hsv.ptr<cv::Vec3b>(py);
        const cv::Vec3b * bgr_row = frame_bgr.ptr<cv::Vec3b>(r_top + py);
        for (int px = r_roi.x; px < r_roi.x + r_roi.width; ++px) {
          if (rc_row[px] == 0) {
            continue;
          }
          sum_s += static_cast<double>(hsv_row[px][1]);
          sum_v += static_cast<double>(hsv_row[px][2]);
          sum_rb += static_cast<double>(
            static_cast<int>(bgr_row[px][2]) - static_cast<int>(bgr_row[px][0]));
          cnt_px++;
        }
      }
      if (cnt_px >= 6) {
        const double mean_s = sum_s / static_cast<double>(cnt_px);
        const double mean_v = sum_v / static_cast<double>(cnt_px);
        const double mean_rb = sum_rb / static_cast<double>(cnt_px);
        if (mean_v >= 165.0 && mean_s < 145.0 && mean_rb < 68.0) {
          continue;
        }
      }
    }

    classified_blobs.push_back(ClassifiedRedBlob{r_roi, is_3d_cone});
  }

  for (size_t i = 0; i < classified_blobs.size(); ++i) {
    if (classified_blobs[i].is_3d_cone) {
      continue;
    }
    const cv::Rect & sub = classified_blobs[i].r_roi;
    const double sub_u = static_cast<double>(sub.x) + 0.5 * static_cast<double>(sub.width);
    for (size_t j = 0; j < classified_blobs.size(); ++j) {
      if (i == j || !classified_blobs[j].is_3d_cone) {
        continue;
      }
      const cv::Rect & cone = classified_blobs[j].r_roi;
      const double cone_u = static_cast<double>(cone.x) + 0.5 * static_cast<double>(cone.width);
      const int cone_bot = cone.y + cone.height;
      const bool horiz_aligned = std::abs(sub_u - cone_u) <= std::max(36.0, 0.85 * cone.width);
      const bool directly_below = (sub.y >= cone.y) && (sub.y <= cone_bot + 45);
      if (horiz_aligned && directly_below) {
        classified_blobs[j].r_roi = cone | sub;
        classified_blobs.erase(classified_blobs.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < j) {
          --j;
        }
        --i;
        break;
      }
    }
  }

  for (const auto & cb : classified_blobs) {
    const cv::Rect & r_roi = cb.r_roi;
    const bool is_3d_cone = cb.is_3d_cone;

    const double v_bot_full = static_cast<double>(r_top + r_roi.y + r_roi.height - 1);
    const double u_center_full = static_cast<double>(r_roi.x) + 0.5 * static_cast<double>(r_roi.width);
    double d_base = 0.0, y_base = 0.0;
    if (!projector.pixel_to_ground(u_center_full, v_bot_full, d_base, y_base)) {
      continue;
    }
    const double d_floor = is_3d_cone ? -0.02 : 0.02;
    if (d_base < d_floor || d_base > 1.25 || std::abs(y_base) > 0.72) {
      continue;
    }

    EdgeObstacleBox box_m{};
    box_m.is_no_entry = !is_3d_cone;
    box_m.touches_frame_border =
      (r_roi.x <= 6) || ((r_roi.x + r_roi.width) >= img_w - 6) ||
      ((r_roi.y + r_roi.height) >= full_roi_h - 6);

    if (is_3d_cone) {
      double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
      double radius = 0.070;
      if (projector.pixel_to_ground(static_cast<double>(r_roi.x), v_bot_full, dl, yl) &&
        projector.pixel_to_ground(static_cast<double>(r_roi.x + r_roi.width - 1), v_bot_full, dr, yr))
      {
        radius = std::clamp(0.5 * std::abs(yl - yr), 0.060, 0.085);
      }
      const double dc = d_base + 0.5 * radius;
      box_m.d_min = std::max(-0.02, dc - radius);
      box_m.d_max = dc + radius;
      box_m.y_min = y_base - radius;
      box_m.y_max = y_base + radius;
      if (opt_out_grid != nullptr) {
        stamp_bev_circle(*opt_out_grid, dc, y_base, radius, BEV_OBS_CONE);
      }
    } else {
      int stamped = 0;
      double d_lo = 1e9, d_hi = -1e9, y_lo = 1e9, y_hi = -1e9;
      const int y_end = r_roi.y + r_roi.height;
      const int x_end = r_roi.x + r_roi.width;
      for (int py = r_roi.y; py < y_end; py += 2) {
        const uint8_t * row_ptr = red_grouped.ptr<uint8_t>(py);
        const double vf = static_cast<double>(r_top + py);
        for (int px = r_roi.x; px < x_end; px += 2) {
          if (row_ptr[px] == 0) {
            continue;
          }
          double dm = 0.0, ym = 0.0;
          if (projector.pixel_to_ground(static_cast<double>(px), vf, dm, ym) &&
            dm >= 0.02 && dm <= 1.22 && std::abs(ym) <= 0.75)
          {
            d_lo = std::min(d_lo, dm);
            d_hi = std::max(d_hi, dm);
            y_lo = std::min(y_lo, ym);
            y_hi = std::max(y_hi, ym);
            if (opt_out_grid != nullptr) {
              stamp_bev_circle(*opt_out_grid, dm, ym, 0.010, BEV_OBS_NO_ENTRY);
            }
            stamped++;
          }
        }
      }
      if (stamped == 0) {
        box_m.d_min = d_base;
        box_m.d_max = d_base + 0.12;
        box_m.y_min = y_base - 0.075;
        box_m.y_max = y_base + 0.075;
        if (opt_out_grid != nullptr) {
          stamp_bev_circle(*opt_out_grid, d_base + 0.05, y_base, 0.075, BEV_OBS_NO_ENTRY);
        }
      } else {
        box_m.d_min = d_lo;
        box_m.d_max = std::min(d_hi, d_lo + std::max(0.15, cfg.no_entry_max_length_m));
        box_m.y_min = y_lo;
        box_m.y_max = y_hi;
      }
    }

    // Reject small flat red crescent rims protruding outside YOLO digit stickers (e.g. red-circle '6'/'8'):
    // a real 23cm tall 3D cone towers well above the sticker top edge (full_r.y < dr.y - 10),
    // and a real 24x13cm no-entry box has ground_span >= 0.24m >= 0.17m.
    if (digit_exempt_rects != nullptr && !digit_exempt_rects->empty()) {
      const double ground_span = std::max(box_m.d_max - box_m.d_min, box_m.y_max - box_m.y_min);
      if (ground_span < 0.17) {
        const cv::Rect full_r(r_roi.x, r_top + r_roi.y, r_roi.width, r_roi.height);
        bool touches_flat_sticker_rim = false;
        for (const auto & dr : *digit_exempt_rects) {
          if (dr.width <= 6 || dr.height <= 6 || dr.width >= static_cast<int>(0.26 * img_w)) {
            continue;
          }
          const cv::Rect dr_exp =
            cv::Rect(dr.x - 8, dr.y - 8, dr.width + 16, dr.height + 16) &
            cv::Rect(0, 0, img_w, img_h);
          if ((full_r & dr_exp).area() > 0 && full_r.y >= (dr.y - 10)) {
            bool cone_above = false;
            const int check_h = std::min(36, std::max(0, dr.y - 4));
            if (check_h >= 12) {
              const cv::Rect above_box(
                std::clamp(dr.x, 0, img_w - 1),
                std::max(0, dr.y - check_h),
                std::clamp(dr.width, 1, img_w - std::clamp(dr.x, 0, img_w - 1)),
                check_h);
              if (count_red_in_rect(frame_bgr, above_box, cfg) >= std::max(24, dr.width / 2)) {
                cone_above = true;
              }
            }
            if (!cone_above) {
              touches_flat_sticker_rim = true;
              break;
            }
          }
        }
        if (touches_flat_sticker_rim) {
          continue;
        }
      }
    }

    if (opt_out_obstacles != nullptr) {
      opt_out_obstacles->push_back(box_m);
    }

    BevRedOverlayBox ob{};
    ob.bbox_img = cv::Rect(r_roi.x, r_top + r_roi.y, r_roi.width, r_roi.height);
    ob.is_no_entry = !is_3d_cone;
    ob.d_bumper_m = d_base;
    ob.y_lat_m = y_base;
    out_red_boxes.push_back(ob);
  }
}

}  // namespace

BevMapper::BevMapper(const BevMapperConfig & config)
{
  set_config(config);
}

void BevMapper::set_config(const BevMapperConfig & config)
{
  config_ = config;
}

void BevMapper::ensure_lut(const GroundProjector & projector, int img_w, int img_h)
{
  const auto & pcfg = projector.config();
  const bool same_h = (pcfg.homography_matrix == lut_h_);
  if (lut_ready_ && img_w == lut_img_w_ && img_h == lut_img_h_ &&
    pcfg.use_homography == lut_use_homography_ && same_h)
  {
    return;
  }

  lut_img_w_ = img_w;
  lut_img_h_ = img_h;
  lut_use_homography_ = pcfg.use_homography;
  lut_h_ = pcfg.homography_matrix;

  for (int r = 0; r < kBevRows; ++r) {
    for (int c = 0; c < kBevCols; ++c) {
      const size_t idx = static_cast<size_t>(r * kBevCols + c);
      double d_m = 0.0, y_m = 0.0;
      BevDwaPlanner::cell_to_metric(r, c, d_m, y_m);
      double u = -1.0, v = -1.0;
      if (d_m >= 0.01 && projector.ground_to_pixel(d_m, y_m, u, v)) {
        const int ui = static_cast<int>(std::round(u));
        const int vi = static_cast<int>(std::round(v));
        if (ui >= 0 && ui < img_w && vi >= 0 && vi < img_h) {
          lut_u_[idx] = ui;
          lut_v_[idx] = vi;
          continue;
        }
      }
      lut_u_[idx] = -1;
      lut_v_[idx] = -1;
    }
  }
  lut_ready_ = true;
}

void BevMapper::build_live_grid(
  const cv::Mat & frame_bgr,
  const cv::Mat & roi_white_mask,
  int roi_top,
  int roi_bottom,
  const GroundProjector & projector,
  std::array<uint8_t, kBevCells> & out_grid,
  std::vector<BevRedOverlayBox> & out_red_boxes,
  const std::vector<cv::Rect> & digit_exempt_rects)
{
  out_grid.fill(BEV_UNKNOWN);
  out_red_boxes.clear();

  if (frame_bgr.empty() || frame_bgr.cols < 16 || frame_bgr.rows < 16) {
    return;
  }

  const int img_w = frame_bgr.cols;
  const int img_h = frame_bgr.rows;
  ensure_lut(projector, img_w, img_h);

  const int r_top = std::clamp(roi_top, 0, img_h - 1);
  const int r_bot = std::clamp(roi_bottom, r_top + 1, img_h);
  const int roi_h = r_bot - r_top;

  // 1) Classify blue mat & build drivable road mask (white + non-blue dark digit ink inside road!)
  //    Using full lower image from r_top to img_h so BEV sees all the way down to d=0.03m!
  const int full_roi_h = img_h - r_top;
  const cv::Mat lower_bgr = frame_bgr(cv::Rect(0, r_top, img_w, full_roi_h));
  cv::Mat lower_lab;
  cv::cvtColor(lower_bgr, lower_lab, cv::COLOR_BGR2Lab);
  cv::Mat lower_hsv;
  cv::cvtColor(lower_bgr, lower_hsv, cv::COLOR_BGR2HSV);

  cv::Mat blue_mask(full_roi_h, img_w, CV_8UC1, cv::Scalar(0));
  cv::Mat white_full(full_roi_h, img_w, CV_8UC1, cv::Scalar(0));

  for (int y = 0; y < full_roi_h; ++y) {
    const cv::Vec3b * bgr_row = lower_bgr.ptr<cv::Vec3b>(y);
    const cv::Vec3b * lab_row = lower_lab.ptr<cv::Vec3b>(y);
    uint8_t * blue_row = blue_mask.ptr<uint8_t>(y);
    uint8_t * wf_row = white_full.ptr<uint8_t>(y);
    const uint8_t * seg_row =
      (!roi_white_mask.empty() && y < roi_h && roi_white_mask.cols == img_w) ?
      roi_white_mask.ptr<uint8_t>(y) : nullptr;

    for (int x = 0; x < img_w; ++x) {
      const int b = static_cast<int>(bgr_row[x][0]);
      const int g = static_cast<int>(bgr_row[x][1]);
      const int r = static_cast<int>(bgr_row[x][2]);
      const int b_lab = static_cast<int>(lab_row[x][2]);
      const int max_rg = std::max(g, r);
      const bool is_blue =
        ((b - max_rg) > config_.blue_margin && b_lab < 126) ||
        (b_lab < config_.lab_blue_b_max && b > max_rg);
      if (is_blue) {
        blue_row[x] = 255;
      } else if (seg_row != nullptr) {
        if (seg_row[x] > 0) {
          wf_row[x] = 255;
        }
      } else {
        // Below roi_bottom (down to v=479, d=0.03m): non-blue bright/neutral pixels on mat
        const int l_val = static_cast<int>(lab_row[x][0]);
        if (l_val >= 50) {
          wf_row[x] = 255;
        }
      }
    }
  }

  // Morphological open removes isolated 1-2px blue chromatic noise specks inside white road
  const cv::Mat k_blue_open = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
  cv::morphologyEx(blue_mask, blue_mask, cv::MORPH_OPEN, k_blue_open);

  // Exempt validated YOLO digit sticker boxes from blue_mask so dark-blue digits near
  // the bottom FOV wedge edge never create phantom WALL_BLUE dots right ahead of the bumper.
  // Keep a separate full-frame copy for the hard-wall construction below.
  cv::Mat blue_mask_full = blue_mask.clone();
  for (const auto & rect : digit_exempt_rects) {
    if (rect.width <= 6 || rect.height <= 6 || rect.width > static_cast<int>(0.35 * img_w)) {
      continue;
    }
    const int x1 = std::clamp(rect.x + 2, 0, img_w);
    const int x2 = std::clamp(rect.x + rect.width - 2, 0, img_w);
    const int y1 = std::clamp(rect.y - r_top + 2, 0, full_roi_h);
    const int y2 = std::clamp(rect.y + rect.height - r_top - 2, 0, full_roi_h);
    if (x2 > x1 && y2 > y1) {
      blue_mask(cv::Rect(x1, y1, x2 - x1, y2 - y1)).setTo(0);
    }
  }

  // Relative dark-border threshold anchored to current white road brightness so normal
  // indoor / dim lighting never misclassifies the white lane as dark wall/blue border.
  double white_l_sum = 0.0;
  int white_l_cnt = 0;
  for (int y = 0; y < full_roi_h; y += 4) {
    const cv::Vec3b * lab_row = lower_lab.ptr<cv::Vec3b>(y);
    const uint8_t * wf_row = white_full.ptr<uint8_t>(y);
    for (int x = 0; x < img_w; x += 4) {
      if (wf_row[x] > 0) {
        white_l_sum += static_cast<double>(lab_row[x][0]);
        white_l_cnt++;
      }
    }
  }
  const double white_l_mean = (white_l_cnt >= 40) ? (white_l_sum / static_cast<double>(white_l_cnt)) : 160.0;
  const int dark_border_l_max = std::clamp(static_cast<int>(std::round(white_l_mean - 70.0)), 25, 68);

  // Task 5: hard-wall mask = blue mat | dark track border (relative dark threshold, NEVER overriding white_full).
  // Digit sticker boxes are carved out so their dark-blue ink cannot sever the white road.
  cv::Mat hard_wall_mask(full_roi_h, img_w, CV_8UC1, cv::Scalar(0));
  for (int y = 0; y < full_roi_h; ++y) {
    const cv::Vec3b * lab_row = lower_lab.ptr<cv::Vec3b>(y);
    const uint8_t * bl_row = blue_mask_full.ptr<uint8_t>(y);
    const uint8_t * wf_row = white_full.ptr<uint8_t>(y);
    uint8_t * hw_row = hard_wall_mask.ptr<uint8_t>(y);
    for (int x = 0; x < img_w; ++x) {
      const int l_val = static_cast<int>(lab_row[x][0]);
      hw_row[x] = (bl_row[x] > 0 || (wf_row[x] == 0 && l_val < dark_border_l_max)) ? 255 : 0;
    }
  }
  for (const auto & rect : digit_exempt_rects) {
    if (rect.width <= 6 || rect.height <= 6 || rect.width > static_cast<int>(0.35 * img_w)) {
      continue;
    }
    const int x1 = std::clamp(rect.x + 2, 0, img_w);
    const int x2 = std::clamp(rect.x + rect.width - 2, 0, img_w);
    const int y1 = std::clamp(rect.y - r_top + 2, 0, full_roi_h);
    const int y2 = std::clamp(rect.y + rect.height - r_top - 2, 0, full_roi_h);
    if (x2 <= x1 || y2 <= y1) {
      continue;
    }
    const cv::Rect er(x1, y1, x2 - x1, y2 - y1);
    // Fully clear the hard wall inside a validated digit sticker box, matching the
    // blue_mask carve-out above: neither the sticker's dark-blue ink nor its dark
    // card may sever the white road (especially at the narrow bottom FOV wedge).
    hard_wall_mask(er).setTo(cv::Scalar(0));
  }

  // Task 5: replace the old per-row x_left..x_right "paint everything between the
  // extremes" rule with a 2D flood fill from the bottom-centre white road seed.
  // Flood is blocked by hard_wall_mask, so a bright reflective patch beyond the
  // black tape border is never swallowed into the road span.
  cv::Mat road_span;
  flood_fill_road(white_full, hard_wall_mask, digit_exempt_rects, r_top, road_span);

  // Save latest road_span for YOLO digit ground-base footprint gating
  last_road_span_ = road_span.clone();
  last_roi_top_ = r_top;

  // 2) Fast LUT projection of FREE (road_span) and WALL_BLUE (blue_mask + outer black border) into 160x160 BEV!
  for (int i = 0; i < kBevCells; ++i) {
    const size_t idx = static_cast<size_t>(i);
    const int u = lut_u_[idx];
    const int v = lut_v_[idx];
    if (u < 0 || v < r_top || v >= img_h) {
      continue;
    }
    const int vy = v - r_top;
    if (blue_mask.at<uint8_t>(vy, u) > 0) {
      out_grid[idx] = BEV_WALL_BLUE;
    } else if (road_span.at<uint8_t>(vy, u) > 0) {
      out_grid[idx] = BEV_FREE;
    } else {
      // Dark pixels strictly OUTSIDE road_span and NOT white road are the black track border line
      const int l_val = static_cast<int>(lower_lab.at<cv::Vec3b>(vy, u)[0]);
      out_grid[idx] = (white_full.at<uint8_t>(vy, u) == 0 && l_val < dark_border_l_max) ?
        BEV_WALL_BLUE : BEV_UNKNOWN;
    }
  }

  // 3) Red obstacle extraction (NEVER masked by YOLO!) + 3D cone ground-base projection!
  extract_red_obstacles_common(
    frame_bgr, lower_hsv, road_span, r_top, projector, config_,
    &out_grid, nullptr, out_red_boxes);
}

void BevMapper::set_external_road_span(const cv::Mat & road_span, int roi_top)
{
  last_road_span_ = road_span.clone();
  last_roi_top_ = roi_top;
}

void BevMapper::extract_red_obstacles_with_mask(
  const cv::Mat & frame_bgr,
  const cv::Mat & road_span,
  int roi_top,
  const GroundProjector & projector,
  std::vector<EdgeObstacleBox> & out_obstacles,
  std::vector<BevRedOverlayBox> & out_red_boxes,
  const std::vector<cv::Rect> & digit_exempt_rects) const
{
  out_obstacles.clear();
  out_red_boxes.clear();
  if (frame_bgr.empty() || road_span.empty()) {
    return;
  }
  const int r_top = std::clamp(roi_top, 0, frame_bgr.rows - 1);
  const int h = std::min(road_span.rows, frame_bgr.rows - r_top);
  if (h <= 0 || road_span.cols != frame_bgr.cols) {
    return;
  }
  const cv::Mat lower_bgr = frame_bgr(cv::Rect(0, r_top, frame_bgr.cols, h));
  cv::Mat lower_hsv;
  cv::cvtColor(lower_bgr, lower_hsv, cv::COLOR_BGR2HSV);
  extract_red_obstacles_common(
    frame_bgr, lower_hsv, road_span(cv::Rect(0, 0, frame_bgr.cols, h)),
    r_top, projector, config_, nullptr, &out_obstacles, out_red_boxes,
    digit_exempt_rects.empty() ? nullptr : &digit_exempt_rects);
}

bool BevMapper::validate_yolo_digit(
  const cv::Mat & frame_bgr,
  const cv::Rect & bbox_img,
  const GroundProjector & projector,
  double & out_d_m,
  double & out_y_m,
  const std::vector<BevRedOverlayBox> & known_red_boxes) const
{
  out_d_m = 0.0;
  out_y_m = 0.0;
  if (frame_bgr.empty()) {
    return false;
  }

  const cv::Rect clipped = bbox_img & cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
  if (clipped.width < 8 || clipped.height < 8) {
    return false;
  }

  // 1) Allow any colored / textured / noisy finals bonus sticker, rejecting only true
  //    overlap against known red no-entry zones (e.g. vertical red bars misread as '1').
  for (const auto & rb : known_red_boxes) {
    if (!rb.is_no_entry) {
      continue;
    }
    const cv::Rect inter = clipped & rb.bbox_img;
    const double inter_area = static_cast<double>(inter.area());
    const double union_area =
      static_cast<double>(clipped.area() + rb.bbox_img.area() - inter.area());
    if (union_area > 1.0 && (inter_area / union_area) > 0.35) {
      return false;
    }
  }

  // 2) Ground projection & physical size check (with +/-6px road tolerance near borders)
  const double u_c = static_cast<double>(clipped.x) + 0.5 * static_cast<double>(clipped.width);
  const double v_b = static_cast<double>(clipped.y + clipped.height - 1);
  if (!last_road_span_.empty()) {
    const int vx = std::clamp(static_cast<int>(std::round(u_c)), 0, last_road_span_.cols - 1);
    const int vy = static_cast<int>(std::round(v_b)) - last_roi_top_;
    if (vy >= 0 && vy < last_road_span_.rows) {
      const int vxl = std::clamp(vx - 6, 0, last_road_span_.cols - 1);
      const int vxr = std::clamp(vx + 6, 0, last_road_span_.cols - 1);
      const uint8_t * rptr = last_road_span_.ptr<uint8_t>(vy);
      if (rptr[vx] == 0 && rptr[vxl] == 0 && rptr[vxr] == 0) {
        return false;
      }
    }
  }
  if (!projector.pixel_to_ground(u_c, v_b, out_d_m, out_y_m)) {
    return false;
  }
  if (out_d_m < 0.04 || out_d_m > 1.25 || std::abs(out_y_m) > 0.65) {
    return false;
  }

  double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
  if (projector.pixel_to_ground(static_cast<double>(clipped.x), v_b, dl, yl) &&
    projector.pixel_to_ground(static_cast<double>(clipped.x + clipped.width - 1), v_b, dr, yr))
  {
    const double gw = std::abs(yl - yr);
    if (gw < config_.digit_min_ground_w_m || gw > config_.digit_max_ground_w_m) {
      return false;
    }
  }

  return true;
}

cv::Mat BevMapper::render_bev_inset(
  const std::array<uint8_t, kBevCells> & fused_grid,
  const BevDwaPlanResult & plan,
  const PreFlightStatus & preflight,
  bool yellow_visible,
  double yellow_d_m,
  int inset_size)
{
  cv::Mat raw(kBevRows, kBevCols, CV_8UC3, cv::Scalar(35, 35, 42));

  // Flip vertically when drawing: top of inset = forward (+d = +1.25m), bottom = rear (-0.35m)
  for (int r = 0; r < kBevRows; ++r) {
    const int draw_y = (kBevRows - 1) - r;
    cv::Vec3b * dst = raw.ptr<cv::Vec3b>(draw_y);
    for (int c = 0; c < kBevCols; ++c) {
      const uint8_t cell = fused_grid[static_cast<size_t>(r * kBevCols + c)];
      switch (cell) {
        case BEV_FREE:
          dst[c] = cv::Vec3b(230, 232, 235);
          break;
        case BEV_WALL_BLUE:
          dst[c] = cv::Vec3b(150, 70, 30);
          break;
        case BEV_OBS_CONE:
          dst[c] = cv::Vec3b(0, 120, 255);
          break;
        case BEV_OBS_NO_ENTRY:
          dst[c] = cv::Vec3b(200, 0, 255);
          break;
        default:
          dst[c] = cv::Vec3b(32, 32, 38);
          break;
      }
    }
  }

  cv::Mat vis;
  cv::resize(raw, vis, cv::Size(inset_size, inset_size), 0.0, 0.0, cv::INTER_NEAREST);
  const double scale = static_cast<double>(inset_size) / static_cast<double>(kBevRows);

  auto to_px = [scale, inset_size](double d_m, double y_m) -> cv::Point {
    const double col_f = (kBevYMax - y_m) / kBevRes;
    const double row_f = (d_m - kBevDMin) / kBevRes;
    const int px = static_cast<int>(std::round(col_f * scale));
    const int py = static_cast<int>(std::round((static_cast<double>(kBevRows - 1) - row_f) * scale));
    return cv::Point(std::clamp(px, 0, inset_size - 1), std::clamp(py, 0, inset_size - 1));
  };

  // Yellow stop line marker
  if (yellow_visible && yellow_d_m >= 0.0 && yellow_d_m <= kBevDMax) {
    cv::line(vis, to_px(yellow_d_m, 0.30), to_px(yellow_d_m, -0.30), cv::Scalar(0, 255, 255), 2);
  }

  // Draw 1D Safe Corridor bounds (cyan) and smoothed centerline target (bright green)
  if (!plan.corridor_slices.empty()) {
    std::vector<cv::Point> left_pts;
    std::vector<cv::Point> right_pts;
    std::vector<cv::Point> mid_pts;
    left_pts.reserve(plan.corridor_slices.size());
    right_pts.reserve(plan.corridor_slices.size());
    mid_pts.reserve(plan.corridor_slices.size());
    for (const auto & sl : plan.corridor_slices) {
      if (!sl.valid) {
        continue;
      }
      left_pts.push_back(to_px(sl.d_m, sl.y_safe_left));
      right_pts.push_back(to_px(sl.d_m, sl.y_safe_right));
      mid_pts.push_back(to_px(sl.d_m, sl.y_target));
    }
    if (left_pts.size() >= 2U) {
      cv::polylines(vis, left_pts, false, cv::Scalar(235, 210, 40), 1, cv::LINE_AA);
      cv::polylines(vis, right_pts, false, cv::Scalar(235, 210, 40), 1, cv::LINE_AA);
      cv::polylines(vis, mid_pts, false, cv::Scalar(40, 230, 80), 2, cv::LINE_AA);
    }
  }

  // Draw sampled feasible 2-stage lattice candidates + winning trajectory (gold) + lookahead marker
  auto draw_two_stage_arc = [&](
    double k1, double k2, double s_split, double len_m, const cv::Scalar & color, int thick)
  {
    if (len_m < 0.03) {
      return;
    }
    double x = 0.0, y = 0.0, th = 0.0;
    const double ds = 0.04;
    cv::Point prev = to_px(x, y);
    for (double s = ds; s <= len_m + 1e-4; s += ds) {
      const double ks = (s <= s_split) ? k1 : k2;
      const double dth = ks * ds;
      x += ds * std::cos(th + 0.5 * dth);
      y += ds * std::sin(th + 0.5 * dth);
      th += dth;
      const cv::Point cur = to_px(x, y);
      cv::line(vis, prev, cur, color, thick, cv::LINE_AA);
      prev = cur;
    }
  };

  if (!plan.candidates.empty()) {
    const size_t stride = std::max<size_t>(1U, plan.candidates.size() / 16U);
    for (size_t i = 0; i < plan.candidates.size(); i += stride) {
      const auto & cand = plan.candidates[i];
      if (!cand.hard_feasible) {
        continue;
      }
      draw_two_stage_arc(
        cand.kappa, cand.kappa2, cand.s_split_m,
        std::min(0.65, cand.safe_len_m), cv::Scalar(85, 130, 110), 1);
    }
  }

  draw_two_stage_arc(
    plan.chosen_kappa, plan.chosen_kappa2, plan.chosen_s_split_m,
    std::max(0.25, std::min(0.75, plan.chosen_safe_len_m)), cv::Scalar(0, 220, 255), 2);
  if (plan.lookahead_x_m > 0.05) {
    const cv::Point la_pt = to_px(plan.lookahead_x_m, plan.lookahead_y_m);
    cv::circle(vis, la_pt, 4, cv::Scalar(255, 60, 255), -1, cv::LINE_AA);
    cv::circle(vis, la_pt, 5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }

  // Draw exact physical car rectangle (0.191m x 0.280m, bumper at d=0, tail at d=-0.28m)
  const cv::Point car_tl = to_px(0.0, 0.0955);
  const cv::Point car_br = to_px(-0.280, -0.0955);
  cv::rectangle(vis, car_tl, car_br, cv::Scalar(0, 230, 255), 2);

  // Topology compass arrow in top-left of BEV inset
  const cv::Point comp_c(24, 24);
  cv::circle(vis, comp_c, 16, cv::Scalar(40, 40, 48), -1);
  cv::circle(vis, comp_c, 16, cv::Scalar(180, 180, 190), 1);
  if (plan.goal_yaw_active) {
    // Arrow shows goal heading relative to current car heading (up = straight ahead)
    const double rel_goal = BevDwaPlanner::wrap_angle_rad(plan.goal_yaw_rad - plan.rel_yaw_rad);
    const cv::Point tip(
      comp_c.x - static_cast<int>(std::round(13.0 * std::sin(rel_goal))),
      comp_c.y - static_cast<int>(std::round(13.0 * std::cos(rel_goal))));
    cv::arrowedLine(vis, comp_c, tip, cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.35);
  } else {
    cv::arrowedLine(vis, comp_c, cv::Point(comp_c.x, comp_c.y - 12), cv::Scalar(120, 255, 120), 1);
  }

  // Compact HUD text inside BEV inset
  char txt1[72];
  std::snprintf(
    txt1, sizeof(txt1), "BEV %s k1=%+.2f k2=%+.2f",
    topology_phase_to_string(plan.phase), plan.chosen_kappa, plan.chosen_kappa2);
  cv::putText(vis, txt1, cv::Point(44, 15), cv::FONT_HERSHEY_SIMPLEX, 0.33, cv::Scalar(255, 255, 255), 1);

  char txt2[72];
  std::snprintf(
    txt2, sizeof(txt2), "s=%.2fm feas=%d kr=%+.2f",
    plan.chosen_s_split_m, plan.feasible_arc_count, plan.road_kappa_fit);
  cv::putText(vis, txt2, cv::Point(44, 29), cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(200, 245, 255), 1);

  if (preflight.checked && !preflight.homography_ok) {
    cv::rectangle(vis, cv::Point(0, inset_size - 18), cv::Point(inset_size, inset_size), cv::Scalar(0, 0, 200), -1);
    cv::putText(
      vis, "WARN: CAM/H TILT!", cv::Point(8, inset_size - 5),
      cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(255, 255, 255), 1);
  }

  cv::rectangle(vis, cv::Point(0, 0), cv::Point(inset_size - 1, inset_size - 1), cv::Scalar(90, 220, 255), 1);
  return vis;
}

cv::Mat BevMapper::render_edge_arc_inset(
  const EdgeLaneResult & edge_res,
  const std::vector<EdgeObstacleBox> & obstacles,
  const BevDwaPlanResult & plan,
  const PreFlightStatus & preflight,
  bool yellow_visible,
  double yellow_d_m,
  int inset_size)
{
  cv::Mat vis(inset_size, inset_size, CV_8UC3, cv::Scalar(28, 30, 36));
  const double scale = static_cast<double>(inset_size) / static_cast<double>(kBevRows);

  auto to_px = [scale, inset_size](double d_m, double y_m) -> cv::Point {
    const double col_f = (kBevYMax - y_m) / kBevRes;
    const double row_f = (d_m - kBevDMin) / kBevRes;
    const int px = static_cast<int>(std::round(col_f * scale));
    const int py = static_cast<int>(std::round((static_cast<double>(kBevRows - 1) - row_f) * scale));
    return cv::Point(std::clamp(px, 0, inset_size - 1), std::clamp(py, 0, inset_size - 1));
  };

  // Faint metric reference grid (every 0.25m)
  for (double d = 0.0; d <= 1.05; d += 0.25) {
    const int py = to_px(d, 0.0).y;
    cv::line(vis, cv::Point(0, py), cv::Point(inset_size - 1, py), cv::Scalar(44, 46, 54), 1);
  }
  const int cx = to_px(0.0, 0.0).x;
  cv::line(vis, cv::Point(cx, 0), cv::Point(cx, inset_size - 1), cv::Scalar(48, 50, 58), 1);

  // Crawled left (cyan) & right (orange) physical track borders
  if (edge_res.left_metric.size() >= 2U) {
    std::vector<cv::Point> pts;
    pts.reserve(edge_res.left_metric.size());
    for (const auto & p : edge_res.left_metric) {
      pts.push_back(to_px(p.d_m, p.y_m));
    }
    cv::polylines(vis, pts, false, cv::Scalar(240, 210, 40), 2, cv::LINE_AA);
  }
  if (edge_res.right_metric.size() >= 2U) {
    std::vector<cv::Point> pts;
    pts.reserve(edge_res.right_metric.size());
    for (const auto & p : edge_res.right_metric) {
      pts.push_back(to_px(p.d_m, p.y_m));
    }
    cv::polylines(vis, pts, false, cv::Scalar(40, 165, 255), 2, cv::LINE_AA);
  }

  // Red obstacles
  for (const auto & obs : obstacles) {
    const cv::Point p0 = to_px(obs.d_max, obs.y_max);
    const cv::Point p1 = to_px(obs.d_min, obs.y_min);
    const cv::Scalar col = obs.is_no_entry ? cv::Scalar(200, 0, 255) : cv::Scalar(0, 90, 255);
    cv::rectangle(vis, p0, p1, col, 2);
  }

  // Yellow stop line
  if (yellow_visible && yellow_d_m >= 0.0 && yellow_d_m <= kBevDMax) {
    cv::line(vis, to_px(yellow_d_m, 0.30), to_px(yellow_d_m, -0.30), cv::Scalar(0, 255, 255), 2);
  }

  // Smooth arc-length centerline (bright green)
  if (edge_res.centerline.size() >= 2U) {
    std::vector<cv::Point> mid_pts;
    mid_pts.reserve(edge_res.centerline.size());
    for (const auto & cp : edge_res.centerline) {
      mid_pts.push_back(to_px(cp.d_m, cp.y_m));
    }
    cv::polylines(vis, mid_pts, false, cv::Scalar(40, 240, 90), 2, cv::LINE_AA);
  }

  // Predicted steering arc (gold) & lookahead point (magenta)
  {
    double x = 0.0, y = 0.0, th = 0.0;
    const double ds = 0.03;
    const double len_m = std::max(0.20, std::min(0.65, plan.chosen_safe_len_m));
    cv::Point prev = to_px(x, y);
    for (double s = ds; s <= len_m + 1e-4; s += ds) {
      const double dth = plan.chosen_kappa * ds;
      x += ds * std::cos(th + 0.5 * dth);
      y += ds * std::sin(th + 0.5 * dth);
      th += dth;
      const cv::Point cur = to_px(x, y);
      cv::line(vis, prev, cur, cv::Scalar(0, 220, 255), 2, cv::LINE_AA);
      prev = cur;
    }
  }
  if (plan.lookahead_x_m > 0.03) {
    const cv::Point la_pt = to_px(plan.lookahead_x_m, plan.lookahead_y_m);
    cv::circle(vis, la_pt, 4, cv::Scalar(255, 60, 255), -1, cv::LINE_AA);
    cv::circle(vis, la_pt, 5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }

  // Car footprint
  cv::rectangle(vis, to_px(0.0, 0.0955), to_px(-0.280, -0.0955), cv::Scalar(0, 230, 255), 2);

  // HUD text
  char txt1[72];
  std::snprintf(
    txt1, sizeof(txt1), "EDGE %s k=%+.2f",
    topology_phase_to_string(plan.phase), plan.chosen_kappa);
  cv::putText(vis, txt1, cv::Point(6, 14), cv::FONT_HERSHEY_SIMPLEX, 0.34, cv::Scalar(255, 255, 255), 1);

  char txt2[72];
  if (edge_res.radius_m < 20.0) {
    std::snprintf(
      txt2, sizeof(txt2), "R=%.2fm w=%.2fm L=%.2fm",
      edge_res.radius_m, edge_res.measured_lane_width_m, edge_res.straight_free_len_m);
  } else {
    std::snprintf(
      txt2, sizeof(txt2), "R=INF w=%.2fm L=%.2fm",
      edge_res.measured_lane_width_m, edge_res.straight_free_len_m);
  }
  cv::putText(vis, txt2, cv::Point(6, 28), cv::FONT_HERSHEY_SIMPLEX, 0.33, cv::Scalar(160, 255, 190), 1);

  if (yellow_visible) {
    char txt3[48];
    const int by_pct = static_cast<int>(std::round(edge_res.black_yellow_ratio * 100.0));
    if (edge_res.edge_dead_end_ahead) {
      std::snprintf(txt3, sizeof(txt3), "BY=%d%% FINISH", by_pct);
      cv::putText(vis, txt3, cv::Point(6, 42), cv::FONT_HERSHEY_SIMPLEX, 0.33, cv::Scalar(80, 90, 255), 1);
    } else {
      std::snprintf(txt3, sizeof(txt3), "BY=%d%%", by_pct);
      cv::putText(vis, txt3, cv::Point(6, 42), cv::FONT_HERSHEY_SIMPLEX, 0.33, cv::Scalar(0, 235, 255), 1);
    }
  }

  if (preflight.checked && !preflight.homography_ok) {
    cv::rectangle(vis, cv::Point(0, inset_size - 18), cv::Point(inset_size, inset_size), cv::Scalar(0, 0, 200), -1);
    cv::putText(
      vis, "WARN: CAM/H TILT!", cv::Point(8, inset_size - 5),
      cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(255, 255, 255), 1);
  }

  cv::rectangle(vis, cv::Point(0, 0), cv::Point(inset_size - 1, inset_size - 1), cv::Scalar(80, 240, 120), 1);
  return vis;
}

}  // namespace line_follower
