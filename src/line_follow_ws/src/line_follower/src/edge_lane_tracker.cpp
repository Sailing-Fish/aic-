#include "line_follower/edge_lane_tracker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace line_follower
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

inline double clamp_d(double v, double lo, double hi)
{
  return std::max(lo, std::min(hi, v));
}

inline int clamp_i(int v, int lo, int hi)
{
  return std::max(lo, std::min(hi, v));
}

inline double wrap_angle_rad(double a)
{
  while (a > kPi) {
    a -= 2.0 * kPi;
  }
  while (a < -kPi) {
    a += 2.0 * kPi;
  }
  return a;
}

struct MetricPt
{
  double d{0.0};
  double y{0.0};
  double s{0.0};
};

double poly_branch_heading_rad(const std::vector<MetricPt> & poly)
{
  if (poly.size() < 2U) {
    return 0.0;
  }
  const size_t i0 = std::min(poly.size() - 2U, poly.size() / 3U);
  const size_t i1 = poly.size() - 1U;
  const double dx = poly[i1].d - poly[i0].d;
  const double dy = poly[i1].y - poly[i0].y;
  if (std::hypot(dx, dy) < 1e-4) {
    return 0.0;
  }
  return std::atan2(dy, dx);
}

struct QuadPolyFit
{
  bool valid{false};
  double d0{0.0};
  double a{0.0};
  double b{0.0};
  double c{0.0};
  double rms_m{0.0};
  double max_res_m{0.0};

  double eval(double d) const
  {
    const double x = d - d0;
    return a + b * x + c * x * x;
  }
};

QuadPolyFit fit_huber_quadratic(
  const std::vector<MetricPt> & pts,
  double delta_m = 0.015,
  int iters = 3)
{
  QuadPolyFit out{};
  if (pts.size() < 6U || (pts.back().d - pts.front().d) < 0.25) {
    return out;
  }
  out.d0 = 0.5 * (pts.front().d + pts.back().d);
  std::vector<double> w(pts.size(), 1.0);

  for (int it = 0; it < std::max(1, iters); ++it) {
    double M[3][4] = {{0.0}};
    for (size_t i = 0; i < pts.size(); ++i) {
      const double x = pts[i].d - out.d0;
      const double x2 = x * x;
      const double wi = w[i];
      const double row[3] = {1.0, x, x2};
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          M[r][c] += wi * row[r] * row[c];
        }
        M[r][3] += wi * row[r] * pts[i].y;
      }
    }
    for (int col = 0; col < 3; ++col) {
      int piv = col;
      double best_abs = std::abs(M[col][col]);
      for (int r = col + 1; r < 3; ++r) {
        if (std::abs(M[r][col]) > best_abs) {
          best_abs = std::abs(M[r][col]);
          piv = r;
        }
      }
      if (best_abs < 1e-12) {
        return QuadPolyFit{};
      }
      if (piv != col) {
        for (int k = col; k < 4; ++k) {
          std::swap(M[col][k], M[piv][k]);
        }
      }
      const double inv = 1.0 / M[col][col];
      for (int k = col; k < 4; ++k) {
        M[col][k] *= inv;
      }
      for (int r = 0; r < 3; ++r) {
        if (r == col) {
          continue;
        }
        const double f = M[r][col];
        for (int k = col; k < 4; ++k) {
          M[r][k] -= f * M[col][k];
        }
      }
    }
    out.a = M[0][3];
    out.b = M[1][3];
    out.c = M[2][3];
    out.valid = std::isfinite(out.a) && std::isfinite(out.b) && std::isfinite(out.c);
    if (!out.valid) {
      return QuadPolyFit{};
    }
    for (size_t i = 0; i < pts.size(); ++i) {
      const double r_abs = std::abs(pts[i].y - out.eval(pts[i].d));
      w[i] = (r_abs <= delta_m) ? 1.0 : (delta_m / std::max(r_abs, 1e-6));
    }
  }

  double sq_sum = 0.0;
  double max_res = 0.0;
  for (const auto & p : pts) {
    const double r_abs = std::abs(p.y - out.eval(p.d));
    sq_sum += r_abs * r_abs;
    max_res = std::max(max_res, r_abs);
  }
  out.rms_m = std::sqrt(sq_sum / static_cast<double>(pts.size()));
  out.max_res_m = max_res;
  return out;
}

enum PxClass : uint8_t
{
  PX_ROAD = 0,
  PX_WALL_BLUE = 1,
  PX_WALL_BLACK = 2,
  PX_WALL_RED = 3
};

struct RowScanInfo
{
  int v{0};
  int u_l{0};
  int u_r{0};
  bool left_valid{false};
  bool right_valid{false};
  bool left_red_occ{false};
  bool right_red_occ{false};
};

inline bool point_in_boxes(int x, int y, const std::vector<EdgeImgBox> & boxes, int pad = 0)
{
  for (const auto & b : boxes) {
    if (b.w <= 0 || b.h <= 0) {
      continue;
    }
    if (x >= b.x - pad && x < b.x + b.w + pad &&
      y >= b.y - pad && y < b.y + b.h + pad)
    {
      return true;
    }
  }
  return false;
}

inline int bgr_luma(const uint8_t * px)
{
  return (29 * static_cast<int>(px[0]) +
          150 * static_cast<int>(px[1]) +
          77 * static_cast<int>(px[2])) >> 8;
}

inline int local_seed_luma(const uint8_t * rptr, int img_w, int u)
{
  const int u0 = clamp_i(u - 1, 0, img_w - 1);
  const int u1 = clamp_i(u, 0, img_w - 1);
  const int u2 = clamp_i(u + 1, 0, img_w - 1);
  int a = bgr_luma(rptr + static_cast<size_t>(u0) * 3U);
  int b = bgr_luma(rptr + static_cast<size_t>(u1) * 3U);
  int c = bgr_luma(rptr + static_cast<size_t>(u2) * 3U);
  if (a > b) { std::swap(a, b); }
  if (b > c) { std::swap(b, c); }
  if (a > b) { std::swap(a, b); }
  return b;
}

inline bool is_blue_px(int b, int g, int r, int blue_margin)
{
  const int max_rg = std::max(g, r);
  const int diff = b - max_rg;
  if (diff > blue_margin && b > 50) {
    return true;
  }
  if (diff > std::max(6, blue_margin - 5) && b > r + 16 && b > g + 12 && b > 60) {
    return true;
  }
  return false;
}

inline bool is_glare_blue_px(int b, int g, int r, int b_minus_r, int b_minus_g)
{
  return (b > 65) && ((b - r) >= b_minus_r) && ((b - g) >= b_minus_g) && (b > g) && (b > r);
}

inline bool is_red_px(int b, int g, int r, int red_margin)
{
  const int max_gb = std::max(g, b);
  return ((r - max_gb) > red_margin && r > 75);
}

inline bool is_yellow_px(int b, int g, int r, int red_margin)
{
  return !is_red_px(b, g, r, red_margin) &&
    (r > b + 45) && (g > b + 45) && (g > 75) && (std::abs(r - g) < 42);
}

std::vector<MetricPt> resample_and_smooth_polyline(
  const std::vector<MetricPt> & raw,
  double ds_step,
  int smooth_passes)
{
  std::vector<MetricPt> out;
  if (raw.size() < 2U) {
    return raw;
  }

  std::vector<double> cum_s(raw.size(), 0.0);
  for (size_t i = 1; i < raw.size(); ++i) {
    const double seg = std::hypot(raw[i].d - raw[i - 1].d, raw[i].y - raw[i - 1].y);
    cum_s[i] = cum_s[i - 1] + seg;
  }
  const double total_s = cum_s.back();
  if (total_s < ds_step * 0.5) {
    out.push_back(raw.front());
    return out;
  }

  size_t seg_idx = 0;
  for (double s = 0.0; s <= total_s + 1e-6; s += ds_step) {
    const double s_clamped = std::min(s, total_s);
    while (seg_idx + 1 < raw.size() && cum_s[seg_idx + 1] < s_clamped) {
      ++seg_idx;
    }
    if (seg_idx + 1 >= raw.size()) {
      MetricPt p = raw.back();
      p.s = s_clamped;
      out.push_back(p);
      break;
    }
    const double seg_len = cum_s[seg_idx + 1] - cum_s[seg_idx];
    const double t = (seg_len > 1e-6) ? ((s_clamped - cum_s[seg_idx]) / seg_len) : 0.0;
    MetricPt p{};
    p.d = raw[seg_idx].d + t * (raw[seg_idx + 1].d - raw[seg_idx].d);
    p.y = raw[seg_idx].y + t * (raw[seg_idx + 1].y - raw[seg_idx].y);
    p.s = s_clamped;
    out.push_back(p);
  }

  if (out.size() >= 3U) {
    std::vector<MetricPt> tmp(out.size());
    for (int pass = 0; pass < smooth_passes; ++pass) {
      tmp = out;
      for (size_t i = 1; i + 1 < out.size(); ++i) {
        out[i].d = 0.25 * tmp[i - 1].d + 0.50 * tmp[i].d + 0.25 * tmp[i + 1].d;
        out[i].y = 0.25 * tmp[i - 1].y + 0.50 * tmp[i].y + 0.25 * tmp[i + 1].y;
      }
    }
    out[0].s = 0.0;
    for (size_t i = 1; i < out.size(); ++i) {
      out[i].s = out[i - 1].s + std::hypot(out[i].d - out[i - 1].d, out[i].y - out[i - 1].y);
    }
  }

  return out;
}

struct EdgeSample
{
  MetricPt pt{};
  EdgeImgPoint px{};
};

std::vector<EdgeSample> select_best_edge_chain(const std::vector<EdgeSample> & samples)
{
  if (samples.size() < 4U) {
    return {};
  }
  std::vector<std::vector<EdgeSample>> chains;
  chains.emplace_back();
  chains.back().push_back(samples.front());
  for (size_t i = 1; i < samples.size(); ++i) {
    const auto & prev = chains.back().back();
    const auto & cur = samples[i];
    const double dd = std::abs(cur.pt.d - prev.pt.d);
    const double dy = std::abs(cur.pt.y - prev.pt.y);
    const double dist = std::hypot(dd, dy);
    if (dist > 0.14 || (dy > 0.09 && dd < 0.05)) {
      chains.emplace_back();
    }
    chains.back().push_back(cur);
  }

  int best_idx = -1;
  double best_score = -1e9;
  for (size_t c = 0; c < chains.size(); ++c) {
    const auto & ch = chains[c];
    if (ch.size() < 4U) {
      continue;
    }
    double arc_len = 0.0;
    for (size_t i = 1; i < ch.size(); ++i) {
      arc_len += std::hypot(ch[i].pt.d - ch[i - 1].pt.d, ch[i].pt.y - ch[i - 1].pt.y);
    }
    if (arc_len < 0.12) {
      continue;
    }
    const double sc = arc_len - 0.35 * ch.front().pt.d;
    if (sc > best_score) {
      best_score = sc;
      best_idx = static_cast<int>(c);
    }
  }
  if (best_idx < 0) {
    return {};
  }
  return chains[static_cast<size_t>(best_idx)];
}

// Offset a boundary polyline inward by `half_w`:
//   For left edge (+y side), inward is RIGHT -> inward_sign = -1 -> (+uy, -ux)
//   For right edge (-y side), inward is LEFT -> inward_sign = +1 -> (-uy, +ux)
// Uses a +/-4-sample (~0.24 m) chord tangent so 1px perspective quantization never
// blows up normal vectors into zigzag artifacts.
std::vector<MetricPt> offset_edge_inward(
  const std::vector<MetricPt> & poly,
  double inward_sign,
  double half_w)
{
  std::vector<MetricPt> out;
  if (poly.size() < 2U) {
    return out;
  }
  out.reserve(poly.size());
  const size_t win = 4U;
  for (size_t i = 0; i < poly.size(); ++i) {
    const size_t i0 = (i > win) ? (i - win) : 0U;
    const size_t i1 = std::min(poly.size() - 1U, i + win);
    const double dx = poly[i1].d - poly[i0].d;
    const double dy = poly[i1].y - poly[i0].y;
    const double len = std::hypot(dx, dy);
    if (len < 1e-6) {
      continue;
    }
    const double ux = dx / len;
    const double uy = dy / len;
    // Left normal = (-uy, +ux); Right normal = (+uy, -ux)
    const double nx = -inward_sign * uy;
    const double ny = inward_sign * ux;
    MetricPt p{};
    p.d = poly[i].d + half_w * nx;
    p.y = poly[i].y + half_w * ny;
    p.s = poly[i].s;
    if (out.size() >= 2U) {
      const auto & p1 = out[out.size() - 2U];
      const auto & p2 = out.back();
      const double d0x = p2.d - p1.d;
      const double d0y = p2.y - p1.y;
      const double l0 = std::hypot(d0x, d0y);
      const double d1x = p.d - p2.d;
      const double d1y = p.y - p2.y;
      const double l1 = std::hypot(d1x, d1y);
      if (l0 > 1e-4 && l1 > 1e-4 && ((d0x * d1x + d0y * d1y) / (l0 * l1)) < -0.35) {
        continue;
      }
    }
    out.push_back(p);
  }
  return resample_and_smooth_polyline(out, 0.025, 2);
}

// Query closest lateral coordinate on a polyline at longitudinal coordinate d_q
bool interp_y_at_d(const std::vector<MetricPt> & poly, double d_q, double & out_y)
{
  if (poly.empty()) {
    return false;
  }
  int best_i = -1;
  double best_dd = 1e9;
  for (size_t i = 0; i < poly.size(); ++i) {
    const double dd = std::abs(poly[i].d - d_q);
    if (dd < best_dd) {
      best_dd = dd;
      best_i = static_cast<int>(i);
    }
  }
  if (best_i < 0 || best_dd > 0.08) {
    return false;
  }
  out_y = poly[static_cast<size_t>(best_i)].y;
  return true;
}

// Solve 3x3 linear system M * x = rhs via Gaussian elimination with partial pivoting
bool solve_3x3(double M[3][4], double x[3])
{
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    for (int r = col + 1; r < 3; ++r) {
      if (std::abs(M[r][col]) > std::abs(M[piv][col])) {
        piv = r;
      }
    }
    if (std::abs(M[piv][col]) < 1e-11) {
      return false;
    }
    if (piv != col) {
      for (int j = col; j < 4; ++j) {
        std::swap(M[col][j], M[piv][j]);
      }
    }
    const double diag = M[col][col];
    for (int r = col + 1; r < 3; ++r) {
      const double f = M[r][col] / diag;
      for (int j = col; j < 4; ++j) {
        M[r][j] -= f * M[col][j];
      }
    }
  }
  for (int r = 2; r >= 0; --r) {
    double sum = M[r][3];
    for (int j = r + 1; j < 3; ++j) {
      sum -= M[r][j] * x[j];
    }
    x[r] = sum / M[r][r];
  }
  return std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

// Chord-rotated quadratic + exact sagitta-circle curvature formula:
//   1) Zero straight-line degeneracy (collinear points yield c2 = 0 -> kappa = 0)
//   2) Singularity-free from 0 to 180 deg (no vertical-slope blowup on 90-deg T turns)
void fit_2d_circle_kappa(
  const std::vector<EdgeCenterPoint> & pts,
  double & out_kappa,
  double & out_radius_m,
  double & out_lat_err_m,
  double & out_heading_err_rad)
{
  out_kappa = 0.0;
  out_radius_m = 99.0;
  out_lat_err_m = 0.0;
  out_heading_err_rad = 0.0;

  if (pts.empty()) {
    return;
  }

  // Near lateral error near d = 0.12 m (or closest start point)
  double best_sd = 1e9;
  for (const auto & p : pts) {
    const double dd = std::abs(p.d_m - 0.12);
    if (dd < best_sd) {
      best_sd = dd;
      out_lat_err_m = p.y_m;
    }
  }

  if (pts.size() < 4U) {
    return;
  }

  // Initial heading from tangent between s ~ 0.04 and s ~ 0.22
  const EdgeCenterPoint & p0 = pts.front();
  size_t p_tan_idx = std::min(pts.size() - 1U, size_t{5});
  for (size_t i = 1; i < pts.size(); ++i) {
    if (pts[i].s_m - p0.s_m >= 0.18) {
      p_tan_idx = i;
      break;
    }
  }
  const double tdx = pts[p_tan_idx].d_m - p0.d_m;
  const double tdy = pts[p_tan_idx].y_m - p0.y_m;
  if (std::hypot(tdx, tdy) > 1e-4) {
    out_heading_err_rad = std::atan2(tdy, tdx);
  }

  // Collect points within golden horizon s <= 0.76 m
  size_t last_idx = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (pts[i].s_m > 0.76) {
      break;
    }
    last_idx = i;
  }
  if (last_idx < 4U || (pts[last_idx].s_m - p0.s_m) < 0.14) {
    return;
  }

  const EdgeCenterPoint & p_last = pts[last_idx];
  const double chord_dx = p_last.d_m - p0.d_m;
  const double chord_dy = p_last.y_m - p0.y_m;
  const double chord_len = std::hypot(chord_dx, chord_dy);
  if (chord_len < 0.12) {
    return;
  }
  const double theta = std::atan2(chord_dy, chord_dx);
  const double ct = std::cos(theta);
  const double st = std::sin(theta);
  const double mx = 0.5 * (p0.d_m + p_last.d_m);
  const double my = 0.5 * (p0.y_m + p_last.y_m);

  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
  double b0 = 0.0, b1 = 0.0, b2 = 0.0;
  for (size_t i = 0; i <= last_idx; ++i) {
    const double dx = pts[i].d_m - mx;
    const double dy = pts[i].y_m - my;
    const double u = dx * ct + dy * st;
    const double v = -dx * st + dy * ct;
    const double w = std::exp(-0.8 * pts[i].s_m);
    const double u2 = u * u;
    s0 += w;
    s1 += w * u;
    s2 += w * u2;
    s3 += w * u2 * u;
    s4 += w * u2 * u2;
    b0 += w * v;
    b1 += w * u * v;
    b2 += w * u2 * v;
  }
  s4 += 1e-5;

  double M[3][4] = {
    {s0, s1, s2, b0},
    {s1, s2, s3, b1},
    {s2, s3, s4, b2}
  };
  double c[3] = {0.0, 0.0, 0.0};
  if (!solve_3x3(M, c)) {
    return;
  }

  const double c1 = c[1];
  const double c2 = c[2];
  const double denom = std::pow(1.0 + c1 * c1, 1.5);
  double kappa = (2.0 * c2) / std::max(1e-6, denom);
  if (!std::isfinite(kappa)) {
    return;
  }
  if (std::abs(kappa) < 0.03) {
    kappa = 0.0;
  }
  out_kappa = clamp_d(kappa, -3.5, 3.5);
  out_radius_m = (std::abs(out_kappa) > 1e-3) ? (1.0 / std::abs(out_kappa)) : 99.0;
}

bool fit_segment_kappa(
  const std::vector<EdgeCenterPoint> & pts,
  double s_min,
  double s_max,
  bool uniform_weight,
  double & out_kappa,
  double & out_chord_len)
{
  out_kappa = 0.0;
  out_chord_len = 0.0;
  if (pts.size() < 4U) {
    return false;
  }
  size_t i0 = pts.size();
  size_t i1 = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (pts[i].s_m >= s_min && pts[i].s_m <= s_max) {
      if (i0 == pts.size()) {
        i0 = i;
      }
      i1 = i;
    }
  }
  if (i0 >= pts.size() || i1 <= i0 || (i1 - i0 + 1U) < 4U) {
    return false;
  }
  const EdgeCenterPoint & p_start = pts[i0];
  const EdgeCenterPoint & p_last = pts[i1];
  const double chord_dx = p_last.d_m - p_start.d_m;
  const double chord_dy = p_last.y_m - p_start.y_m;
  const double chord_len = std::hypot(chord_dx, chord_dy);
  out_chord_len = chord_len;
  if (chord_len < 0.12) {
    return false;
  }
  const double theta = std::atan2(chord_dy, chord_dx);
  const double ct = std::cos(theta);
  const double st = std::sin(theta);
  const double mx = 0.5 * (p_start.d_m + p_last.d_m);
  const double my = 0.5 * (p_start.y_m + p_last.y_m);

  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
  double b0 = 0.0, b1 = 0.0, b2 = 0.0;
  for (size_t i = i0; i <= i1; ++i) {
    const double dx = pts[i].d_m - mx;
    const double dy = pts[i].y_m - my;
    const double u = dx * ct + dy * st;
    const double v = -dx * st + dy * ct;
    const double w = uniform_weight ? 1.0 : std::exp(-0.8 * (pts[i].s_m - p_start.s_m));
    const double u2 = u * u;
    s0 += w;
    s1 += w * u;
    s2 += w * u2;
    s3 += w * u2 * u;
    s4 += w * u2 * u2;
    b0 += w * v;
    b1 += w * u * v;
    b2 += w * u2 * v;
  }
  s4 += 1e-5;

  double M[3][4] = {
    {s0, s1, s2, b0},
    {s1, s2, s3, b1},
    {s2, s3, s4, b2}
  };
  double c[3] = {0.0, 0.0, 0.0};
  if (!solve_3x3(M, c)) {
    return false;
  }
  const double denom = std::pow(1.0 + c[1] * c[1], 1.5);
  double kappa = (2.0 * c[2]) / std::max(1e-6, denom);
  if (!std::isfinite(kappa)) {
    return false;
  }
  if (std::abs(kappa) < 0.03) {
    kappa = 0.0;
  }
  out_kappa = clamp_d(kappa, -2.8, 2.8);
  return true;
}

void build_corridor_slices_from_centerline(
  const std::vector<EdgeCenterPoint> & cl,
  double max_horizon_m,
  std::vector<BevCorridorSlice> & out_slices)
{
  out_slices.clear();
  if (cl.empty()) {
    return;
  }
  for (double d = 0.04; d <= max_horizon_m + 1e-6; d += 0.02) {
    BevCorridorSlice sl{};
    sl.d_m = d;
    // Find closest centerline point in d (within 0.035m)
    int best_i = -1;
    double best_dd = 1e9;
    for (size_t i = 0; i < cl.size(); ++i) {
      const double dd = std::abs(cl[i].d_m - d);
      if (dd < best_dd) {
        best_dd = dd;
        best_i = static_cast<int>(i);
      }
    }
    if (best_i >= 0 && best_dd <= 0.035) {
      const auto & cp = cl[static_cast<size_t>(best_i)];
      sl.valid = true;
      sl.y_raw_left = cp.y_raw_left;
      sl.y_raw_right = cp.y_raw_right;
      sl.y_safe_left = cp.y_safe_left;
      sl.y_safe_right = cp.y_safe_right;
      sl.y_target = cp.y_m;
    }
    out_slices.push_back(sl);
  }
}

}  // namespace

EdgeLaneTracker::EdgeLaneTracker(const EdgeLaneConfig & cfg)
{
  set_config(cfg);
}

void EdgeLaneTracker::set_config(const EdgeLaneConfig & cfg)
{
  cfg_ = cfg;
  cfg_.roi_top_ratio = clamp_d(cfg_.roi_top_ratio, 0.20, 0.92);
  cfg_.blue_margin = clamp_i(cfg_.blue_margin, 5, 100);
  cfg_.edge_grad_thresh = clamp_i(cfg_.edge_grad_thresh, 6, 120);
  cfg_.edge_dark_ratio = clamp_d(cfg_.edge_dark_ratio, 0.25, 0.85);
  cfg_.red_wall_margin = clamp_i(cfg_.red_wall_margin, 15, 140);
  cfg_.nominal_lane_width_m = clamp_d(cfg_.nominal_lane_width_m, 0.25, 0.80);
  cfg_.rear_axle_to_bumper_m = clamp_d(cfg_.rear_axle_to_bumper_m, 0.05, 0.35);
  cfg_.cone_bypass_lead_in_m = clamp_d(cfg_.cone_bypass_lead_in_m, 0.12, 0.60);
  cfg_.cone_bypass_hold_after_m = clamp_d(cfg_.cone_bypass_hold_after_m, 0.05, 0.45);
  cfg_.cone_bypass_decay_rate_mps = clamp_d(cfg_.cone_bypass_decay_rate_mps, 0.10, 1.50);
  cfg_.cone_min_intrusion_m = clamp_d(cfg_.cone_min_intrusion_m, 0.0, 0.12);
}

void EdgeLaneTracker::reset()
{
  has_prev_kappa_ = false;
  prev_kappa_ema_ = 0.0;
  prev_kappa_near_ema_ = 0.0;
  prev_kappa_far_ema_ = 0.0;
  prev_backbone_side_ = 0;
  prev_obs_pass_side_ = 0;
  prev_obs_d_ = 0.0;
  prev_obs_y_ = 0.0;
  prev_obs_miss_frames_ = 10;
  prev_obs_peak_shift_ = 0.0;
}

EdgeLaneResult EdgeLaneTracker::track(
  const uint8_t * bgr_data,
  int img_w,
  int img_h,
  int stride_bytes,
  const GroundProjector & projector,
  const std::vector<EdgeImgBox> & digit_exempt_boxes,
  const EdgeYellowCue & yellow_cue,
  const std::vector<EdgeObstacleBox> & red_obstacles,
  int branch_bias,
  bool force_right_t_turn,
  double dt_sec,
  bool finalize_obstacles,
  bool compass_goal_active,
  double compass_goal_local_rad,
  bool compass_forbid_reverse,
  double compass_reverse_local_rad)
{
  EdgeLaneResult res{};
  res.img_w = img_w;
  res.img_h = img_h;
  if (bgr_data == nullptr || img_w < 32 || img_h < 32 || stride_bytes < img_w * 3) {
    return res;
  }

  res.row_u_min.assign(static_cast<size_t>(img_h), -1);
  res.row_u_max.assign(static_cast<size_t>(img_h), -1);

  std::vector<EdgeImgBox> exempt_boxes = digit_exempt_boxes;
  if (yellow_cue.detected && yellow_cue.bbox.w > 0 && yellow_cue.bbox.h > 0) {
    EdgeImgBox yb = yellow_cue.bbox;
    yb.x -= 2;
    yb.y -= 2;
    yb.w += 4;
    yb.h += 4;
    exempt_boxes.push_back(yb);
  }

  auto row_ptr = [&](int y) -> const uint8_t * {
    return bgr_data + static_cast<size_t>(y) * static_cast<size_t>(stride_bytes);
  };

  // 1) Dynamic white road reference Y_road (75th percentile of bottom-center non-wall luma)
  std::vector<int> y_samples;
  const int sy0 = clamp_i(static_cast<int>(img_h * 0.72), 0, img_h - 1);
  const int sy1 = clamp_i(static_cast<int>(img_h * 0.96), sy0 + 1, img_h);
  const int sx0 = clamp_i(static_cast<int>(img_w * 0.25), 0, img_w - 1);
  const int sx1 = clamp_i(static_cast<int>(img_w * 0.75), sx0 + 1, img_w);
  y_samples.reserve(static_cast<size_t>(((sy1 - sy0 + 1) / 3) * ((sx1 - sx0 + 1) / 4)));
  for (int y = sy0; y < sy1; y += 3) {
    const uint8_t * rptr = row_ptr(y);
    for (int x = sx0; x < sx1; x += 4) {
      if (point_in_boxes(x, y, exempt_boxes, 1)) {
        continue;
      }
      const uint8_t * px = rptr + static_cast<size_t>(x) * 3U;
      const int b = px[0];
      const int g = px[1];
      const int r = px[2];
      if (is_blue_px(b, g, r, cfg_.blue_margin) || is_red_px(b, g, r, cfg_.red_wall_margin)) {
        continue;
      }
      const int lum = bgr_luma(px);
      if (lum >= 55) {
        y_samples.push_back(lum);
      }
    }
  }
  int y_road_ref = 160;
  if (y_samples.size() >= 30U) {
    const size_t p75 = (y_samples.size() * 3U) / 4U;
    std::nth_element(
      y_samples.begin(),
      y_samples.begin() + static_cast<std::ptrdiff_t>(p75),
      y_samples.end());
    y_road_ref = clamp_i(y_samples[p75], 75, 240);
  }
  const int dark_thresh = clamp_i(
    static_cast<int>(std::round(static_cast<double>(y_road_ref) * cfg_.edge_dark_ratio)),
    32,
    115);
  res.y_road_ref = y_road_ref;
  res.dark_luma_thresh = dark_thresh;

  // Decoupled metric Black+Yellow finish-line check: projects the physical ground band
  // [d_yel + 0.06, d_yel + 0.42] m across y in [-0.18, +0.18] m to bridge any 10cm white
  // gap between the yellow bar and the black+blue END finish wall, with glare-tolerant
  // blue detection and an image-strip fallback when yellow distance is unavailable.
  if (yellow_cue.detected && yellow_cue.bbox.w > 0 && yellow_cue.bbox.h > 0) {
    auto is_finish_wall_px = [&](int b, int g, int r, int lum) -> bool {
      const bool blue = is_blue_px(b, g, r, std::max(14, cfg_.blue_margin - 6));
      const bool dark = (lum < dark_thresh);
      const bool shadowed_blue =
        (lum < static_cast<int>(0.72 * static_cast<double>(y_road_ref))) && (b >= r + 6);
      return blue || dark || shadowed_blue;
    };

    const double d_yel = yellow_cue.d_bumper_m;
    int metric_wall = 0;
    int metric_tot = 0;
    int wall_rows = 0;
    if (d_yel > 0.02) {
      constexpr int kDepthSteps = 16;
      constexpr int kLatSteps = 19;
      for (int id = 0; id < kDepthSteps; ++id) {
        const double dd = (d_yel + 0.06) +
          (0.36 * static_cast<double>(id)) / static_cast<double>(kDepthSteps - 1);
        int row_wall = 0;
        int row_tot = 0;
        for (int iy = 0; iy < kLatSteps; ++iy) {
          const double yy = -0.18 +
            (0.36 * static_cast<double>(iy)) / static_cast<double>(kLatSteps - 1);
          double u = 0.0, v = 0.0;
          if (!projector.ground_to_pixel(dd, yy, u, v)) {
            continue;
          }
          const int ui = static_cast<int>(std::round(u));
          const int vi = static_cast<int>(std::round(v));
          if (ui < 0 || ui >= img_w || vi < 0 || vi >= img_h) {
            continue;
          }
          const uint8_t * px = row_ptr(vi) + static_cast<size_t>(ui) * 3U;
          const int lum = bgr_luma(px);
          row_tot++;
          metric_tot++;
          if (is_finish_wall_px(px[0], px[1], px[2], lum)) {
            row_wall++;
            metric_wall++;
          }
        }
        if (row_tot > 0 && row_wall * 100 >= row_tot * 55) {
          wall_rows++;
        }
      }
    }

    if (metric_tot >= 40) {
      const double ratio =
        static_cast<double>(metric_wall) / static_cast<double>(metric_tot);
      res.black_yellow_ratio = ratio;
      res.edge_dead_end_ahead = (ratio >= 0.38) || (wall_rows >= 4 && ratio >= 0.28);
    } else {
      const int strip_bot = clamp_i(yellow_cue.bbox.y - 3, 0, img_h);
      const int strip_top = clamp_i(strip_bot - 56, 0, strip_bot);
      const int pad_x = yellow_cue.bbox.w / 10;
      const int strip_x0 = clamp_i(yellow_cue.bbox.x + pad_x, 0, img_w - 1);
      const int strip_x1 = clamp_i(yellow_cue.bbox.x + yellow_cue.bbox.w - pad_x, strip_x0 + 1, img_w);

      int wall_cnt = 0;
      int total_px = 0;
      for (int y = strip_top; y < strip_bot; ++y) {
        const uint8_t * rptr = row_ptr(y);
        for (int x = strip_x0; x < strip_x1; ++x) {
          total_px++;
          const uint8_t * px = rptr + static_cast<size_t>(x) * 3U;
          const int lum = bgr_luma(px);
          if (is_finish_wall_px(px[0], px[1], px[2], lum)) {
            wall_cnt++;
          }
        }
      }
      const double ratio = (total_px > 0) ?
        (static_cast<double>(wall_cnt) / static_cast<double>(total_px)) : 0.0;
      res.black_yellow_ratio = ratio;
      res.edge_dead_end_ahead = (ratio >= 0.40);
    }
  }

  auto classify_px = [&](int x, int y, int & out_luma) -> PxClass {
    const uint8_t * px = row_ptr(y) + static_cast<size_t>(x) * 3U;
    const int b = px[0];
    const int g = px[1];
    const int r = px[2];
    out_luma = bgr_luma(px);
    if (point_in_boxes(x, y, exempt_boxes, 0)) {
      return PX_ROAD;
    }
    if (is_blue_px(b, g, r, cfg_.blue_margin)) {
      return PX_WALL_BLUE;
    }
    if (is_red_px(b, g, r, cfg_.red_wall_margin)) {
      return PX_WALL_RED;
    }
    if (out_luma < dark_thresh) {
      return PX_WALL_BLACK;
    }
    return PX_ROAD;
  };

  auto sticker_max_px_at_row = [&](int v) -> int {
    const double lw_px = projector.lane_width_px_at_row(
      static_cast<double>(v), cfg_.nominal_lane_width_m);
    if (lw_px > 20.0) {
      return clamp_i(static_cast<int>(std::round(0.42 * lw_px)), 16, 110);
    }
    return clamp_i(static_cast<int>(0.18 * img_w), 24, 110);
  };

  // Unified metric-bounded (<= ~18cm) interior digit-sticker detector:
  // Supports blue, dark, colored, or noisy textured finals digit stickers directly on white road,
  // resuming >= 8px bright white road on the far side within max_sticker_px.
  // True track borders / roundabout islands have a black tape border (>= 3px) + blue mat
  // or exceed max_sticker_px, so they are NEVER crossed onto floor tiles!
  auto peek_interior_sticker = [&](int v, int start_x, int dir, int max_px) -> int {
    int p = start_x;
    int dark_lead = 0;
    int non_white_cnt = 0;
    int blue_cnt = 0;
    int total = 0;
    int white_after = 0;
    bool saw_black_tape = false;
    while (p >= 0 && p < img_w && total < max_px) {
      int pl = 0;
      const PxClass pcls = classify_px(p, v, pl);
      if (pcls == PX_WALL_RED) {
        return -1;
      }
      if (pcls == PX_WALL_BLACK) {
        dark_lead++;
        if (dark_lead >= 3) {
          saw_black_tape = true;
        }
        non_white_cnt++;
        white_after = 0;
      } else if (pcls == PX_WALL_BLUE) {
        blue_cnt++;
        non_white_cnt++;
        dark_lead = 0;
        white_after = 0;
      } else {
        if (pl >= static_cast<int>(0.64 * y_road_ref)) {
          white_after++;
          if (white_after >= 8 && non_white_cnt >= 3) {
            if (saw_black_tape && blue_cnt >= 3) {
              return -1;  // True black-tape + blue-mat border, never cross onto floor!
            }
            return p;
          }
        } else {
          // Dark/colored texture pixels that are darker than bright road
          non_white_cnt++;
          white_after = 0;
        }
      }
      p += dir;
      total++;
    }
    return -1;
  };

  auto is_hard_wall = [&](int x, int y) -> bool {
    int lum = 0;
    const PxClass cls = classify_px(x, y, lum);
    if (cls == PX_ROAD) {
      return false;
    }
    if (cls == PX_WALL_BLUE || cls == PX_WALL_BLACK) {
      const int max_half = sticker_max_px_at_row(y) / 2;
      bool open_l = false, open_r = false;
      int dark_l = 0, dark_r = 0;
      int blue_l = 0, blue_r = 0;
      for (int dx = 1; dx <= max_half && (x - dx) >= 0; ++dx) {
        int l2 = 0;
        const PxClass c2 = classify_px(x - dx, y, l2);
        if (c2 == PX_WALL_RED) { break; }
        if (c2 == PX_WALL_BLACK) { dark_l++; }
        if (c2 == PX_WALL_BLUE) { blue_l++; }
        if (dark_l >= 3 && blue_l >= 3) { break; }
        if (c2 == PX_ROAD && l2 >= static_cast<int>(0.64 * y_road_ref)) {
          open_l = true;
          break;
        }
      }
      for (int dx = 1; dx <= max_half && (x + dx) < img_w; ++dx) {
        int l2 = 0;
        const PxClass c2 = classify_px(x + dx, y, l2);
        if (c2 == PX_WALL_RED) { break; }
        if (c2 == PX_WALL_BLACK) { dark_r++; }
        if (c2 == PX_WALL_BLUE) { blue_r++; }
        if (dark_r >= 3 && blue_r >= 3) { break; }
        if (c2 == PX_ROAD && l2 >= static_cast<int>(0.64 * y_road_ref)) {
          open_r = true;
          break;
        }
      }
      if (open_l && open_r) {
        return false;
      }
    }
    return true;
  };

  // Outward horizontal border scan from u_seed in direction dir (-1 left, +1 right)
  auto scan_edge = [&](
    int v, int u_seed, int dir, int & out_u, bool & out_valid, bool & out_hit_red_border) {
    const int seed_lum = local_seed_luma(row_ptr(v), img_w, u_seed);
    int prev_lum_0 = seed_lum;
    int prev_lum_1 = seed_lum;
    int prev_lum_2 = seed_lum;
    int cur = u_seed;
    int hit_edge = -1;
    bool hit_image_border = false;
    out_hit_red_border = false;

    const int max_red_peek = std::max(28, static_cast<int>(0.48 * img_w));
    const int max_sticker_px = sticker_max_px_at_row(v);
    const int grad_luma_cap = std::min(
      y_road_ref - 20,
      static_cast<int>(std::round(0.76 * static_cast<double>(y_road_ref))));
    const int glare_luma_cap = std::min(
      y_road_ref - 10,
      static_cast<int>(std::round(0.85 * static_cast<double>(y_road_ref))));

    // Additive switch: when enable_shadow_edge_guard is true, verify mid-gray / cool-tinted
    // transitions are backed by an actual outer blue mat, deep-black tape, or frame border
    // before terminating scan_edge (penetrating baffle shadows & cool white lighting).
    auto confirm_true_outer_wall = [&](int u_hit) -> bool {
      int deep_dark_cnt = 0;
      int strong_blue_cnt = 0;
      const int deep_dark_cap = std::min(58, std::max(38, dark_thresh - 18));
      for (int s = 1; s <= 18; ++s) {
        const int ux = u_hit + s * dir;
        if (ux < 0 || ux >= img_w) {
          return true;
        }
        int ul = 0;
        const PxClass ucls = classify_px(ux, v, ul);
        if (ucls == PX_WALL_BLUE) {
          strong_blue_cnt++;
          if (strong_blue_cnt >= 3) {
            return true;
          }
        } else if (ucls == PX_WALL_BLACK && ul < deep_dark_cap) {
          deep_dark_cnt++;
          if (deep_dark_cnt >= 3) {
            return true;
          }
        }
      }
      return false;
    };

    while (true) {
      const int nxt = cur + dir;
      if (nxt < 0 || nxt >= img_w) {
        hit_edge = cur;
        hit_image_border = true;
        break;
      }

      int lum = 0;
      const PxClass cls = classify_px(nxt, v, lum);

      if (cls == PX_WALL_BLUE) {
        const int skip_to = peek_interior_sticker(v, nxt, dir, max_sticker_px);
        if (skip_to >= 0) {
          cur = skip_to;
          const int resume_lum = local_seed_luma(row_ptr(v), img_w, cur);
          prev_lum_0 = prev_lum_1 = prev_lum_2 = resume_lum;
          continue;
        }
        hit_edge = nxt;
        break;
      } else if (cls == PX_WALL_BLACK) {
        // First check if this dark edge is merely the 1-2px rim of an interior blue sticker
        const int skip_to = peek_interior_sticker(v, nxt, dir, max_sticker_px);
        if (skip_to >= 0) {
          cur = skip_to;
          const int resume_lum = local_seed_luma(row_ptr(v), img_w, cur);
          prev_lum_0 = prev_lum_1 = prev_lum_2 = resume_lum;
          continue;
        }
        const int nxt2 = nxt + dir;
        if (nxt2 < 0 || nxt2 >= img_w) {
          hit_edge = nxt;
          break;
        }
        int lum2 = 0;
        const PxClass cls2 = classify_px(nxt2, v, lum2);
        if (cls2 == PX_WALL_RED) {
          cur = nxt;
          continue;
        }
        if (cls2 != PX_ROAD) {
          if (cfg_.enable_shadow_edge_guard &&
            lum >= std::max(54, dark_thresh - 26) &&
            !confirm_true_outer_wall(nxt))
          {
            prev_lum_2 = prev_lum_1;
            prev_lum_1 = prev_lum_0;
            prev_lum_0 = lum;
            cur = nxt;
            continue;
          }
          hit_edge = nxt;
          break;
        }
      } else if (cls == PX_WALL_RED) {
        // Smart red handling: peek past contiguous red pixels.
        // If followed by blue/black/image border -> stop BEFORE the cone (border cone!).
        // If followed by >= 8px bright road -> pass through interior cone to outer track border!
        int p = nxt;
        int red_len = 0;
        while (p >= 0 && p < img_w && red_len < max_red_peek) {
          int pl = 0;
          if (classify_px(p, v, pl) != PX_WALL_RED) {
            break;
          }
          p += dir;
          red_len++;
        }
        int road_after = 0;
        int q = p;
        while (q >= 0 && q < img_w && road_after < 8) {
          int ql = 0;
          const PxClass qcls = classify_px(q, v, ql);
          if (qcls != PX_ROAD || ql < static_cast<int>(0.62 * y_road_ref)) {
            break;
          }
          q += dir;
          road_after++;
        }
        if (road_after >= 8) {
          cur = q - dir;
          const int resume_lum = local_seed_luma(row_ptr(v), img_w, cur);
          prev_lum_0 = prev_lum_1 = prev_lum_2 = resume_lum;
          continue;
        } else {
          hit_edge = nxt;
          out_hit_red_border = true;
          break;
        }
      } else {
        const uint8_t * npx = row_ptr(v) + static_cast<size_t>(nxt) * 3U;
        const bool nxt_yellow = is_yellow_px(npx[0], npx[1], npx[2], cfg_.red_wall_margin);
        const int inner_avg = (prev_lum_0 + prev_lum_1 + prev_lum_2) / 3;

        // Anti-glare Shield 1: continuous cool glare-washed blue mat (>= 4 px outward, not a sticker)
        if (!nxt_yellow && !point_in_boxes(nxt, v, exempt_boxes, 0) &&
          is_glare_blue_px(
            npx[0], npx[1], npx[2], cfg_.glare_blue_b_minus_r, cfg_.glare_blue_b_minus_g))
        {
          int gb_cnt = 1;
          for (int s = 1; s < 5; ++s) {
            const int ux = nxt + s * dir;
            if (ux < 0 || ux >= img_w) {
              break;
            }
            const uint8_t * uxpx = row_ptr(v) + static_cast<size_t>(ux) * 3U;
            if (is_blue_px(uxpx[0], uxpx[1], uxpx[2], cfg_.blue_margin) ||
              is_glare_blue_px(
                uxpx[0], uxpx[1], uxpx[2], cfg_.glare_blue_b_minus_r, cfg_.glare_blue_b_minus_g))
            {
              gb_cnt++;
            } else {
              break;
            }
          }
          if (gb_cnt >= 4) {
            const int skip_to = peek_interior_sticker(v, nxt, dir, max_sticker_px);
            if (skip_to >= 0) {
              cur = skip_to;
              const int resume_lum = local_seed_luma(row_ptr(v), img_w, cur);
              prev_lum_0 = prev_lum_1 = prev_lum_2 = resume_lum;
              continue;
            }
            if (!(cfg_.enable_shadow_edge_guard && !confirm_true_outer_wall(nxt))) {
              hit_edge = nxt;
              break;
            }
          }
        }

        auto is_red_ramp = [&](int u0) -> bool {
          for (int s = 1; s <= 2; ++s) {
            const int ux = u0 + s * dir;
            if (ux < 0 || ux >= img_w) {
              break;
            }
            int rl = 0;
            const PxClass rcls = classify_px(ux, v, rl);
            if (rcls == PX_WALL_RED) {
              return true;
            }
            if (rcls == PX_WALL_BLUE) {
              break;
            }
          }
          return false;
        };

        // Gradient drop check (White -> Black tape transition even in dim/bright spots)
        if (!nxt_yellow && (inner_avg - lum) >= cfg_.edge_grad_thresh && lum < grad_luma_cap) {
          if (is_red_ramp(nxt)) {
            cur = nxt;
            continue;
          }
          const int nxt2 = nxt + dir;
          int lum2 = lum;
          if (nxt2 >= 0 && nxt2 < img_w) {
            classify_px(nxt2, v, lum2);
          }
          if ((inner_avg - lum2) >= (cfg_.edge_grad_thresh - 4) && lum2 < (grad_luma_cap + 4)) {
            const int skip_to = peek_interior_sticker(v, nxt, dir, max_sticker_px);
            if (skip_to >= 0) {
              cur = skip_to;
              const int resume_lum = local_seed_luma(row_ptr(v), img_w, cur);
              prev_lum_0 = prev_lum_1 = prev_lum_2 = resume_lum;
              continue;
            }
            if (!(cfg_.enable_shadow_edge_guard &&
              lum >= std::max(54, dark_thresh - 20) &&
              !confirm_true_outer_wall(nxt)))
            {
              hit_edge = nxt;
              break;
            }
          }
        }

        // Anti-glare Shield 2: glare-washed grey tape (lum 82..95) immediately followed by weak/strong blue
        const int glare_drop_thresh = std::max(14, cfg_.edge_grad_thresh - 10);
        if (!nxt_yellow && !is_red_ramp(nxt) && (inner_avg - lum) >= glare_drop_thresh && lum < glare_luma_cap) {
          int blue_peek = 0;
          for (int s = 3; s <= 10; ++s) {
            const int ux = nxt + s * dir;
            if (ux < 0 || ux >= img_w) {
              break;
            }
            const uint8_t * uxpx = row_ptr(v) + static_cast<size_t>(ux) * 3U;
            if (is_blue_px(uxpx[0], uxpx[1], uxpx[2], cfg_.blue_margin) ||
              is_glare_blue_px(
                uxpx[0], uxpx[1], uxpx[2], cfg_.glare_blue_b_minus_r, cfg_.glare_blue_b_minus_g))
            {
              blue_peek++;
            }
          }
          if (blue_peek >= 3) {
            const int skip_to = peek_interior_sticker(v, nxt, dir, max_sticker_px);
            if (skip_to >= 0) {
              cur = skip_to;
              const int resume_lum = local_seed_luma(row_ptr(v), img_w, cur);
              prev_lum_0 = prev_lum_1 = prev_lum_2 = resume_lum;
              continue;
            }
            hit_edge = nxt;
            break;
          }
        }
      }

      prev_lum_2 = prev_lum_1;
      prev_lum_1 = prev_lum_0;
      prev_lum_0 = lum;
      cur = nxt;
    }

    if (hit_edge < 0) {
      hit_edge = (dir < 0) ? 0 : (img_w - 1);
      hit_image_border = true;
    }
    out_u = hit_edge;
    out_valid = (!hit_image_border) && (!out_hit_red_border) && (out_u > 2) && (out_u < img_w - 3);
  };

  struct Span
  {
    int u0{0};
    int u1{0};
    int width() const { return u1 - u0 + 1; }
    int center() const { return (u0 + u1) / 2; }
  };

  auto find_spans_in_range = [&](int v, int x_min, int x_max, int min_w) -> std::vector<Span> {
    std::vector<Span> spans;
    const int x0 = clamp_i(x_min, 0, img_w - 1);
    const int x1 = clamp_i(x_max, x0, img_w - 1);
    int run_start = -1;
    for (int x = x0; x <= x1 + 1; ++x) {
      const bool ok = (x <= x1) ? (!is_hard_wall(x, v)) : false;
      if (ok && run_start < 0) {
        run_start = x;
      } else if (!ok && run_start >= 0) {
        const int w = x - run_start;
        if (w >= min_w) {
          spans.push_back(Span{run_start, x - 1});
        }
        run_start = -1;
      }
    }
    return spans;
  };

  // 2) Bottom seed row & upward center-tracked row crawl
  const int v_bot_start = img_h - 4;
  const int v_top_limit = clamp_i(
    static_cast<int>(std::round(static_cast<double>(img_h) * (1.0 - cfg_.roi_top_ratio))),
    4,
    v_bot_start - 10);
  const int v_seed_min = std::max(v_top_limit, img_h - 96);

  int seed_v = -1;
  int seed_u = img_w / 2;
  for (int v = v_bot_start; v >= v_seed_min; v -= 2) {
    const auto spans = find_spans_in_range(v, 0, img_w - 1, 24);
    if (!spans.empty()) {
      int best_idx = 0;
      double best_score = -1e9;
      for (size_t i = 0; i < spans.size(); ++i) {
        const double sc = static_cast<double>(spans[i].width()) -
          0.65 * std::abs(static_cast<double>(spans[i].center()) - 0.5 * img_w);
        if (sc > best_score) {
          best_score = sc;
          best_idx = static_cast<int>(i);
        }
      }
      seed_v = v;
      seed_u = spans[static_cast<size_t>(best_idx)].center();
      break;
    }
  }
  if (seed_v < 0) {
    return res;
  }

  std::vector<RowScanInfo> rows;
  rows.reserve(static_cast<size_t>((seed_v - v_top_limit) / 2 + 2));

  int prev_ul = 0;
  int prev_ur = img_w - 1;
  int prev_umid = seed_u;
  bool has_prev_row = false;
  int prev_valid_ul = -1;
  int prev_valid_ur = -1;
  int prev_valid_ul_idx = -1;
  int prev_valid_ur_idx = -1;
  bool prev_hr_l = false;
  bool prev_hr_r = false;
  int consec_invalid = 0;
  int top_v = seed_v;

  for (int v = seed_v; v >= v_top_limit; v -= 2) {
    int u_seed = prev_umid;
    const bool on_yellow_row = yellow_cue.detected && yellow_cue.bbox.h > 0 &&
      (v >= yellow_cue.bbox.y - 4) && (v <= yellow_cue.bbox.y + yellow_cue.bbox.h + 4);

    if (has_prev_row) {
      if (is_hard_wall(u_seed, v)) {
        const auto spans = find_spans_in_range(
          v, std::max(0, prev_ul - 14), std::min(img_w - 1, prev_ur + 14), 14);
        if (spans.empty()) {
          // Allow turning sideways onto sharp 90-deg T/fork exit only when branch says so
          bool recovered = false;
          if (branch_bias > 0 || force_right_t_turn) {
            const auto r_spans = find_spans_in_range(v, prev_ur, img_w - 1, 16);
            if (!r_spans.empty()) {
              u_seed = r_spans.front().center();
              recovered = true;
            }
          } else if (branch_bias < 0) {
            const auto l_spans = find_spans_in_range(v, 0, prev_ul, 16);
            if (!l_spans.empty()) {
              u_seed = l_spans.back().center();
              recovered = true;
            }
          }
          if (!recovered) {
            if (on_yellow_row) {
              continue;
            }
            consec_invalid++;
            if (consec_invalid >= 3) {
              break;
            }
            continue;
          }
        } else if (spans.size() >= 2U) {
          if (branch_bias < 0) {
            u_seed = spans.front().center();
          } else if (branch_bias > 0 || force_right_t_turn) {
            u_seed = spans.back().center();
          } else if (compass_goal_active && std::abs(compass_goal_local_rad) > 0.35) {
            int best_i = 0;
            double best_sc = -1e9;
            for (size_t i = 0; i < spans.size(); ++i) {
              double dm = 0.0, ym = 0.0;
              double sc = -0.004 * static_cast<double>(std::abs(spans[i].center() - prev_umid));
              if (projector.pixel_to_ground(
                  static_cast<double>(spans[i].center()), static_cast<double>(v), dm, ym))
              {
                const double span_yaw = std::atan2(ym, std::max(0.05, dm));
                sc += std::cos(wrap_angle_rad(span_yaw - compass_goal_local_rad));
                if (compass_forbid_reverse) {
                  const double rev_err = std::abs(wrap_angle_rad(span_yaw - compass_reverse_local_rad));
                  if (rev_err < 1.05) {
                    sc -= 1.5 * (1.0 - rev_err / 1.05);
                  }
                }
              }
              if (sc > best_sc) {
                best_sc = sc;
                best_i = static_cast<int>(i);
              }
            }
            u_seed = spans[static_cast<size_t>(best_i)].center();
          } else {
            int best_i = 0;
            int best_dist = 100000;
            for (size_t i = 0; i < spans.size(); ++i) {
              const int dist = std::abs(spans[i].center() - prev_umid);
              if (dist < best_dist) {
                best_dist = dist;
                best_i = static_cast<int>(i);
              }
            }
            u_seed = spans[static_cast<size_t>(best_i)].center();
          }
        } else {
          u_seed = spans[0].center();
        }
      } else {
        // Even if prev_umid is free, check if a fork island split opened within [prev_ul, prev_ur]
        if (branch_bias != 0) {
          const auto spans = find_spans_in_range(
            v, std::max(0, prev_ul - 6), std::min(img_w - 1, prev_ur + 6), 14);
          if (spans.size() >= 2U) {
            u_seed = (branch_bias < 0) ? spans.front().center() : spans.back().center();
          }
        }
      }
    }

    int u_l = 0, u_r = img_w - 1;
    bool lv = false, rv = false;
    bool hr_l = false, hr_r = false;
    scan_edge(v, u_seed, -1, u_l, lv, hr_l);
    scan_edge(v, u_seed, +1, u_r, rv, hr_r);

    if (u_r - u_l < 10) {
      if (!has_prev_row) {
        if (v > v_seed_min) {
          const auto respans = find_spans_in_range(v - 2, 0, img_w - 1, 24);
          if (!respans.empty()) {
            int best_idx = 0;
            double best_score = -1e9;
            for (size_t i = 0; i < respans.size(); ++i) {
              const double sc = static_cast<double>(respans[i].width()) -
                0.65 * std::abs(static_cast<double>(respans[i].center()) - 0.5 * img_w);
              if (sc > best_score) {
                best_score = sc;
                best_idx = static_cast<int>(i);
              }
            }
            prev_umid = respans[static_cast<size_t>(best_idx)].center();
          }
          continue;
        }
        break;
      }
      if (on_yellow_row) {
        continue;
      }
      consec_invalid++;
      if (consec_invalid >= 3) {
        break;
      }
      continue;
    }
    consec_invalid = 0;
    top_v = v;

    // Fill compact road span table (interpolating 2px step row v+1)
    res.row_u_min[static_cast<size_t>(v)] = static_cast<int16_t>(u_l);
    res.row_u_max[static_cast<size_t>(v)] = static_cast<int16_t>(u_r);
    if (v + 1 < img_h && res.row_u_min[static_cast<size_t>(v + 1)] < 0) {
      res.row_u_min[static_cast<size_t>(v + 1)] = static_cast<int16_t>(u_l);
      res.row_u_max[static_cast<size_t>(v + 1)] = static_cast<int16_t>(u_r);
    }

    // Outlier jump guard: suppress single-step horizontal wall hooks (> 28px inward or outward),
    // while allowing smooth re-entry after a border red-cone occlusion gap.
    bool lv_clean = lv;
    bool rv_clean = rv;
    const int cur_row_idx = static_cast<int>(rows.size());
    if (has_prev_row) {
      if (lv_clean) {
        if (prev_hr_l) {
          if (prev_valid_ul >= 0) {
            const int step_span = std::max(1, cur_row_idx - prev_valid_ul_idx);
            if (std::abs(u_l - prev_valid_ul) > 28 * step_span) {
              lv_clean = false;
            }
          }
        } else if (std::abs(u_l - prev_ul) > 28) {
          lv_clean = false;
        }
      }
      if (rv_clean) {
        if (prev_hr_r) {
          if (prev_valid_ur >= 0) {
            const int step_span = std::max(1, cur_row_idx - prev_valid_ur_idx);
            if (std::abs(u_r - prev_valid_ur) > 28 * step_span) {
              rv_clean = false;
            }
          }
        } else if (std::abs(u_r - prev_ur) > 28) {
          rv_clean = false;
        }
      }
    }

    rows.push_back(RowScanInfo{v, u_l, u_r, lv_clean, rv_clean, hr_l, hr_r});
    if (lv_clean) {
      prev_valid_ul = u_l;
      prev_valid_ul_idx = cur_row_idx;
    }
    if (rv_clean) {
      prev_valid_ur = u_r;
      prev_valid_ur_idx = cur_row_idx;
    }
    prev_hr_l = hr_l;
    prev_hr_r = hr_r;

    // Next-row tracking seed: follow visible edges smoothly
    if (lv_clean && rv_clean) {
      prev_umid = (u_l + u_r) / 2;
    } else if (lv_clean) {
      prev_umid = clamp_i(u_l + std::max(24, (prev_ur - prev_ul) / 2), 0, img_w - 1);
    } else if (rv_clean) {
      prev_umid = clamp_i(u_r - std::max(24, (prev_ur - prev_ul) / 2), 0, img_w - 1);
    } else {
      prev_umid = (u_l + u_r) / 2;
    }
    prev_ul = u_l;
    prev_ur = u_r;
    has_prev_row = true;
  }

  // Eliminate bottom-row and skipped-row (-1) holes in row_u_min / row_u_max
  if (!rows.empty()) {
    const int bot_u0 = rows.front().u_l;
    const int bot_u1 = rows.front().u_r;
    for (int v = rows.front().v + 1; v < img_h; ++v) {
      res.row_u_min[static_cast<size_t>(v)] = static_cast<int16_t>(bot_u0);
      res.row_u_max[static_cast<size_t>(v)] = static_cast<int16_t>(bot_u1);
    }
    for (size_t i = 1; i < rows.size(); ++i) {
      const int v0 = rows[i - 1].v;
      const int v1 = rows[i].v;
      const int span_v = v0 - v1;
      if (span_v > 1) {
        for (int v = v1 + 1; v < v0; ++v) {
          const double t = static_cast<double>(v - v1) / static_cast<double>(span_v);
          const int u0_interp = static_cast<int>(std::round(
            rows[i].u_l + t * (rows[i - 1].u_l - rows[i].u_l)));
          const int u1_interp = static_cast<int>(std::round(
            rows[i].u_r + t * (rows[i - 1].u_r - rows[i].u_r)));
          res.row_u_min[static_cast<size_t>(v)] = static_cast<int16_t>(clamp_i(u0_interp, 0, img_w - 1));
          res.row_u_max[static_cast<size_t>(v)] = static_cast<int16_t>(clamp_i(u1_interp, 0, img_w - 1));
        }
      }
    }
  }

  res.road_top_v = top_v;
  if (rows.size() < 4U) {
    return res;
  }

  // Anti-glare Shield 3: reject sudden single-side glare blowout when non-fork/non-T width expands abruptly
  if (branch_bias == 0 && !force_right_t_turn) {
    int prev_cl_u = -1, prev_cr_u = -1;
    bool has_prev_clean = false;
    const double max_glare_w = cfg_.nominal_lane_width_m + cfg_.glare_max_width_excess_m;
    const int jump_px = std::max(16, cfg_.glare_row_jump_px);
    for (auto & row : rows) {
      if (row.left_valid && row.right_valid && has_prev_clean) {
        double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
        if (projector.pixel_to_ground(static_cast<double>(row.u_l), static_cast<double>(row.v), dl, yl) &&
          projector.pixel_to_ground(static_cast<double>(row.u_r), static_cast<double>(row.v), dr, yr))
        {
          if ((yl - yr) > max_glare_w) {
            const int dl_px = std::abs(row.u_l - prev_cl_u);
            const int dr_px = std::abs(row.u_r - prev_cr_u);
            if (dl_px > jump_px && dr_px <= jump_px / 2) {
              row.left_valid = false;
              res.glare_rows_clamped++;
            } else if (dr_px > jump_px && dl_px <= jump_px / 2) {
              row.right_valid = false;
              res.glare_rows_clamped++;
            }
          }
        }
      }
      if (row.left_valid && row.right_valid) {
        prev_cl_u = row.u_l;
        prev_cr_u = row.u_r;
        has_prev_clean = true;
      }
    }
  }

  // 2a) Red-cone border occlusion bridge: when a 3D border red cone occludes a contiguous band
  //     of an outer track wall, bridge between the true unoccluded edges below and above the cone
  //     (0% effect when no red cone touches the border; never pulls walls inward on deep cones).
  {
    auto bridge_side = [&](bool is_left) {
      const size_t nr = rows.size();
      size_t i = 0;
      while (i < nr) {
        const bool occ = is_left ? rows[i].left_red_occ : rows[i].right_red_occ;
        if (!occ) {
          ++i;
          continue;
        }
        const size_t run_start = i;
        while (i < nr && (is_left ? rows[i].left_red_occ : rows[i].right_red_occ)) {
          ++i;
        }
        const size_t run_end = i;  // exclusive
        const size_t gap_rows = run_end - run_start;
        if (run_start == 0U || run_end >= nr || gap_rows == 0U || gap_rows > 24U) {
          continue;
        }
        const size_t a = run_start - 1U;
        const size_t b = run_end;
        const bool a_ok = is_left ? (rows[a].left_valid && !rows[a].left_red_occ)
                                  : (rows[a].right_valid && !rows[a].right_red_occ);
        const bool b_ok = is_left ? (rows[b].left_valid && !rows[b].left_red_occ)
                                  : (rows[b].right_valid && !rows[b].right_red_occ);
        if (!a_ok || !b_ok) {
          continue;
        }
        const int ua = is_left ? rows[a].u_l : rows[a].u_r;
        const int ub = is_left ? rows[b].u_l : rows[b].u_r;
        const int span = static_cast<int>(b - a);
        if (std::abs(ub - ua) > 28 * span) {
          continue;
        }
        for (size_t k = run_start; k < run_end; ++k) {
          const double t = static_cast<double>(k - a) / static_cast<double>(span);
          const int uk = clamp_i(static_cast<int>(std::round(ua + t * (ub - ua))), 0, img_w - 1);
          if (is_left) {
            rows[k].u_l = uk;
            rows[k].left_valid = true;
          } else {
            rows[k].u_r = uk;
            rows[k].right_valid = true;
          }
        }
      }
    };
    bridge_side(true);
    bridge_side(false);
  }

  // 2b) Image-space 5-tap smoothing of crawled edges to kill 1px staircase quantization
  //     before ground projection (prevents perspective amplification at far d).
  {
    const size_t nr = rows.size();
    if (nr >= 5U) {
      std::vector<int> ul_sm(nr, 0);
      std::vector<int> ur_sm(nr, 0);
      for (size_t i = 0; i < nr; ++i) {
        ul_sm[i] = rows[i].u_l;
        ur_sm[i] = rows[i].u_r;
      }
      for (size_t i = 0; i < nr; ++i) {
        if (rows[i].left_valid) {
          int sum = 0, cnt = 0;
          for (int k = -2; k <= 2; ++k) {
            const int idx = static_cast<int>(i) + k;
            if (idx >= 0 && idx < static_cast<int>(nr) &&
              rows[static_cast<size_t>(idx)].left_valid &&
              std::abs(rows[static_cast<size_t>(idx)].u_l - rows[i].u_l) < 35)
            {
              sum += rows[static_cast<size_t>(idx)].u_l;
              cnt++;
            }
          }
          if (cnt >= 2) {
            ul_sm[i] = (sum + cnt / 2) / cnt;
          }
        }
        if (rows[i].right_valid) {
          int sum = 0, cnt = 0;
          for (int k = -2; k <= 2; ++k) {
            const int idx = static_cast<int>(i) + k;
            if (idx >= 0 && idx < static_cast<int>(nr) &&
              rows[static_cast<size_t>(idx)].right_valid &&
              std::abs(rows[static_cast<size_t>(idx)].u_r - rows[i].u_r) < 35)
            {
              sum += rows[static_cast<size_t>(idx)].u_r;
              cnt++;
            }
          }
          if (cnt >= 2) {
            ur_sm[i] = (sum + cnt / 2) / cnt;
          }
        }
      }
      for (size_t i = 0; i < nr; ++i) {
        rows[i].u_l = ul_sm[i];
        rows[i].u_r = ur_sm[i];
      }
    }
  }

  // 3) Project valid boundary pixels to ground (d, y) + measure near lane width
  std::vector<EdgeSample> raw_left_samples;
  std::vector<EdgeSample> raw_right_samples;
  raw_left_samples.reserve(rows.size());
  raw_right_samples.reserve(rows.size());

  std::vector<double> width_samples;
  std::vector<double> far_width_samples;
  width_samples.reserve(rows.size());
  far_width_samples.reserve(rows.size());
  double max_d_seen = 0.0;
  const double max_abs_y = (branch_bias != 0) ? 1.20 : 0.85;

  for (const auto & row : rows) {
    double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
    bool ok_l = false, ok_r = false;
    if (row.left_valid &&
      projector.pixel_to_ground(static_cast<double>(row.u_l), static_cast<double>(row.v), dl, yl))
    {
      if (dl >= cfg_.min_d_m && dl <= cfg_.max_d_m && std::abs(yl) <= max_abs_y) {
        ok_l = true;
        raw_left_samples.push_back(EdgeSample{MetricPt{dl, yl, 0.0}, EdgeImgPoint{row.u_l, row.v}});
        max_d_seen = std::max(max_d_seen, dl);
      }
    }
    if (row.right_valid &&
      projector.pixel_to_ground(static_cast<double>(row.u_r), static_cast<double>(row.v), dr, yr))
    {
      if (dr >= cfg_.min_d_m && dr <= cfg_.max_d_m && std::abs(yr) <= max_abs_y) {
        ok_r = true;
        raw_right_samples.push_back(EdgeSample{MetricPt{dr, yr, 0.0}, EdgeImgPoint{row.u_r, row.v}});
        max_d_seen = std::max(max_d_seen, dr);
      }
    }
    if (ok_l && ok_r) {
      const double w = yl - yr;
      const double d_mid = 0.5 * (dl + dr);
      if (d_mid >= 0.14 && d_mid <= 0.50 && w >= 0.20 && w <= 1.20) {
        width_samples.push_back(w);
      }
      if (d_mid >= 0.42 && d_mid <= 0.88 && w >= 0.20 && w <= 1.40) {
        far_width_samples.push_back(w);
      }
    }
    // Also track max d of road interior even if both sides hit image border at bottom
    if (!ok_l && !ok_r) {
      double dm = 0.0, ym = 0.0;
      const double u_mid = 0.5 * static_cast<double>(row.u_l + row.u_r);
      if (projector.pixel_to_ground(u_mid, static_cast<double>(row.v), dm, ym) &&
        dm >= cfg_.min_d_m && dm <= cfg_.max_d_m)
      {
        max_d_seen = std::max(max_d_seen, dm);
      }
    }
  }
  res.road_max_d_m = max_d_seen;

  const std::vector<EdgeSample> best_left = select_best_edge_chain(raw_left_samples);
  const std::vector<EdgeSample> best_right = select_best_edge_chain(raw_right_samples);

  std::vector<MetricPt> raw_left;
  std::vector<MetricPt> raw_right;
  raw_left.reserve(best_left.size());
  raw_right.reserve(best_right.size());
  for (const auto & s : best_left) {
    raw_left.push_back(s.pt);
    res.left_edge_px.push_back(s.px);
  }
  for (const auto & s : best_right) {
    raw_right.push_back(s.pt);
    res.right_edge_px.push_back(s.px);
  }

  if (!width_samples.empty()) {
    const size_t mid = width_samples.size() / 2U;
    std::nth_element(
      width_samples.begin(),
      width_samples.begin() + static_cast<std::ptrdiff_t>(mid),
      width_samples.end());
    res.measured_lane_width_m = width_samples[mid];
  } else {
    res.measured_lane_width_m = cfg_.nominal_lane_width_m;
  }
  if (!far_width_samples.empty()) {
    const size_t fmid = far_width_samples.size() / 2U;
    std::nth_element(
      far_width_samples.begin(),
      far_width_samples.begin() + static_cast<std::ptrdiff_t>(fmid),
      far_width_samples.end());
    res.far_lane_width_m = far_width_samples[fmid];
  } else {
    res.far_lane_width_m = res.measured_lane_width_m;
  }

  // 4) Resample & smooth boundaries (4 passes damp staircase jitter smoothly while preserving curve radius),
  //    then build clean centerline with chord-normal inward offset
  const std::vector<MetricPt> left_sm = resample_and_smooth_polyline(raw_left, 0.03, 4);
  const std::vector<MetricPt> right_sm = resample_and_smooth_polyline(raw_right, 0.03, 4);

  for (const auto & p : left_sm) {
    res.left_metric.push_back(EdgeCenterPoint{p.s, p.d, p.y, p.y, p.y, p.y, p.y});
  }
  for (const auto & p : right_sm) {
    res.right_metric.push_back(EdgeCenterPoint{p.s, p.d, p.y, p.y, p.y, p.y, p.y});
  }

  const double half_w = 0.5 * cfg_.nominal_lane_width_m;
  const std::vector<MetricPt> from_left = offset_edge_inward(left_sm, -1.0, half_w);
  const std::vector<MetricPt> from_right = offset_edge_inward(right_sm, +1.0, half_w);

  std::vector<MetricPt> raw_center;
  if (branch_bias < 0) {
    if (from_left.size() >= 3U) {
      raw_center = from_left;
    } else {
      // Branch committed LEFT before left outer wall enters FOV: follow a gentle left-entry arc
      // instead of falling back onto the right-hand outer wall!
      for (double d = 0.06; d <= 0.56 + 1e-6; d += 0.025) {
        raw_center.push_back(MetricPt{d, clamp_d(+0.5 * 1.15 * d * d, -0.28, 0.28), 0.0});
      }
    }
    prev_backbone_side_ = -1;
  } else if (branch_bias > 0 || force_right_t_turn) {
    if (from_right.size() >= 3U) {
      raw_center = from_right;
    } else {
      const double k_arc = force_right_t_turn ? -1.65 : -1.35;
      for (double d = 0.06; d <= 0.56 + 1e-6; d += 0.025) {
        raw_center.push_back(MetricPt{d, clamp_d(0.5 * k_arc * d * d, -0.28, 0.28), 0.0});
      }
    }
    prev_backbone_side_ = +1;
  } else if (from_left.size() >= 2U && from_right.size() >= 2U) {
    // Fuse the two normal-offset centerlines cleanly with hysteresis so diverging
    // roundabout/fork walls never cause frame-to-frame backbone ping-ponging, while
    // respecting topology compass direction whenever left/right branches diverge.
    const double len_l = from_left.back().s;
    const double len_r = from_right.back().s;
    bool use_left_backbone = (len_l >= len_r);
    if (prev_backbone_side_ < 0 && len_r <= len_l + 0.15) {
      use_left_backbone = true;
    } else if (prev_backbone_side_ > 0 && len_l <= len_r + 0.15) {
      use_left_backbone = false;
    }
    if (compass_goal_active || compass_forbid_reverse) {
      bool branches_diverge = false;
      for (const auto & lp : from_left) {
        double min_d2 = 1e9;
        for (const auto & rp : from_right) {
          const double dd = lp.d - rp.d;
          const double dy = lp.y - rp.y;
          min_d2 = std::min(min_d2, dd * dd + dy * dy);
        }
        if (min_d2 > 0.12 * 0.12) {
          branches_diverge = true;
          break;
        }
      }
      if (branches_diverge) {
        auto score_branch = [&](const std::vector<MetricPt> & poly) -> double {
          const double ang = poly_branch_heading_rad(poly);
          double sc = 0.0;
          if (compass_goal_active) {
            sc += std::cos(wrap_angle_rad(ang - compass_goal_local_rad));
          }
          if (compass_forbid_reverse) {
            const double rev_err = std::abs(wrap_angle_rad(ang - compass_reverse_local_rad));
            if (rev_err < 1.05) {
              sc -= 1.5 * (1.0 - rev_err / 1.05);
            }
          }
          return sc;
        };
        const double sc_l = score_branch(from_left);
        const double sc_r = score_branch(from_right);
        if (std::abs(sc_l - sc_r) > 0.25) {
          use_left_backbone = (sc_l > sc_r);
        }
      }
    }
    prev_backbone_side_ = use_left_backbone ? -1 : +1;
    const std::vector<MetricPt> & backbone = use_left_backbone ? from_left : from_right;
    const std::vector<MetricPt> & partner = use_left_backbone ? from_right : from_left;

    raw_center.reserve(backbone.size());
    bool tilt_toward_backbone = false;
    bool tilt_toward_partner = false;
    const bool b_is_left = use_left_backbone;
    const bool p_is_left = !use_left_backbone;
    QuadPolyFit fit_b{}, fit_p{};
    if (cfg_.enable_edge_geo_straightener && branch_bias == 0 && !force_right_t_turn &&
      backbone.size() >= 6U && partner.size() >= 6U)
    {
      fit_b = fit_huber_quadratic(backbone, 0.015, 3);
      fit_p = fit_huber_quadratic(partner, 0.015, 3);
      auto max_inward_dev = [](
        const std::vector<MetricPt> & bad, bool bad_is_left,
        const QuadPolyFit & clean_fit, double d_lo, double d_hi) -> double
      {
        double max_inw = 0.0;
        for (const auto & pt : bad) {
          if (pt.d >= d_lo && pt.d <= d_hi) {
            const double inw = bad_is_left ? (clean_fit.eval(pt.d) - pt.y) : (pt.y - clean_fit.eval(pt.d));
            max_inw = std::max(max_inw, inw);
          }
        }
        return max_inw;
      };
      if (fit_b.valid && fit_p.valid) {
        const double inw_p = max_inward_dev(partner, p_is_left, fit_b, backbone.front().d, backbone.back().d);
        const double inw_b = max_inward_dev(backbone, b_is_left, fit_p, partner.front().d, partner.back().d);
        const bool b_clean =
          (fit_b.rms_m < 0.012 && fit_b.max_res_m < 0.022 && std::abs(2.0 * fit_b.c) < 1.25);
        const bool p_clean =
          (fit_p.rms_m < 0.012 && fit_p.max_res_m < 0.022 && std::abs(2.0 * fit_p.c) < 1.25);
        const bool p_bad =
          (fit_p.max_res_m >= 0.025 || fit_p.rms_m >= 0.015 ||
           (inw_p >= 0.025 && (std::abs(2.0 * fit_p.c) > std::abs(2.0 * fit_b.c) + 0.30 ||
                               fit_p.max_res_m > fit_b.max_res_m + 0.008)));
        const bool b_bad =
          (fit_b.max_res_m >= 0.025 || fit_b.rms_m >= 0.015 ||
           (inw_b >= 0.025 && (std::abs(2.0 * fit_b.c) > std::abs(2.0 * fit_p.c) + 0.30 ||
                               fit_b.max_res_m > fit_p.max_res_m + 0.008)));
        if (b_clean && p_bad && !b_bad) {
          tilt_toward_backbone = true;
        } else if (p_clean && b_bad && !p_bad) {
          tilt_toward_partner = true;
        }
      }
    }
    bool diverged = false;
    for (const auto & bp : backbone) {
      if (!diverged) {
        double best_d2 = 1e9;
        size_t best_j = 0;
        for (size_t j = 0; j < partner.size(); ++j) {
          const double dd = bp.d - partner[j].d;
          const double dy = bp.y - partner[j].y;
          const double d2 = dd * dd + dy * dy;
          if (d2 < best_d2) {
            best_d2 = d2;
            best_j = j;
          }
        }
        if (best_d2 <= 0.10 * 0.10) {
          double wb = 0.5;
          if (tilt_toward_backbone) {
            const double rp_inw = std::max(
              0.0,
              p_is_left ? (fit_b.eval(partner[best_j].d) - partner[best_j].y) :
                          (partner[best_j].y - fit_b.eval(partner[best_j].d)));
            const double rp_self = std::abs(partner[best_j].y - fit_p.eval(partner[best_j].d));
            const double sev = clamp_d(
              (std::max(rp_inw, std::max(rp_self, fit_p.rms_m)) - 0.010) / 0.035, 0.0, 1.0);
            wb = clamp_d(0.5 + 0.40 * sev, 0.5, 0.90);
          } else if (tilt_toward_partner) {
            const double rb_inw = std::max(
              0.0,
              b_is_left ? (fit_p.eval(bp.d) - bp.y) : (bp.y - fit_p.eval(bp.d)));
            const double rb_self = std::abs(bp.y - fit_b.eval(bp.d));
            const double sev = clamp_d(
              (std::max(rb_inw, std::max(rb_self, fit_b.rms_m)) - 0.010) / 0.035, 0.0, 1.0);
            const double wp = clamp_d(0.5 + 0.40 * sev, 0.5, 0.90);
            wb = 1.0 - wp;
          }
          raw_center.push_back(MetricPt{
            wb * bp.d + (1.0 - wb) * partner[best_j].d,
            wb * bp.y + (1.0 - wb) * partner[best_j].y,
            0.0});
        } else {
          diverged = true;
          raw_center.push_back(bp);
        }
      } else {
        raw_center.push_back(bp);
      }
    }
  } else if (from_left.size() >= 2U) {
    raw_center = from_left;
    prev_backbone_side_ = -1;
  } else if (from_right.size() >= 2U) {
    raw_center = from_right;
    prev_backbone_side_ = +1;
  } else {
    prev_backbone_side_ = 0;
  }

  // Wide-throat near-bumper anchor: when neither track border appears near the bumper
  // (raw_center is missing or starts past d > 0.24 m), prepend image-center midpoints
  // from open rows so lookahead Ld stays smoothly anchored down the approach lane.
  if ((branch_bias == 0 && !force_right_t_turn && !raw_center.empty() && raw_center.front().d > 0.24) ||
    raw_center.size() < 2U)
  {
    const double d_ceil = raw_center.empty() ? cfg_.max_d_m : (raw_center.front().d - 0.03);
    std::vector<MetricPt> near_anchor;
    near_anchor.reserve(rows.size());
    for (const auto & row : rows) {
      if (!raw_center.empty() && (row.left_valid || row.right_valid)) {
        continue;
      }
      const double u_mid = 0.5 * static_cast<double>(row.u_l + row.u_r);
      double dm = 0.0, ym = 0.0;
      if (projector.pixel_to_ground(u_mid, static_cast<double>(row.v), dm, ym) &&
        dm >= cfg_.min_d_m && dm < d_ceil && std::abs(ym) <= 0.45)
      {
        near_anchor.push_back(MetricPt{dm, ym, 0.0});
      }
    }
    if (!near_anchor.empty()) {
      near_anchor.insert(near_anchor.end(), raw_center.begin(), raw_center.end());
      raw_center.swap(near_anchor);
    }
  }

  std::vector<MetricPt> center_sm = resample_and_smooth_polyline(raw_center, 0.025, 4);
  if (center_sm.size() < 2U) {
    return res;
  }

  if (cfg_.enable_edge_geo_straightener && center_sm.size() >= 8U &&
    branch_bias == 0 && !force_right_t_turn)
  {
    const QuadPolyFit cfit = fit_huber_quadratic(center_sm, 0.015, 3);
    if (cfit.valid && std::abs(2.0 * cfit.c) < 1.15 &&
      (cfit.max_res_m >= 0.025 || cfit.rms_m >= 0.014))
    {
      for (auto & cp : center_sm) {
        const double y_fit = cfit.eval(cp.d);
        const double r_i = std::abs(cp.y - y_fit);
        if (r_i > 0.018) {
          const double alpha = clamp_d((r_i - 0.018) / 0.040, 0.0, 0.72);
          cp.y = (1.0 - alpha) * cp.y + alpha * y_fit;
        }
      }
    }
  }

  res.valid = true;
  const double wall_shrink = 0.5 * cfg_.car_width_m + cfg_.border_margin_m;
  res.centerline.reserve(center_sm.size());

  for (size_t i = 0; i < center_sm.size(); ++i) {
    const auto & cp = center_sm[i];
    EdgeCenterPoint ecp{};
    ecp.s_m = cp.s;
    ecp.d_m = cp.d;
    ecp.y_m = cp.y;
    const size_t i0 = (i > 2U) ? (i - 2U) : 0U;
    const size_t i1 = std::min(center_sm.size() - 1U, i + 2U);
    const double cd = std::max(1e-4, center_sm[i1].d - center_sm[i0].d);
    const double cy = center_sm[i1].y - center_sm[i0].y;
    const double half_w_lat = half_w * clamp_d(std::hypot(1.0, cy / cd), 1.0, 1.40);
    double yl = cp.y + half_w_lat;
    double yr = cp.y - half_w_lat;
    double q_yl = 0.0, q_yr = 0.0;
    if (interp_y_at_d(left_sm, cp.d, q_yl)) {
      yl = q_yl;
    }
    if (interp_y_at_d(right_sm, cp.d, q_yr)) {
      yr = q_yr;
    }
    if (yl < yr + 0.16) {
      yl = cp.y + half_w_lat;
      yr = cp.y - half_w_lat;
    }
    ecp.y_raw_left = yl;
    ecp.y_raw_right = yr;
    ecp.y_safe_left = yl - wall_shrink;
    ecp.y_safe_right = yr + wall_shrink;
    if (ecp.y_safe_right > ecp.y_safe_left) {
      const double mid = 0.5 * (yl + yr);
      ecp.y_safe_left = mid;
      ecp.y_safe_right = mid;
    }
    res.centerline.push_back(ecp);
  }

  // 5) Measure forward straight sight distance along y = 0 & branch openings
  double straight_len = 0.0;
  for (double d = 0.06; d <= cfg_.max_d_m; d += 0.02) {
    double u = 0.0, v = 0.0;
    if (!projector.ground_to_pixel(d, 0.0, u, v)) {
      break;
    }
    const int ui = static_cast<int>(std::round(u));
    const int vi = static_cast<int>(std::round(v));
    if (!res.is_pixel_on_road(ui, vi, 2)) {
      break;
    }
    straight_len = d;
  }
  res.straight_free_len_m = straight_len;

  int left_open_cnt = 0;
  int right_open_cnt = 0;
  for (double d = 0.28; d <= 0.72; d += 0.04) {
    for (double y = 0.24; y <= 0.44; y += 0.04) {
      double u = 0.0, v = 0.0;
      if (projector.ground_to_pixel(d, y, u, v) &&
        res.is_pixel_on_road(static_cast<int>(std::round(u)), static_cast<int>(std::round(v))))
      {
        left_open_cnt++;
      }
      if (projector.ground_to_pixel(d, -y, u, v) &&
        res.is_pixel_on_road(static_cast<int>(std::round(u)), static_cast<int>(std::round(v))))
      {
        right_open_cnt++;
      }
    }
  }
  res.left_branch_open = (left_open_cnt >= 6);
  res.right_branch_open = (right_open_cnt >= 6);
  res.t_junction_right_open = (straight_len < 0.72) && (right_open_cnt >= 5);

  // 5b) Dual-zone clean road curvature BEFORE obstacle bypass (decouples road bends from cones!)
  {
    double full_k = 0.0, full_r = 99.0, lat_e = 0.0, head_e = 0.0;
    fit_2d_circle_kappa(res.centerline, full_k, full_r, lat_e, head_e);
    res.lat_err_m = lat_e;
    res.heading_err_rad = head_e;

    double raw_kn = full_k, chord_n = 0.0;
    double raw_kf = full_k, chord_f = 0.0;
    const bool ok_n = fit_segment_kappa(res.centerline, 0.04, 0.40, false, raw_kn, chord_n);
    const bool ok_f = fit_segment_kappa(res.centerline, 0.30, 0.90, true, raw_kf, chord_f);

    if (!has_prev_kappa_) {
      prev_kappa_near_ema_ = ok_n ? raw_kn : clamp_d(full_k, -2.8, 2.8);
      prev_kappa_far_ema_ = ok_f ? raw_kf : prev_kappa_near_ema_;
      has_prev_kappa_ = true;
    } else {
      if (ok_n && chord_n >= 0.14) {
        const double alpha_n = 0.40 * clamp_d(chord_n / 0.25, 0.15, 1.0);
        prev_kappa_near_ema_ = alpha_n * raw_kn + (1.0 - alpha_n) * prev_kappa_near_ema_;
      }
      if (ok_f && chord_f >= 0.14) {
        const double alpha_f = 0.35 * clamp_d(chord_f / 0.25, 0.15, 1.0);
        prev_kappa_far_ema_ = alpha_f * raw_kf + (1.0 - alpha_f) * prev_kappa_far_ema_;
      } else if (!ok_f && ok_n && chord_n >= 0.14) {
        prev_kappa_far_ema_ = 0.25 * prev_kappa_near_ema_ + 0.75 * prev_kappa_far_ema_;
      }
    }
    res.kappa_near = ok_n ? prev_kappa_near_ema_ : (ok_f ? prev_kappa_far_ema_ : clamp_d(full_k, -2.8, 2.8));
    res.kappa_far = ok_f ? prev_kappa_far_ema_ : res.kappa_near;
    const double dom_k = (std::abs(res.kappa_far) > std::abs(res.kappa_near)) ?
      res.kappa_far : res.kappa_near;
    prev_kappa_ema_ = dom_k;
    res.kappa_road = dom_k;
    res.radius_m = (std::abs(res.kappa_road) > 1e-3) ? (1.0 / std::abs(res.kappa_road)) : 99.0;
    res.clean_straight =
      (res.straight_free_len_m >= 0.68) &&
      (std::abs(res.kappa_road) < 0.35) &&
      (std::abs(res.lat_err_m) < 0.08);
  }

  // 5c) Global concentric curve outward expansion (before obstacle bypass & after clean curvature fit)
  if (cfg_.enable_concentric_curve_mode &&
    cfg_.curve_expand_gain > 1e-6 && cfg_.curve_expand_max_m > 1e-6 &&
    res.valid && res.centerline.size() >= 2U)
  {
    const bool opp_inflection =
      (res.kappa_near * res.kappa_far < -0.25) &&
      (std::max(std::abs(res.kappa_near), std::abs(res.kappa_far)) >= 0.70);
    const double infl_scale = opp_inflection ? 0.35 : 1.0;
    for (auto & cp : res.centerline) {
      const double w_far = clamp_d((cp.d_m - 0.25) / 0.30, 0.0, 1.0);
      const double k_local = (1.0 - w_far) * res.kappa_near + w_far * res.kappa_far;
      const double mag = infl_scale * clamp_d(
        cfg_.curve_expand_gain * std::max(0.0, std::abs(k_local) - 0.45),
        0.0, cfg_.curve_expand_max_m);
      if (mag > 1e-5) {
        const double out_sign = (k_local > 0.0) ? -1.0 : +1.0;
        cp.y_m = clamp_d(cp.y_m + out_sign * mag, cp.y_safe_right, cp.y_safe_left);
      }
    }
    std::vector<double> tmp_y(res.centerline.size(), 0.0);
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t i = 0; i < res.centerline.size(); ++i) {
        tmp_y[i] = res.centerline[i].y_m;
      }
      for (size_t i = 1; i + 1 < res.centerline.size(); ++i) {
        const double sm = 0.25 * tmp_y[i - 1U] + 0.50 * tmp_y[i] + 0.25 * tmp_y[i + 1U];
        res.centerline[i].y_m = clamp_d(
          sm, res.centerline[i].y_safe_right, res.centerline[i].y_safe_left);
      }
    }
  }

  // 6) Black+Yellow finish-line check & white-gap truncation (prevents left/right drift past FINISH)
  if (yellow_cue.detected && yellow_cue.bbox.w > 0 && yellow_cue.bbox.h > 0) {
    evaluate_and_truncate_dead_end_yellow(
      bgr_data, img_w, img_h, stride_bytes, yellow_cue, projector, res);
  }

  // 7) Obstacle midpoint bypass OR populate clean slices/pixels for deferred obstacle call
  if (finalize_obstacles) {
    apply_red_obstacles(red_obstacles, projector, dt_sec, res);
  } else {
    res.center_px.clear();
    res.center_px.reserve(res.centerline.size());
    for (const auto & cp : res.centerline) {
      double u = 0.0, v = 0.0;
      if (projector.ground_to_pixel(cp.d_m, cp.y_m, u, v)) {
        const int ui = static_cast<int>(std::round(u));
        const int vi = static_cast<int>(std::round(v));
        if (ui >= 0 && ui < res.img_w && vi >= 0 && vi < res.img_h) {
          res.center_px.push_back(EdgeImgPoint{ui, vi});
        }
      }
    }
    build_corridor_slices_from_centerline(res.centerline, cfg_.max_d_m, res.corridor_slices);
  }
  return res;
}

void EdgeLaneTracker::evaluate_and_truncate_dead_end_yellow(
  const uint8_t * bgr_data,
  int img_w,
  int img_h,
  int stride_bytes,
  const EdgeYellowCue & yellow_cue,
  const GroundProjector & projector,
  EdgeLaneResult & io_result) const
{
  if (!yellow_cue.detected || yellow_cue.bbox.w <= 0 || yellow_cue.bbox.h <= 0) {
    return;
  }
  const double d_yel_pre = yellow_cue.d_bumper_m;
  if (d_yel_pre > 0.46) {
    io_result.edge_dead_end_ahead = false;
    return;
  }
  const bool road_continues_far =
    (d_yel_pre > 0.02) && (io_result.road_max_d_m > d_yel_pre + 0.28);
  int wing_road_cnt = 0;
  if (d_yel_pre > 0.02) {
    constexpr int kWingDSteps = 8;
    constexpr int kWingYSteps = 6;
    for (int id = 0; id < kWingDSteps; ++id) {
      const double dd = (d_yel_pre + 0.10) +
        (0.32 * static_cast<double>(id)) / static_cast<double>(kWingDSteps - 1);
      for (double sign : {-1.0, +1.0}) {
        for (int iy = 0; iy < kWingYSteps; ++iy) {
          const double yy = sign * (0.22 +
            (0.24 * static_cast<double>(iy)) / static_cast<double>(kWingYSteps - 1));
          double u = 0.0, v = 0.0;
          if (!projector.ground_to_pixel(dd, yy, u, v)) {
            continue;
          }
          const int ui = static_cast<int>(std::round(u));
          const int vi = static_cast<int>(std::round(v));
          if (io_result.is_pixel_on_road(ui, vi, 0)) {
            wing_road_cnt++;
          }
        }
      }
    }
  }
  if (road_continues_far || wing_road_cnt >= 6) {
    io_result.edge_dead_end_ahead = false;
    return;
  }
  if (bgr_data != nullptr && img_w > 0 && img_h > 0 && stride_bytes >= img_w * 3) {
    auto row_ptr = [&](int y) -> const uint8_t * {
      return bgr_data + static_cast<size_t>(y) * static_cast<size_t>(stride_bytes);
    };
    const int y_ref = std::max(60, io_result.y_road_ref);
    const int d_thresh = std::max(25, io_result.dark_luma_thresh);
    auto is_finish_wall_px = [&](int b, int g, int r, int lum) -> bool {
      const bool blue = is_blue_px(b, g, r, std::max(14, cfg_.blue_margin - 6));
      const bool dark = (lum < d_thresh);
      const bool shadowed_blue =
        (lum < static_cast<int>(0.72 * static_cast<double>(y_ref))) && (b >= r + 6);
      return blue || dark || shadowed_blue;
    };

    const double d_yel = yellow_cue.d_bumper_m;
    int metric_wall = 0;
    int metric_tot = 0;
    int wall_rows = 0;
    if (d_yel > 0.02) {
      constexpr int kDepthSteps = 16;
      constexpr int kLatSteps = 19;
      for (int id = 0; id < kDepthSteps; ++id) {
        const double dd = (d_yel + 0.06) +
          (0.36 * static_cast<double>(id)) / static_cast<double>(kDepthSteps - 1);
        int row_wall = 0;
        int row_tot = 0;
        for (int iy = 0; iy < kLatSteps; ++iy) {
          const double yy = -0.18 +
            (0.36 * static_cast<double>(iy)) / static_cast<double>(kLatSteps - 1);
          double u = 0.0, v = 0.0;
          if (!projector.ground_to_pixel(dd, yy, u, v)) {
            continue;
          }
          const int ui = static_cast<int>(std::round(u));
          const int vi = static_cast<int>(std::round(v));
          if (ui < 0 || ui >= img_w || vi < 0 || vi >= img_h) {
            continue;
          }
          const uint8_t * px = row_ptr(vi) + static_cast<size_t>(ui) * 3U;
          const int lum = bgr_luma(px);
          row_tot++;
          metric_tot++;
          if (is_finish_wall_px(px[0], px[1], px[2], lum)) {
            row_wall++;
            metric_wall++;
          }
        }
        if (row_tot > 0 && row_wall * 100 >= row_tot * 55) {
          wall_rows++;
        }
      }
    }

    if (metric_tot >= 40) {
      const double ratio =
        static_cast<double>(metric_wall) / static_cast<double>(metric_tot);
      io_result.black_yellow_ratio = ratio;
      io_result.edge_dead_end_ahead =
        io_result.edge_dead_end_ahead || (ratio >= 0.38) || (wall_rows >= 4 && ratio >= 0.28);
    } else {
      const int strip_bot = clamp_i(yellow_cue.bbox.y - 3, 0, img_h);
      const int strip_top = clamp_i(strip_bot - 56, 0, strip_bot);
      const int pad_x = yellow_cue.bbox.w / 10;
      const int strip_x0 = clamp_i(yellow_cue.bbox.x + pad_x, 0, img_w - 1);
      const int strip_x1 = clamp_i(yellow_cue.bbox.x + yellow_cue.bbox.w - pad_x, strip_x0 + 1, img_w);

      int wall_cnt = 0;
      int total_px = 0;
      for (int y = strip_top; y < strip_bot; ++y) {
        const uint8_t * rptr = row_ptr(y);
        for (int x = strip_x0; x < strip_x1; ++x) {
          total_px++;
          const uint8_t * px = rptr + static_cast<size_t>(x) * 3U;
          const int lum = bgr_luma(px);
          if (is_finish_wall_px(px[0], px[1], px[2], lum)) {
            wall_cnt++;
          }
        }
      }
      const double ratio = (total_px > 0) ?
        (static_cast<double>(wall_cnt) / static_cast<double>(total_px)) : 0.0;
      io_result.black_yellow_ratio = std::max(io_result.black_yellow_ratio, ratio);
      io_result.edge_dead_end_ahead = io_result.edge_dead_end_ahead || (ratio >= 0.40);
    }
  }

  const double d_yel = yellow_cue.d_bumper_m;
  const bool truncated_after_yellow =
    (d_yel > 0.02) && (io_result.road_max_d_m <= d_yel + 0.24);
  io_result.edge_dead_end_ahead =
    io_result.edge_dead_end_ahead || (truncated_after_yellow && io_result.black_yellow_ratio >= 0.22);

  // Truncate & straighten any white-gap bend between yellow line and finish black border
  if (io_result.edge_dead_end_ahead && d_yel > 0.04 && io_result.centerline.size() >= 3U &&
    std::abs(io_result.heading_err_rad) < 0.26 && std::abs(io_result.kappa_near) < 0.70)
  {
    const double d_anchor_cap = std::max(0.18, d_yel - 0.08);
    size_t anchor_end = 0;
    for (size_t i = 0; i < io_result.centerline.size(); ++i) {
      if (io_result.centerline[i].d_m <= d_anchor_cap) {
        anchor_end = i;
      }
    }
    const auto & p0 = io_result.centerline.front();
    const auto & p_ref = io_result.centerline[anchor_end];
    double slope = 0.0;
    if (anchor_end >= 1U && (p_ref.d_m - p0.d_m) > 0.06) {
      slope = clamp_d((p_ref.y_m - p0.y_m) / (p_ref.d_m - p0.d_m), -0.35, 0.35);
    }
    std::vector<EdgeCenterPoint> truncated;
    truncated.reserve(io_result.centerline.size());
    for (auto cp : io_result.centerline) {
      if (cp.d_m > d_yel + 0.04 && truncated.size() >= 3U) {
        break;
      }
      if (cp.d_m > d_yel - 0.06) {
        const double y_proj = clamp_d(
          p_ref.y_m + slope * (cp.d_m - p_ref.d_m),
          cp.y_safe_right, cp.y_safe_left);
        cp.y_m = y_proj;
      }
      truncated.push_back(cp);
    }
    if (truncated.size() >= 3U) {
      io_result.centerline.swap(truncated);
      io_result.center_px.clear();
      io_result.center_px.reserve(io_result.centerline.size());
      for (const auto & cp : io_result.centerline) {
        double u = 0.0, v = 0.0;
        if (projector.ground_to_pixel(cp.d_m, cp.y_m, u, v)) {
          const int ui = static_cast<int>(std::round(u));
          const int vi = static_cast<int>(std::round(v));
          if (ui >= 0 && ui < io_result.img_w && vi >= 0 && vi < io_result.img_h) {
            io_result.center_px.push_back(EdgeImgPoint{ui, vi});
          }
        }
      }
      build_corridor_slices_from_centerline(
        io_result.centerline, cfg_.max_d_m, io_result.corridor_slices);
    }
  }
}

void EdgeLaneTracker::apply_red_obstacles(
  const std::vector<EdgeObstacleBox> & red_obstacles,
  const GroundProjector & projector,
  double dt_sec,
  EdgeLaneResult & io_result)
{
  io_result.has_active_cone = false;
  io_result.has_active_no_entry = false;
  io_result.nearest_obs_d_min_m = 99.0;
  io_result.nearest_obs_d_max_m = 99.0;
  if (!io_result.valid || io_result.centerline.empty()) {
    return;
  }

  const double r_car = 0.5 * cfg_.car_width_m;
  const double L_r = std::max(0.05, cfg_.rear_axle_to_bumper_m);
  const size_t n = io_result.centerline.size();

  double base_kappa = io_result.kappa_road;
  if (std::abs(base_kappa) < 1e-6 && std::abs(io_result.kappa_near) < 1e-6 &&
    std::abs(io_result.kappa_far) < 1e-6)
  {
    double base_rad = 99.0;
    double base_lat = 0.0;
    double base_head = 0.0;
    fit_2d_circle_kappa(io_result.centerline, base_kappa, base_rad, base_lat, base_head);
    io_result.kappa_near = clamp_d(base_kappa, -2.8, 2.8);
    io_result.kappa_far = io_result.kappa_near;
    io_result.kappa_road = io_result.kappa_near;
    io_result.radius_m = base_rad;
    io_result.heading_err_rad = base_head;
  }

  // Filter obstacles to those physically overlapping the active lane corridor
  std::vector<EdgeObstacleBox> sorted = red_obstacles;
  std::sort(
    sorted.begin(), sorted.end(),
    [](const EdgeObstacleBox & a, const EdgeObstacleBox & b) { return a.d_min < b.d_min; });

  bool updated_primary = false;
  double max_abs_shift_applied = 0.0;
  double prev_obs_d_max = -1e9;
  std::vector<double> lateral_shift(n, 0.0);

  for (const auto & obs : sorted) {
    const double d_max_keep_floor = obs.is_no_entry ? -(L_r + 0.06) : -0.18;
    if (obs.d_max < d_max_keep_floor || obs.d_min > 0.85) {
      continue;
    }
    const double d_mid = 0.5 * (obs.d_min + obs.d_max);
    int ref_idx = -1;
    double best_dd = 1e9;
    for (size_t i = 0; i < n; ++i) {
      const double dd = std::abs(io_result.centerline[i].d_m - d_mid);
      if (dd < best_dd) {
        best_dd = dd;
        ref_idx = static_cast<int>(i);
      }
    }
    if (ref_idx < 0 || d_mid > io_result.centerline.back().d_m + 0.10) {
      continue;
    }
    const auto & ref = io_result.centerline[static_cast<size_t>(ref_idx)];
    // Defeat circular cone self-occlusion ONLY when both edges were tracked and an interior
    // obstacle narrowed the crawled lane corridor below 0.36m (never expand single-side curves!).
    const bool both_edges_tracked =
      !io_result.left_metric.empty() && !io_result.right_metric.empty();
    const double raw_span = ref.y_raw_left - ref.y_raw_right;
    double eff_y_left = ref.y_raw_left;
    double eff_y_right = ref.y_raw_right;
    const double nom_w_ref = std::max(0.38, cfg_.nominal_lane_width_m);
    if (both_edges_tracked && raw_span < 0.36) {
      eff_y_left = std::min(ref.y_m + 0.34, std::max(ref.y_raw_left, ref.y_raw_right + nom_w_ref));
      eff_y_right = std::max(ref.y_m - 0.34, std::min(ref.y_raw_right, ref.y_raw_left - nom_w_ref));
    }
    if (base_kappa < -0.55) {
      eff_y_right = std::min(eff_y_right, eff_y_left - nom_w_ref);
    } else if (base_kappa > 0.55) {
      eff_y_left = std::max(eff_y_left, eff_y_right + nom_w_ref);
    }
    // Require genuine intrusion inside the white lane corridor (reject border cones outside track)
    if (obs.y_max <= eff_y_right + cfg_.cone_min_intrusion_m ||
      obs.y_min >= eff_y_left - cfg_.cone_min_intrusion_m)
    {
      continue;
    }

    // Trajectory-gated dynamic curve cone filter with Ackermann front-corner swept clearance:
    // if expanded trajectory clears a regular cone with >= ignore_thresh after accounting for
    // outer-corner sweep (0.45 * L_r^2 * |k|), ignore it cleanly without distorting curve arc/ff/Ld.
    const bool in_curve_obs = (std::abs(base_kappa) >= 0.50);
    const double obs_mid_y = 0.5 * (obs.y_min + obs.y_max);
    const bool obs_on_outside = in_curve_obs && ((obs_mid_y - ref.y_m) * base_kappa < 0.0);
    const double sweep_extra = obs_on_outside ?
      clamp_d(0.15 * L_r * L_r * std::abs(base_kappa), 0.0, 0.010) : 0.0;
    if (cfg_.enable_concentric_curve_mode && !obs.is_no_entry) {
      const double clr_pass_left = (ref.y_m - r_car) - obs.y_max;
      const double clr_pass_right = obs.y_min - (ref.y_m + r_car);
      const double traj_clr = std::max(clr_pass_left, clr_pass_right) - sweep_extra;
      const double ignore_thresh = in_curve_obs ?
        cfg_.curve_cone_ignore_margin_m :
        std::max(cfg_.curve_cone_ignore_margin_m, 0.025);
      if (traj_clr >= ignore_thresh) {
        continue;
      }
    }
    if (obs.is_no_entry) {
      io_result.has_active_no_entry = true;
    } else {
      io_result.has_active_cone = true;
    }
    if (obs.d_min < io_result.nearest_obs_d_min_m) {
      io_result.nearest_obs_d_min_m = obs.d_min;
      io_result.nearest_obs_d_max_m = obs.d_max;
    }

    const double gap_l = eff_y_left - obs.y_max;
    const double gap_r = obs.y_min - eff_y_right;
    double score_l = gap_l;
    double score_r = gap_r;
    if (cfg_.enable_curve_cone_inner_guard && !obs.is_no_entry && std::abs(base_kappa) >= 0.70) {
      // On active bends, prefer the inside-curve corridor even if the outer wall opens at a curve exit.
      if (base_kappa < -0.55 && gap_r >= cfg_.car_width_m + 0.010) {
        score_r += cfg_.cone_curve_inside_bias_m;
      } else if (base_kappa > 0.55 && gap_l >= cfg_.car_width_m + 0.010) {
        score_l += cfg_.cone_curve_inside_bias_m;
      }
    } else if (!io_result.left_metric.empty() && io_result.right_metric.empty()) {
      score_r += cfg_.cone_curve_inside_bias_m;
    } else if (!io_result.right_metric.empty() && io_result.left_metric.empty()) {
      score_l += cfg_.cone_curve_inside_bias_m;
    } else if (base_kappa < -0.55 && gap_r >= cfg_.car_width_m + 0.015) {
      score_r += cfg_.cone_curve_inside_bias_m;
    } else if (base_kappa > 0.55 && gap_l >= cfg_.car_width_m + 0.015) {
      score_l += cfg_.cone_curve_inside_bias_m;
    }
    if (!updated_primary && prev_obs_pass_side_ != 0 && prev_obs_miss_frames_ <= 12 &&
      std::abs(obs.d_min - prev_obs_d_) < 0.28 &&
      std::abs(0.5 * (obs.y_min + obs.y_max) - prev_obs_y_) < 0.24)
    {
      if (prev_obs_pass_side_ > 0) {
        score_l += 0.10;
      } else {
        score_r += 0.10;
      }
    }
    const int pass_side = (obs.forced_pass_side != 0) ?
      ((obs.forced_pass_side > 0) ? +1 : -1) :
      ((score_l >= score_r) ? +1 : -1);

    if (!updated_primary) {
      prev_obs_pass_side_ = pass_side;
      prev_obs_d_ = obs.d_min;
      prev_obs_y_ = 0.5 * (obs.y_min + obs.y_max);
      prev_obs_miss_frames_ = 0;
      updated_primary = true;
    }

    const bool curve_inner_guard = cfg_.enable_curve_cone_inner_guard && !obs.is_no_entry &&
      (std::abs(base_kappa) >= 0.70) && (base_kappa * static_cast<double>(pass_side) > 0.0);
    // Preserve full configured cone_margin_m so tight (+120mm) outer curve cones keep safe nose clearance
    const double margin = obs.is_no_entry ? cfg_.no_entry_margin_m : cfg_.cone_margin_m;
    const double min_clr = r_car + margin;
    const double wall_clr_bypass = r_car + std::max(cfg_.border_margin_m, cfg_.cone_bypass_wall_margin_m);
    const double avail_gap_lr = eff_y_left - eff_y_right;
    const double obs_span_y = obs.y_max - obs.y_min;
    const double bypass_slack = std::max(0.0, avail_gap_lr - obs_span_y - min_clr - wall_clr_bypass);
    const double raw_offtrack = curve_inner_guard ?
      clamp_d(0.35 * L_r * L_r * std::abs(base_kappa), 0.0, 0.030) : 0.0;
    const double inner_offtrack = std::min(raw_offtrack, 0.70 * bypass_slack);
    const double wall_clr_l = wall_clr_bypass + ((curve_inner_guard && pass_side > 0) ? inner_offtrack : 0.0);
    const double wall_clr_r = wall_clr_bypass + ((curve_inner_guard && pass_side < 0) ? inner_offtrack : 0.0);

    // Frenet relative bypass shift computed strictly at the obstacle's own longitudinal slice `ref`
    // so far curve geometry is NEVER mixed with near slices (kills outer-wall counter-steer!)
    const double nom_w = std::max(0.38, cfg_.nominal_lane_width_m);
    const double ref_l_bound = std::max(ref.y_safe_left, eff_y_left - 0.05);
    const double ref_r_bound = std::min(ref.y_safe_right, eff_y_right + 0.05);
    double ref_safe_l = std::max(
      ref_r_bound, std::min(ref_l_bound, eff_y_left - wall_clr_l));
    double ref_safe_r = std::min(
      ref_l_bound, std::max(ref_r_bound, eff_y_right + wall_clr_r));
    if (ref_safe_r > ref_safe_l) {
      const double mid_s = 0.5 * (ref_safe_l + ref_safe_r);
      ref_safe_l = mid_s;
      ref_safe_r = mid_s;
    }

    double y_target_ref = ref.y_m;
    if (obs.is_no_entry) {
      if (pass_side > 0) {
        const double y_mid_gap = 0.5 * (obs.y_max + eff_y_left);
        const double y_req = obs.y_max + min_clr;
        const double y_pref = (y_mid_gap >= obs.y_max + r_car + 0.015) ? y_mid_gap : y_req;
        y_target_ref = clamp_d(y_pref, ref_safe_r, ref_safe_l);
      } else {
        const double y_mid_gap = 0.5 * (eff_y_right + obs.y_min);
        const double y_req = obs.y_min - min_clr;
        const double y_pref = (y_mid_gap <= obs.y_min - r_car - 0.015) ? y_mid_gap : y_req;
        y_target_ref = clamp_d(y_pref, ref_safe_r, ref_safe_l);
      }
    } else if (cfg_.enable_concentric_curve_mode) {
      // Minimal grazing offset on curve cones (prevents shoving across lane into opposite tape)
      const double req_margin = in_curve_obs ?
        std::min(cfg_.cone_margin_m, std::max(0.022, cfg_.curve_cone_ignore_margin_m + 0.006)) :
        cfg_.cone_margin_m;
      if (pass_side > 0) {
        const double y_req = obs.y_max + r_car + req_margin;
        y_target_ref = clamp_d(std::max(ref.y_m, y_req), ref_safe_r, ref_safe_l);
      } else {
        const double y_req = obs.y_min - r_car - req_margin;
        y_target_ref = clamp_d(std::min(ref.y_m, y_req), ref_safe_r, ref_safe_l);
      }
    } else {
      // Smooth balanced deflection for regular cones: keep early 0.42m lead-in without shoving
      // all the way to y_mid_gap into the opposite black tape.
      if (pass_side > 0) {
        const double y_mid_gap = 0.5 * (obs.y_max + eff_y_left);
        const double y_req = obs.y_max + min_clr;
        double y_pref = y_req;
        if (!curve_inner_guard) {
          if (y_mid_gap > y_req) {
            y_pref = 0.70 * y_req + 0.30 * y_mid_gap;
          } else if (y_mid_gap >= obs.y_max + r_car + 0.015) {
            y_pref = y_mid_gap;
          }
        }
        y_target_ref = clamp_d(std::max(ref.y_m, y_pref), ref_safe_r, ref_safe_l);
      } else {
        const double y_mid_gap = 0.5 * (eff_y_right + obs.y_min);
        const double y_req = obs.y_min - min_clr;
        double y_pref = y_req;
        if (!curve_inner_guard) {
          if (y_mid_gap < y_req) {
            y_pref = 0.70 * y_req + 0.30 * y_mid_gap;
          } else if (y_mid_gap <= obs.y_min - r_car - 0.015) {
            y_pref = y_mid_gap;
          }
        }
        y_target_ref = clamp_d(std::min(ref.y_m, y_pref), ref_safe_r, ref_safe_l);
      }
    }
    const double shift_ref = y_target_ref - ref.y_m;
    const double obs_rel_edge = (pass_side > 0) ? (obs.y_max - ref.y_m) : (obs.y_min - ref.y_m);

    const bool outer_bend_far =
      (obs.d_min > 0.45) &&
      ((base_kappa < -0.55 && pass_side > 0) || (base_kappa > 0.55 && pass_side < 0));
    double eff_lead_in = outer_bend_far ?
      std::min(cfg_.cone_bypass_lead_in_m, 0.22) : cfg_.cone_bypass_lead_in_m;
    if (obs.is_no_entry) {
      eff_lead_in = std::max(eff_lead_in, 0.54);
    } else if (cfg_.enable_concentric_curve_mode) {
      eff_lead_in = std::min(eff_lead_in, in_curve_obs ? 0.36 : 0.38);
    }
    if (curve_inner_guard) {
      eff_lead_in = std::max(eff_lead_in, 0.28);
    }
    const double d_in_start = std::max(obs.d_min - eff_lead_in, prev_obs_d_max + 0.08);
    const double d_hold_start = obs.d_min - (obs.is_no_entry ? 0.12 : 0.04);
    double eff_hold_after = obs.is_no_entry ?
      std::max(cfg_.cone_bypass_hold_after_m, L_r + 0.24) :
      (curve_inner_guard ? std::min(cfg_.cone_bypass_hold_after_m, 0.16) : cfg_.cone_bypass_hold_after_m);
    double d_hold_end = obs.d_max + eff_hold_after;
    if (obs.is_no_entry) {
      d_hold_end = std::max(d_hold_end, 0.28);
    }
    const double d_out_end = d_hold_end + 0.14;

    for (size_t i = 0; i < n; ++i) {
      auto & cp = io_result.centerline[i];
      if (cp.d_m < d_in_start || cp.d_m > d_out_end) {
        continue;
      }
      double w_env = 1.0;
      if (cp.d_m < d_hold_start) {
        const double t = clamp_d((cp.d_m - d_in_start) / std::max(0.05, d_hold_start - d_in_start), 0.0, 1.0);
        w_env = 0.5 * (1.0 - std::cos(kPi * t));
      } else if (cp.d_m > d_hold_end) {
        const double t = clamp_d((d_out_end - cp.d_m) / std::max(0.05, d_out_end - d_hold_end), 0.0, 1.0);
        w_env = 0.5 * (1.0 - std::cos(kPi * t));
      }

      double cp_eff_l = cp.y_raw_left;
      double cp_eff_r = cp.y_raw_right;
      if (both_edges_tracked && (cp_eff_l - cp_eff_r) < 0.36) {
        cp_eff_l = std::min(cp.y_m + 0.34, std::max(cp.y_raw_left, cp.y_raw_right + nom_w));
        cp_eff_r = std::max(cp.y_m - 0.34, std::min(cp.y_raw_right, cp.y_raw_left - nom_w));
      }
      const double eff_nom_w = curve_inner_guard ? std::min(nom_w, 0.426) : nom_w;
      if (base_kappa < -0.55) {
        cp_eff_r = std::min(cp_eff_r, cp_eff_l - eff_nom_w);
      } else if (base_kappa > 0.55) {
        cp_eff_l = std::max(cp_eff_l, cp_eff_r + eff_nom_w);
      }
      const double cp_l_bound = std::max(cp.y_safe_left, cp_eff_l - 0.05);
      const double cp_r_bound = std::min(cp.y_safe_right, cp_eff_r + 0.05);
      double bypass_safe_l = std::max(
        cp_r_bound, std::min(cp_l_bound, cp_eff_l - wall_clr_l));
      double bypass_safe_r = std::min(
        cp_l_bound, std::max(cp_r_bound, cp_eff_r + wall_clr_r));
      if (bypass_safe_r > bypass_safe_l) {
        const double mid_s = 0.5 * (bypass_safe_l + bypass_safe_r);
        bypass_safe_l = mid_s;
        bypass_safe_r = mid_s;
      }
      if ((cp_eff_l - cp_eff_r) > (cp.y_raw_left - cp.y_raw_right) + 0.02) {
        cp.y_safe_left = std::max(cp.y_safe_left, bypass_safe_l);
        cp.y_safe_right = std::min(cp.y_safe_right, bypass_safe_r);
      }

      const double cand_y = clamp_d(cp.y_m + w_env * shift_ref, bypass_safe_r, bypass_safe_l);
      const double hard_guard_end = obs.is_no_entry ?
        std::max(obs.d_max + 0.14, d_hold_end) : (obs.d_max + 0.14);
      if (cp.d_m >= obs.d_min - 0.10 && cp.d_m <= hard_guard_end) {
        if (pass_side > 0) {
          cp.y_safe_right = std::max(
            cp.y_safe_right, std::min(cp.y_safe_left, cp.y_m + obs_rel_edge + r_car + 0.01));
        } else {
          cp.y_safe_left = std::min(
            cp.y_safe_left, std::max(cp.y_safe_right, cp.y_m + obs_rel_edge - r_car - 0.01));
        }
      }

      const double shift = cand_y - cp.y_m;
      if (std::abs(shift) > std::abs(lateral_shift[i])) {
        lateral_shift[i] = shift;
      }
      if (std::abs(shift) > std::abs(max_abs_shift_applied)) {
        max_abs_shift_applied = shift;
      }
    }
    prev_obs_d_max = std::max(prev_obs_d_max, obs.d_max);
  }

  // Gentle return-rate decay when obstacle just slid below bumper FOV (protects rear wheels
  // naturally without any BEV grid memory!)
  const double safe_dt = clamp_d(dt_sec, 0.01, 0.15);
  if (updated_primary) {
    prev_obs_peak_shift_ = max_abs_shift_applied;
  } else {
    prev_obs_miss_frames_ = std::min(100, prev_obs_miss_frames_ + 1);
    if (prev_obs_miss_frames_ > 14) {
      prev_obs_pass_side_ = 0;
    }
    const double max_step = cfg_.cone_bypass_decay_rate_mps * safe_dt;
    if (prev_obs_peak_shift_ > max_step) {
      prev_obs_peak_shift_ -= max_step;
    } else if (prev_obs_peak_shift_ < -max_step) {
      prev_obs_peak_shift_ += max_step;
    } else {
      prev_obs_peak_shift_ = 0.0;
    }
    if (std::abs(prev_obs_peak_shift_) > 0.004) {
      for (size_t i = 0; i < n; ++i) {
        const double d = io_result.centerline[i].d_m;
        if (d <= 0.35) {
          const double w = clamp_d(1.0 - (d / 0.35), 0.0, 1.0);
          lateral_shift[i] = w * prev_obs_peak_shift_;
        }
      }
    }
  }

  for (size_t i = 0; i < n; ++i) {
    auto & cp = io_result.centerline[i];
    cp.y_m = clamp_d(cp.y_m + lateral_shift[i], cp.y_safe_right, cp.y_safe_left);
  }

  // Re-project centerline pixels onto image for crisp debug visualization
  io_result.center_px.clear();
  io_result.center_px.reserve(n);
  for (const auto & cp : io_result.centerline) {
    double u = 0.0, v = 0.0;
    if (projector.ground_to_pixel(cp.d_m, cp.y_m, u, v)) {
      const int ui = static_cast<int>(std::round(u));
      const int vi = static_cast<int>(std::round(v));
      if (ui >= 0 && ui < io_result.img_w && vi >= 0 && vi < io_result.img_h) {
        io_result.center_px.push_back(EdgeImgPoint{ui, vi});
      }
    }
  }

  // Keep clean pre-obstacle kappa_road / kappa_near / kappa_far untouched so red-cone
  // bypass offsets never masquerade as sharp track curvature, while updating lat_err_m.
  double best_sd = 1e9;
  for (const auto & cp : io_result.centerline) {
    const double dd = std::abs(cp.d_m - 0.12);
    if (dd < best_sd) {
      best_sd = dd;
      io_result.lat_err_m = cp.y_m;
    }
  }

  build_corridor_slices_from_centerline(
    io_result.centerline, cfg_.max_d_m, io_result.corridor_slices);
}

}  // namespace line_follower
