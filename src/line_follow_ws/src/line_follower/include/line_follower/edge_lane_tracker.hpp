#pragma once

#include <cstdint>
#include <vector>

#include "line_follower/bev_dwa_planner.hpp"
#include "line_follower/ground_projector.hpp"

namespace line_follower
{

// ============================================================================
// EdgeLaneTracker — Pure C++17 First-Principles Border-Crawl + IPM Curve-Arc
// Core (Zero OpenCV / Zero ROS2 dependencies)
//
// Pipeline:
//   1. Dynamic white road reference Y_road from bottom-center region
//   2. Center-tracked row crawl from image bottom up to roi_top_ratio:
//      - Blocked by (a) White->Black gradient drop, (b) dark black border,
//        (c) blue mat chroma, (d) smart red cone handling (border cone stops
//        crawl; interior cone is skipped to reach true outer black border)
//      - Exempts validated YOLO digit stickers & horizontal yellow stop strip
//   3. Boundary-point IPM projection -> arc-length resampling & smoothing ->
//      inward normal half-width offset on single-edge / wide / fork spans
//   4. 2D weighted algebraic circle fit (0..180 deg singularity-free) ->
//      curvature kappa_road = 1/R + smooth corridor slices
//   5. Zero-memory midpoint obstacle bypass + Black+Yellow dead-end detection
// ============================================================================

struct EdgeImgBox
{
  int x{0};
  int y{0};
  int w{0};
  int h{0};
};

struct EdgeYellowCue
{
  bool detected{false};
  EdgeImgBox bbox{};
  double d_bumper_m{0.0};
};

struct EdgeObstacleBox
{
  double d_min{0.0};
  double d_max{0.0};
  double y_min{0.0};   // right edge (+y is LEFT)
  double y_max{0.0};   // left edge
  bool is_no_entry{false};
  bool touches_frame_border{false};
  int forced_pass_side{0};  // 0=auto, +1=pass left, -1=pass right
};

struct EdgeLaneConfig
{
  double roi_top_ratio{0.68};
  int blue_margin{22};
  int edge_grad_thresh{28};
  double edge_dark_ratio{0.58};
  int red_wall_margin{45};

  double nominal_lane_width_m{0.430};
  double rear_axle_to_bumper_m{0.200};
  double car_width_m{0.191};
  double border_margin_m{0.020};
  double cone_margin_m{0.025};
  double no_entry_margin_m{0.035};
  double cone_bypass_wall_margin_m{0.032};
  double cone_curve_inside_bias_m{0.08};
  double cone_bypass_lead_in_m{0.42};
  double cone_bypass_hold_after_m{0.18};
  double cone_bypass_decay_rate_mps{0.45};
  double cone_min_intrusion_m{0.03};
  bool enable_curve_cone_inner_guard{false};
  bool enable_shadow_edge_guard{false};
  bool enable_edge_geo_straightener{true};
  bool enable_concentric_curve_mode{false};
  double curve_expand_gain{0.030};
  double curve_expand_max_m{0.040};
  double curve_cone_ignore_margin_m{0.015};

  // Anti-glare thresholds (exposed for live field tuning)
  int glare_blue_b_minus_r{24};
  int glare_blue_b_minus_g{12};
  double glare_max_width_excess_m{0.12};
  int glare_row_jump_px{45};

  double min_d_m{0.04};
  double max_d_m{0.90};
};

struct EdgeImgPoint
{
  int u{0};
  int v{0};
};

struct EdgeCenterPoint
{
  double s_m{0.0};
  double d_m{0.0};
  double y_m{0.0};
  double y_raw_left{0.0};
  double y_raw_right{0.0};
  double y_safe_left{0.0};
  double y_safe_right{0.0};
};

struct EdgeLaneResult
{
  bool valid{false};
  int y_road_ref{160};
  int dark_luma_thresh{85};
  int road_top_v{0};
  double road_max_d_m{0.0};

  double measured_lane_width_m{0.430};
  double far_lane_width_m{0.430};
  double kappa_road{0.0};
  double kappa_near{0.0};
  double kappa_far{0.0};
  double radius_m{99.0};
  double lat_err_m{0.0};
  double heading_err_rad{0.0};
  double straight_free_len_m{0.0};

  bool clean_straight{false};
  bool t_junction_right_open{false};
  bool left_branch_open{false};
  bool right_branch_open{false};

  bool edge_dead_end_ahead{false};
  double black_yellow_ratio{0.0};
  bool has_active_cone{false};
  bool has_active_no_entry{false};
  double nearest_obs_d_min_m{99.0};
  double nearest_obs_d_max_m{99.0};
  int glare_rows_clamped{0};

  // Image-space crawled boundaries & projected centerline (for crisp debug overlay)
  std::vector<EdgeImgPoint> left_edge_px{};
  std::vector<EdgeImgPoint> right_edge_px{};
  std::vector<EdgeImgPoint> center_px{};

  // Metric boundaries & arc-length resampled centerline (REP-103: +d fwd, +y left)
  std::vector<EdgeCenterPoint> left_metric{};
  std::vector<EdgeCenterPoint> right_metric{};
  std::vector<EdgeCenterPoint> centerline{};
  std::vector<BevCorridorSlice> corridor_slices{};

  // Compact per-row road horizontal span [row_u_min[v], row_u_max[v]] for O(1) gating
  int img_w{0};
  int img_h{0};
  std::vector<int16_t> row_u_min{};
  std::vector<int16_t> row_u_max{};

  bool is_pixel_on_road(int u, int v, int pad_px = 0) const
  {
    if (v < 0 || v >= img_h || u < 0 || u >= img_w) {
      return false;
    }
    if (static_cast<int>(row_u_min.size()) != img_h ||
      static_cast<int>(row_u_max.size()) != img_h)
    {
      return false;
    }
    const int u0 = row_u_min[static_cast<size_t>(v)];
    const int u1 = row_u_max[static_cast<size_t>(v)];
    if (u0 < 0 || u1 < u0) {
      return false;
    }
    return (u >= u0 - pad_px) && (u <= u1 + pad_px);
  }
};

class EdgeLaneTracker
{
public:
  EdgeLaneTracker() = default;
  explicit EdgeLaneTracker(const EdgeLaneConfig & cfg);

  void set_config(const EdgeLaneConfig & cfg);
  const EdgeLaneConfig & config() const { return cfg_; }

  void reset();

  // Crawl road borders on raw BGR8 image and solve 2D curve arc + obstacle bypass.
  // Set finalize_obstacles = false when obstacles will be extracted from the crawled span
  // and applied afterward via a single apply_red_obstacles() call.
  EdgeLaneResult track(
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
    double dt_sec = 0.033,
    bool finalize_obstacles = true,
    bool compass_goal_active = false,
    double compass_goal_local_rad = 0.0,
    bool compass_forbid_reverse = false,
    double compass_reverse_local_rad = 3.14159265358979323846);

  // Re-apply zero-memory red obstacle bypass & corridor slice update onto an existing
  // EdgeLaneResult (used when red obstacles are extracted using the crawled road span).
  void apply_red_obstacles(
    const std::vector<EdgeObstacleBox> & red_obstacles,
    const GroundProjector & projector,
    double dt_sec,
    EdgeLaneResult & io_result);

  // Detect dead-end black+blue wall immediately above a validated yellow bar and truncate
  // any white-gap bend beyond the yellow line so the car brakes dead-straight at FINISH.
  void evaluate_and_truncate_dead_end_yellow(
    const uint8_t * bgr_data,
    int img_w,
    int img_h,
    int stride_bytes,
    const EdgeYellowCue & yellow_cue,
    const GroundProjector & projector,
    EdgeLaneResult & io_result) const;

private:
  EdgeLaneConfig cfg_{};
  bool has_prev_kappa_{false};
  double prev_kappa_ema_{0.0};
  double prev_kappa_near_ema_{0.0};
  double prev_kappa_far_ema_{0.0};

  // Hysteresis & smooth release for zero-memory obstacle bypass
  int prev_backbone_side_{0};
  int prev_obs_pass_side_{0};
  double prev_obs_d_{0.0};
  double prev_obs_y_{0.0};
  int prev_obs_miss_frames_{10};
  double prev_obs_peak_shift_{0.0};
};

}  // namespace line_follower
