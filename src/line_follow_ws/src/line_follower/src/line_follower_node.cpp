#include "line_follower/line_follower_node.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <rmw/qos_profiles.h>
#include <std_msgs/msg/bool.hpp>

namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kMaxBrakeSpeed = 1.5;
}  // namespace

namespace line_follower
{

LineFollowerNode::LineFollowerNode()
: Node("line_follower_node")
{
  declare_parameters();
  sync_runtime_parameters();
  log_effective_parameters();

  param_cb_handle_ = this->add_on_set_parameters_callback(
    [this](const std::vector<rclcpp::Parameter> & /*params*/) {
      params_dirty_.store(true, std::memory_order_release);
      rcl_interfaces::msg::SetParametersResult res;
      res.successful = true;
      return res;
    });

  setup_interfaces();

  const double now_sec = this->now().seconds();
  track_state_machine_.reset(now_sec);
  curve_assist_ = CurveAssistState{};
  motion_state_ = MotionState{};
  motion_controller_.reset();
  finish_guard_.reset();
  bev_dwa_planner_.reset(now_sec);
  bev_dwa_planner_.reset_preflight();
  preflight_logged_ = false;

  start_enabled_ = false;
  waiting_log_initialized_ = true;
  last_waiting_log_time_ = this->now();

  last_odom_time_ = this->now();
  last_ekf_odom_time_ = this->now();
  last_imu_time_ = this->now();
  last_segment_pub_time_ = this->now();
  yellow_brake_start_ = this->now();
  last_brake_cmd_time_ = this->now();

  RCLCPP_INFO(
    this->get_logger(),
    "Line follower (finals) subscribing '%s', ekf '%s', det '%s', cmd '%s', mode=%s/%s/%s",
    image_topic_.c_str(), ekf_odom_topic_.c_str(), detection_topic_.c_str(),
    cmd_vel_topic_.c_str(), track_mode_.c_str(), lane_seg_mode_.c_str(),
    yellow_detect_mode_.c_str());
}

double LineFollowerNode::quat_to_yaw(double qx, double qy, double qz, double qw)
{
  const double siny_cosp = 2.0 * (qw * qz + qx * qy);
  const double cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
  return std::atan2(siny_cosp, cosy_cosp);
}

double LineFollowerNode::wrap_angle_rad(double angle)
{
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

SemanticObjectType LineFollowerNode::classify_detection_label(
  const std::string & label,
  int & digit_out)
{
  digit_out = 0;
  if (label.empty()) {
    return SemanticObjectType::UNKNOWN;
  }

  std::string lower;
  lower.reserve(label.size());
  for (unsigned char ch : label) {
    lower.push_back(static_cast<char>(std::tolower(ch)));
  }

  if (lower == "red_cone" || lower == "cone") {
    return SemanticObjectType::RED_CONE;
  }
  if (lower == "red_no_entry" || lower == "no_entry" || lower == "forbid" || lower == "forbidden") {
    return SemanticObjectType::RED_NO_ENTRY;
  }
  if (lower == "yellow_stop_line" || lower == "yellow_line" || lower == "stop_line") {
    return SemanticObjectType::YELLOW_STOP_LINE;
  }

  // Parse Bonus digits "1".."8" or "d1".."d8" or "digit_1".."digit_8"
  std::string num_part = lower;
  if (num_part.rfind("digit_", 0) == 0) {
    num_part = num_part.substr(6);
  } else if (num_part.size() >= 2 && num_part[0] == 'd') {
    num_part = num_part.substr(1);
  }
  if (num_part.size() == 1 && num_part[0] >= '1' && num_part[0] <= '8') {
    digit_out = num_part[0] - '0';
    return SemanticObjectType::BONUS_DIGIT;
  }

  return SemanticObjectType::UNKNOWN;
}

void LineFollowerNode::declare_parameters()
{
  this->declare_parameter("image_topic", "/ascamera/camera_publisher/rgb/image0");
  this->declare_parameter("cmd_vel_topic", "/cmd_vel_follower");
  this->declare_parameter("debug_image_topic", "line_follower/debug_image");
  this->declare_parameter("line_state_topic", "line_follower/track_state");
  this->declare_parameter("start_topic", "line_follower/start_cmd");
  this->declare_parameter("stop_cmd_topic", "/cmd_vel_stop");
  this->declare_parameter("odom_topic", "/odom");
  this->declare_parameter("ekf_odom_topic", "/odom_combined");
  this->declare_parameter("imu_topic", "/imu/data_raw");
  this->declare_parameter("detection_topic", "hobot_dnn_detection");
  this->declare_parameter("detection_timeout_sec", 0.22);
  this->declare_parameter("segment_topic", "line_follower/segment");
  this->declare_parameter("voltage_topic", "/PowerVoltage");

  // ============================================================
  // Finals mode switches (BEV + Topology Compass + 2-Stage Lattice)
  // ============================================================
  this->declare_parameter("track_mode", "fork");
  this->declare_parameter("lane_seg_mode", "relative_border");
  this->declare_parameter("yellow_detect_mode", "geometric_cv");
  this->declare_parameter("enable_semantic_hole_fill", true);
  this->declare_parameter("enable_cv_red_fallback", true);
  this->declare_parameter("allow_dual_digit_cover", false);
  this->declare_parameter("enable_brake_adaptation", true);

  // ============================================================
  // Orthogonal motion & ROI parameters
  // ============================================================
  this->declare_parameter("target_speed", 0.44);
  this->declare_parameter("max_speed", 0.85);
  this->declare_parameter("min_speed", 0.0);
  this->declare_parameter("max_yaw_rate", 1.6);
  this->declare_parameter("enable_clear_path_speed", false);
  this->declare_parameter("clear_straight_speed", 0.62);
  this->declare_parameter("max_accel_mps2", 0.90);
  this->declare_parameter("max_decel_mps2", 2.20);
  this->declare_parameter("roi_top_ratio", 0.68);
  this->declare_parameter("roi_bottom_ratio", 0.18);
  this->declare_parameter("yellow_roi_bottom_ratio", 0.0);
  this->declare_parameter("publish_debug_image", true);
  this->declare_parameter("debug_image_max_fps", 15.0);

  // ============================================================
  // Image processing (relative_border / hybrid / legacy_hsv fallback)
  // ============================================================
  this->declare_parameter("gaussian_kernel", 5);
  this->declare_parameter("binary_threshold", 160.0);
  this->declare_parameter("morph_kernel", 3);
  this->declare_parameter("morph_iterations", 2);
  this->declare_parameter("min_contour_area", 2500.0);
  this->declare_parameter("invert_binary", false);
  this->declare_parameter("use_white_filter", true);
  this->declare_parameter("white_h_low", 0);
  this->declare_parameter("white_h_high", 180);
  this->declare_parameter("white_s_max", 45);
  this->declare_parameter("white_v_min", 80);

  this->declare_parameter("blue_margin", 22);
  this->declare_parameter("lab_blue_b_max", 116);
  this->declare_parameter("black_block_size", 31);
  this->declare_parameter("black_c_offset", 14.0);
  this->declare_parameter("black_v_max", 115);
  this->declare_parameter("lab_chroma_radius", 24.0);
  this->declare_parameter("lab_l_min_offset", 38.0);
  this->declare_parameter("hybrid_white_s_max", 75);
  this->declare_parameter("hybrid_white_v_min", 65);
  this->declare_parameter("semantic_hole_fill_dilate_px", 2);

  // ============================================================
  // Lane band geometry & fork split detection
  // ============================================================
  this->declare_parameter("far_band_top_ratio", 0.28);
  this->declare_parameter("far_band_bottom_ratio", 0.48);
  this->declare_parameter("near_band_top_ratio", 0.55);
  this->declare_parameter("near_band_bottom_ratio", 0.80);
  this->declare_parameter("near_band_weight", 0.60);
  this->declare_parameter("far_band_weight", 0.40);
  this->declare_parameter("band_column_white_ratio", 0.40);
  this->declare_parameter("band_min_run_width", 18);
  this->declare_parameter("nominal_near_width_ratio", 0.68);
  this->declare_parameter("nominal_far_width_ratio", 0.48);
  this->declare_parameter("wide_road_ratio_threshold", 0.84);
  this->declare_parameter("wide_band_min_reliability", 0.18);
  this->declare_parameter("enable_width_adaptive_fusion", true);
  this->declare_parameter("wide_lane_boundary_blend", 0.45);
  this->declare_parameter("observation_filter_alpha", 0.85);
  this->declare_parameter("fork_min_gap_px", 14);
  this->declare_parameter("fork_min_branch_width_px", 18);

  this->declare_parameter("enable_continuous_curve_assist", true);
  this->declare_parameter("reverse_curve_min_error", 0.12);
  this->declare_parameter("reverse_curve_threshold", 0.35);
  this->declare_parameter("reverse_curve_confirm_frames", 3);
  this->declare_parameter("reverse_curve_clear_frames", 4);
  this->declare_parameter("low_confidence_threshold", 0.55);
  this->declare_parameter("low_confidence_speed", 0.24);
  this->declare_parameter("low_confidence_yaw_hold", 0.80);

  // ============================================================
  // Geometric yellow stop line & dead-end-ahead cues
  // ============================================================
  this->declare_parameter("use_yellow_filter", true);
  this->declare_parameter("yellow_h_low", 16);
  this->declare_parameter("yellow_h_high", 42);
  this->declare_parameter("yellow_s_min", 52);
  this->declare_parameter("yellow_v_min", 48);
  this->declare_parameter("yellow_min_aspect_ratio", 2.5);
  this->declare_parameter("yellow_min_width_ratio", 0.20);
  this->declare_parameter("yellow_min_area_px", 120.0);
  this->declare_parameter("yellow_ahead_strip_height_px", 28);
  this->declare_parameter("yellow_dead_end_blue_ratio", 0.35);
  this->declare_parameter("yellow_dead_end_dark_ratio", 0.20);
  this->declare_parameter("yellow_dead_end_combined_ratio", 0.50);

  this->declare_parameter("yellow_stop_duration", 1.0);
  this->declare_parameter("yellow_clear_frames", 10);
  this->declare_parameter("yellow_stop_min_time", 0.35);
  this->declare_parameter("odom_still_threshold", 0.02);
  this->declare_parameter("odom_still_hold", 0.18);
  this->declare_parameter("odom_max_age_sec", 0.20);
  this->declare_parameter("yellow_require_odom_still", true);
  this->declare_parameter("yellow_max_hold_sec", 3.0);

  // Reverse braking pulse
  this->declare_parameter("yellow_brake_speed", 0.0);
  this->declare_parameter("yellow_brake_period_s", 0.2);
  this->declare_parameter("yellow_brake_pulse_s", 0.0);
  this->declare_parameter("yellow_brake_release_speed", 0.08);
  this->declare_parameter("yellow_brake_max_time_s", 0.8);

  // ============================================================
  // B10: CV Red Obstacle Fallback parameters (under enable_cv_red_fallback)
  // ============================================================
  this->declare_parameter("red_h_low_1", 0);
  this->declare_parameter("red_h_high_1", 10);
  this->declare_parameter("red_h_low_2", 160);
  this->declare_parameter("red_h_high_2", 180);
  this->declare_parameter("red_s_min", 90);
  this->declare_parameter("red_v_min", 70);
  this->declare_parameter("red_cone_area_ratio_threshold", 0.0006);

  // ============================================================
  // Lost-line safety control
  // ============================================================
  this->declare_parameter("line_lost_stop_time", 0.6);
  this->declare_parameter("line_lost_forward_speed", 0.15);
  this->declare_parameter("line_lost_yaw_hold_factor", 0.85);
  this->declare_parameter("line_lost_slow_time", 0.4);
  this->declare_parameter("line_lost_slow_factor", 0.4);
  this->declare_parameter("line_lost_full_stop_time", 1.2);
  this->declare_parameter("lost_line_safe_mode", true);
  this->declare_parameter("lost_line_safe_speed", 0.12);
  this->declare_parameter("lost_line_safe_stop_time", 0.35);

  // ============================================================
  // GroundProjector / Homography parameters
  // ============================================================
  this->declare_parameter("use_homography", false);
  this->declare_parameter(
    "homography_matrix",
    std::vector<double>{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  this->declare_parameter("cam_height_m", 0.11);
  this->declare_parameter("cam_pitch_deg", 12.5);
  this->declare_parameter("focal_px", 325.0);
  this->declare_parameter("cam_cx", 320.0);
  this->declare_parameter("cam_cy", 240.0);
  this->declare_parameter("front_overhang_m", 0.06);

  // ============================================================
  // Vehicle geometry, soft safety margins & fork/digit strategy
  // ============================================================
  this->declare_parameter("car_length_m", 0.280);
  this->declare_parameter("rear_axle_to_bumper_m", 0.18);
  this->declare_parameter("car_width_m", 0.191);
  this->declare_parameter("default_lane_width_m", 0.430);
  this->declare_parameter("border_margin_m", 0.020);
  this->declare_parameter("cone_margin_m", 0.025);
  this->declare_parameter("no_entry_margin_m", 0.035);
  this->declare_parameter("obstacle_speed_mps", 0.26);
  this->declare_parameter("no_entry_speed_mps", 0.22);
  this->declare_parameter("straight_obstacle_speed_mps", 0.42);
  this->declare_parameter("enable_obs_realign_reverse", true);
  this->declare_parameter("obs_realign_trigger_dist_m", 0.14);
  this->declare_parameter("obs_realign_lat_margin_m", 0.010);
  this->declare_parameter("enable_curve_cone_tactical_reverse", false);
  this->declare_parameter("curve_cone_tactical_rev_dist_m", 0.06);
  this->declare_parameter("fork_outer_branch", -1);
  this->declare_parameter("fork_manual_branch", 0);
  this->declare_parameter("fork_outer_time_penalty_s", 3.0);
  this->declare_parameter("fork_min_votes", 2);
  this->declare_parameter("digit_min_conf", 0.35);
  this->declare_parameter("max_digit_lateral_shift_m", 0.12);
  this->declare_parameter("crc_yellow_pad_y_px", 0.0);

  // ============================================================
  // FinishGuard & two-stage yellow stop parameters
  // ============================================================
  this->declare_parameter("odom_scale_factor", 1.0);
  this->declare_parameter("finish_min_dist_m", 6.5);
  this->declare_parameter("finish_force_dist_m", 11.5);
  this->declare_parameter("finish_min_cum_yaw_rad", 2.2);
  this->declare_parameter("yellow_pre_brake_dist_m", 0.70);
  this->declare_parameter("yellow_creep_speed_mps", 0.24);
  this->declare_parameter("yellow_final_ramp_dist_m", 0.35);
  this->declare_parameter("yellow_final_creep_speed_mps", 0.18);
  this->declare_parameter("yellow_brake_decel_mps2", 1.8);
  this->declare_parameter("voltage_decel_slope", 0.0);
  this->declare_parameter("yellow_control_latency_s", 0.10);
  this->declare_parameter("yellow_bumper_margin_m", 0.08);
  this->declare_parameter("yellow_rearm_dist_m", 0.35);
  this->declare_parameter("enable_sqrt_brake_envelope", true);
  this->declare_parameter("enable_closed_loop_brake", true);
  this->declare_parameter("brake_damping_gain", 0.85);
  this->declare_parameter("brake_min_cmd_mps", 0.0);
  this->declare_parameter("brake_zero_cutoff_mps", 0.025);

  // ============================================================
  // First-Principles BEV + Topology Compass + 2-Stage Lattice parameters
  // (Calibrated to measured Wheeltec mini_akm: +18.0 deg left / -21.4 deg right)
  // ============================================================
  this->declare_parameter("steering_controller_mode", std::string("edge_arc"));
  this->declare_parameter("pp_lookahead_base_m", 0.22);
  this->declare_parameter("pp_lookahead_speed_gain", 0.22);
  this->declare_parameter("pp_lookahead_min_m", 0.20);
  this->declare_parameter("pp_lookahead_max_m", 0.42);
  this->declare_parameter("pp_curv_ff_gain", 0.35);
  this->declare_parameter("edge_max_dk_rate", 16.0);
  this->declare_parameter("enable_sharp_curve_agile_steer", false);
  this->declare_parameter("edge_grad_thresh", 28);
  this->declare_parameter("edge_dark_ratio", 0.58);
  this->declare_parameter("edge_glare_blue_b_minus_r", 24);
  this->declare_parameter("edge_glare_blue_b_minus_g", 12);
  this->declare_parameter("edge_glare_max_width_excess_m", 0.12);
  this->declare_parameter("edge_glare_row_jump_px", 45);
  this->declare_parameter("enable_shadow_edge_guard", false);
  this->declare_parameter("enable_edge_geo_straightener", true);
  this->declare_parameter("cone_bypass_wall_margin_m", 0.032);
  this->declare_parameter("cone_curve_inside_bias_m", 0.08);
  this->declare_parameter("cone_bypass_lead_in_m", 0.42);
  this->declare_parameter("cone_bypass_hold_after_m", 0.18);
  this->declare_parameter("cone_bypass_decay_rate_mps", 0.45);
  this->declare_parameter("cone_min_intrusion_m", 0.03);
  this->declare_parameter("enable_curve_cone_inner_guard", false);
  this->declare_parameter("enable_concentric_curve_mode", false);
  this->declare_parameter("curve_expand_gain", 0.030);
  this->declare_parameter("curve_expand_max_m", 0.040);
  this->declare_parameter("curve_cone_ignore_margin_m", 0.015);
  this->declare_parameter("cone_road_gate_pad_px", 16);
  this->declare_parameter("no_entry_max_length_m", 0.42);
  this->declare_parameter("digit_commit_dist_m", 0.44);
  this->declare_parameter("digit_min_confirm_obs", 3);
  this->declare_parameter("digit_pass_hold_m", 0.18);
  this->declare_parameter("digit_plateau_half_len_m", 0.06);
  this->declare_parameter("digit_border_margin_m", 0.015);
  this->declare_parameter("digit_max_kappa", 1.75);
  this->declare_parameter("obs_digit_sep_m", 0.15);
  this->declare_parameter("enable_fork_digit_capture", true);
  this->declare_parameter("fork_digit_overshoot_m", 0.06);
  this->declare_parameter("fork_digit_max_dist_m", 0.45);
  this->declare_parameter("fork_digit_max_shift_m", 0.22);
  this->declare_parameter("yellow_digit_gate_dist_m", 0.42);
  this->declare_parameter("bev_wheelbase_m", 0.1395);
  this->declare_parameter("bev_kappa_max_left", 2.38);
  this->declare_parameter("bev_kappa_max_right", 2.80);
  this->declare_parameter("bev_control_latency_s", 0.15);
  this->declare_parameter("bev_imu_yaw_kp", 0.0);
  this->declare_parameter("bev_steer_launch_v_floor", 0.16);
  this->declare_parameter("bev_max_lat_accel_mps2", 0.26);
  this->declare_parameter("bev_memory_ttl_sec", 1.50);
  this->declare_parameter("bev_centerline_bias", 0.60);
  this->declare_parameter("bev_rollout_horizon_m", 0.85);
  this->declare_parameter("forward_memory_ttl_sec", 0.40);
  this->declare_parameter("digit_approach_speed_mps", 0.20);
  this->declare_parameter("enable_anti_stall_escape", true);
  this->declare_parameter("enable_odom_freeze_fallback", true);
  this->declare_parameter("stall_detect_sec", 1.0);
  this->declare_parameter("lost_escape_sec", 0.85);
  this->declare_parameter("escape_reverse_speed_mps", 0.22);
  this->declare_parameter("escape_reverse_dur_sec", 1.45);
  this->declare_parameter("escape_min_dur_sec", 0.95);
  this->declare_parameter("escape_reverse_kappa", 1.85);
  this->declare_parameter("max_escape_retries", 3);
  this->declare_parameter("escape_reset_arc_m", 0.80);

  image_topic_ = this->get_parameter("image_topic").as_string();
  cmd_vel_topic_ = this->get_parameter("cmd_vel_topic").as_string();
  debug_image_topic_ = this->get_parameter("debug_image_topic").as_string();
  line_state_topic_ = this->get_parameter("line_state_topic").as_string();
  start_topic_ = this->get_parameter("start_topic").as_string();
  stop_cmd_topic_ = this->get_parameter("stop_cmd_topic").as_string();
  odom_topic_ = this->get_parameter("odom_topic").as_string();
  ekf_odom_topic_ = this->get_parameter("ekf_odom_topic").as_string();
  imu_topic_ = this->get_parameter("imu_topic").as_string();
  detection_topic_ = this->get_parameter("detection_topic").as_string();
  segment_topic_ = this->get_parameter("segment_topic").as_string();
  voltage_topic_ = this->get_parameter("voltage_topic").as_string();
}

void LineFollowerNode::sync_runtime_parameters()
{
  track_mode_ = this->get_parameter("track_mode").as_string();
  if (track_mode_ != "fork" && track_mode_ != "roundabout") {
    RCLCPP_WARN(
      this->get_logger(),
      "[DEC] param track_mode='%s' unknown (expected fork/roundabout), using fork",
      track_mode_.c_str());
    track_mode_ = "fork";
  }

  lane_seg_mode_ = this->get_parameter("lane_seg_mode").as_string();
  yellow_detect_mode_ = this->get_parameter("yellow_detect_mode").as_string();
  enable_semantic_hole_fill_ = this->get_parameter("enable_semantic_hole_fill").as_bool();
  enable_cv_red_fallback_ = this->get_parameter("enable_cv_red_fallback").as_bool();
  allow_dual_digit_cover_ = this->get_parameter("allow_dual_digit_cover").as_bool();
  crc_yellow_pad_y_px_ = std::max(0.0, this->get_parameter("crc_yellow_pad_y_px").as_double());
  detection_timeout_sec_ = std::max(0.05, this->get_parameter("detection_timeout_sec").as_double());

  target_speed_ = std::max(0.0, this->get_parameter("target_speed").as_double());
  max_speed_ = std::max(0.0, this->get_parameter("max_speed").as_double());
  min_speed_ = std::max(0.0, this->get_parameter("min_speed").as_double());
  max_yaw_rate_ = std::max(0.0, this->get_parameter("max_yaw_rate").as_double());

  roi_top_ratio_ = clamp(this->get_parameter("roi_top_ratio").as_double(), 0.0, 1.0);
  roi_bottom_ratio_ = clamp(this->get_parameter("roi_bottom_ratio").as_double(), 0.0, 0.5);
  yellow_roi_bottom_ratio_ =
    clamp(this->get_parameter("yellow_roi_bottom_ratio").as_double(), 0.0, 0.5);
  publish_debug_image_ = this->get_parameter("publish_debug_image").as_bool();
  debug_image_max_fps_ = std::max(0.0, this->get_parameter("debug_image_max_fps").as_double());

  gaussian_kernel_ = static_cast<int>(this->get_parameter("gaussian_kernel").as_int());
  if (gaussian_kernel_ <= 0) {
    gaussian_kernel_ = 1;
  }
  if (gaussian_kernel_ % 2 == 0) {
    ++gaussian_kernel_;
  }
  binary_threshold_ = this->get_parameter("binary_threshold").as_double();
  morph_kernel_ =
    std::max<int>(1, static_cast<int>(this->get_parameter("morph_kernel").as_int()));
  morph_iterations_ =
    std::max<int>(1, static_cast<int>(this->get_parameter("morph_iterations").as_int()));
  min_contour_area_ = this->get_parameter("min_contour_area").as_double();
  invert_binary_ = this->get_parameter("invert_binary").as_bool();

  use_white_filter_ = this->get_parameter("use_white_filter").as_bool();
  white_h_low_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_h_low").as_int()), 0, 180);
  white_h_high_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_h_high").as_int()), 0, 180);
  if (white_h_low_ > white_h_high_) {
    std::swap(white_h_low_, white_h_high_);
  }
  white_s_max_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_s_max").as_int()), 0, 255);
  white_v_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("white_v_min").as_int()), 0, 255);

  use_yellow_filter_ = this->get_parameter("use_yellow_filter").as_bool();
  yellow_h_low_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_h_low").as_int()), 0, 180);
  yellow_h_high_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_h_high").as_int()), 0, 180);
  if (yellow_h_low_ > yellow_h_high_) {
    std::swap(yellow_h_low_, yellow_h_high_);
  }
  yellow_s_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_s_min").as_int()), 0, 255);
  yellow_v_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("yellow_v_min").as_int()), 0, 255);

  yellow_stop_duration_ = this->get_parameter("yellow_stop_duration").as_double();
  yellow_clear_frames_required_ = std::max<int>(
    1, static_cast<int>(this->get_parameter("yellow_clear_frames").as_int()));
  yellow_stop_min_time_ = this->get_parameter("yellow_stop_min_time").as_double();
  odom_still_threshold_ = this->get_parameter("odom_still_threshold").as_double();
  odom_still_hold_ = this->get_parameter("odom_still_hold").as_double();
  odom_max_age_sec_ = this->get_parameter("odom_max_age_sec").as_double();
  yellow_require_odom_still_ = this->get_parameter("yellow_require_odom_still").as_bool();
  yellow_max_hold_sec_ = this->get_parameter("yellow_max_hold_sec").as_double();

  const double brake_raw = std::max(0.0, this->get_parameter("yellow_brake_speed").as_double());
  yellow_brake_speed_ = std::min(brake_raw, kMaxBrakeSpeed);
  if (brake_raw > kMaxBrakeSpeed + 1e-6) {
    RCLCPP_WARN(
      this->get_logger(),
      "[DEC] param yellow_brake_speed=%.2f 超过上限 %.1f，已截断",
      brake_raw, kMaxBrakeSpeed);
  }
  yellow_brake_period_s_ =
    std::max(0.0, this->get_parameter("yellow_brake_period_s").as_double());
  yellow_brake_pulse_s_ =
    std::max(0.0, this->get_parameter("yellow_brake_pulse_s").as_double());
  yellow_brake_release_speed_ =
    std::max(0.0, this->get_parameter("yellow_brake_release_speed").as_double());
  yellow_brake_max_time_s_ =
    std::max(0.0, this->get_parameter("yellow_brake_max_time_s").as_double());

  // B10: Sync & cache CV red obstacle fallback parameters
  red_h_low_1_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("red_h_low_1").as_int()), 0, 180);
  red_h_high_1_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("red_h_high_1").as_int()), 0, 180);
  if (red_h_low_1_ > red_h_high_1_) {
    std::swap(red_h_low_1_, red_h_high_1_);
  }
  red_h_low_2_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("red_h_low_2").as_int()), 0, 180);
  red_h_high_2_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("red_h_high_2").as_int()), 0, 180);
  if (red_h_low_2_ > red_h_high_2_) {
    std::swap(red_h_low_2_, red_h_high_2_);
  }
  red_s_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("red_s_min").as_int()), 0, 255);
  red_v_min_ = std::clamp<int>(
    static_cast<int>(this->get_parameter("red_v_min").as_int()), 0, 255);
  red_cone_area_ratio_threshold_ =
    std::max(0.0, this->get_parameter("red_cone_area_ratio_threshold").as_double());

  ImageProcessorConfig img_cfg{};
  img_cfg.roi_top_ratio = roi_top_ratio_;
  img_cfg.roi_bottom_ratio = roi_bottom_ratio_;
  img_cfg.yellow_roi_bottom_ratio = yellow_roi_bottom_ratio_;
  img_cfg.gaussian_kernel = gaussian_kernel_;
  img_cfg.binary_threshold = binary_threshold_;
  img_cfg.morph_kernel = morph_kernel_;
  img_cfg.morph_iterations = morph_iterations_;
  img_cfg.min_contour_area = min_contour_area_;
  img_cfg.invert_binary = invert_binary_;
  img_cfg.use_white_filter = use_white_filter_;
  img_cfg.white_h_low = white_h_low_;
  img_cfg.white_h_high = white_h_high_;
  img_cfg.white_s_max = white_s_max_;
  img_cfg.white_v_min = white_v_min_;
  img_cfg.use_yellow_filter = use_yellow_filter_;
  img_cfg.yellow_h_low = yellow_h_low_;
  img_cfg.yellow_h_high = yellow_h_high_;
  img_cfg.yellow_s_min = yellow_s_min_;
  img_cfg.yellow_v_min = yellow_v_min_;
  img_cfg.lane_seg_mode = lane_seg_mode_;
  img_cfg.blue_margin = static_cast<int>(this->get_parameter("blue_margin").as_int());
  img_cfg.lab_blue_b_max = static_cast<int>(this->get_parameter("lab_blue_b_max").as_int());
  img_cfg.black_block_size = static_cast<int>(this->get_parameter("black_block_size").as_int());
  img_cfg.black_c_offset = this->get_parameter("black_c_offset").as_double();
  img_cfg.black_v_max = static_cast<int>(this->get_parameter("black_v_max").as_int());
  img_cfg.lab_chroma_radius = this->get_parameter("lab_chroma_radius").as_double();
  img_cfg.lab_l_min_offset = this->get_parameter("lab_l_min_offset").as_double();
  img_cfg.hybrid_white_s_max =
    static_cast<int>(this->get_parameter("hybrid_white_s_max").as_int());
  img_cfg.hybrid_white_v_min =
    static_cast<int>(this->get_parameter("hybrid_white_v_min").as_int());
  img_cfg.enable_semantic_hole_fill = enable_semantic_hole_fill_;
  img_cfg.semantic_hole_fill_dilate_px =
    static_cast<int>(this->get_parameter("semantic_hole_fill_dilate_px").as_int());
  img_cfg.yellow_detect_mode = yellow_detect_mode_;
  img_cfg.yellow_min_aspect_ratio = this->get_parameter("yellow_min_aspect_ratio").as_double();
  img_cfg.yellow_min_width_ratio = this->get_parameter("yellow_min_width_ratio").as_double();
  img_cfg.yellow_min_area_px = this->get_parameter("yellow_min_area_px").as_double();
  img_cfg.yellow_ahead_strip_height_px =
    static_cast<int>(this->get_parameter("yellow_ahead_strip_height_px").as_int());
  img_cfg.yellow_dead_end_blue_ratio =
    this->get_parameter("yellow_dead_end_blue_ratio").as_double();
  img_cfg.yellow_dead_end_dark_ratio =
    this->get_parameter("yellow_dead_end_dark_ratio").as_double();
  img_cfg.yellow_dead_end_combined_ratio =
    this->get_parameter("yellow_dead_end_combined_ratio").as_double();
  image_processor_.set_config(img_cfg);

  // Sync GroundProjector (enable homography only if vector is valid & invertible)
  use_homography_ = this->get_parameter("use_homography").as_bool();
  GroundProjectorConfig proj_cfg{};
  proj_cfg.use_homography = false;
  proj_cfg.cam_height_m = this->get_parameter("cam_height_m").as_double();
  proj_cfg.cam_pitch_deg = this->get_parameter("cam_pitch_deg").as_double();
  proj_cfg.focal_px = this->get_parameter("focal_px").as_double();
  proj_cfg.cx = this->get_parameter("cam_cx").as_double();
  proj_cfg.cy = this->get_parameter("cam_cy").as_double();
  proj_cfg.front_overhang_m = this->get_parameter("front_overhang_m").as_double();
  ground_projector_.set_config(proj_cfg);
  if (use_homography_) {
    const auto h_vec = this->get_parameter("homography_matrix").as_double_array();
    if (!ground_projector_.set_homography_from_vector(h_vec, true)) {
      use_homography_ = false;
    }
  }

  far_band_top_ratio_ = this->get_parameter("far_band_top_ratio").as_double();
  far_band_bottom_ratio_ = this->get_parameter("far_band_bottom_ratio").as_double();
  near_band_top_ratio_ = this->get_parameter("near_band_top_ratio").as_double();
  near_band_bottom_ratio_ = this->get_parameter("near_band_bottom_ratio").as_double();
  near_band_weight_ = this->get_parameter("near_band_weight").as_double();
  far_band_weight_ = this->get_parameter("far_band_weight").as_double();
  enable_curve_assist_ = this->get_parameter("enable_continuous_curve_assist").as_bool();

  LaneGeometryConfig geo_cfg{};
  geo_cfg.far_band_top_ratio = far_band_top_ratio_;
  geo_cfg.far_band_bottom_ratio = far_band_bottom_ratio_;
  geo_cfg.near_band_top_ratio = near_band_top_ratio_;
  geo_cfg.near_band_bottom_ratio = near_band_bottom_ratio_;
  geo_cfg.near_band_weight = near_band_weight_;
  geo_cfg.far_band_weight = far_band_weight_;
  geo_cfg.column_white_ratio =
    this->get_parameter("band_column_white_ratio").as_double();
  geo_cfg.min_run_width =
    static_cast<int>(this->get_parameter("band_min_run_width").as_int());
  geo_cfg.enable_continuous_curve_assist = enable_curve_assist_;
  geo_cfg.reverse_curve_min_error =
    this->get_parameter("reverse_curve_min_error").as_double();
  geo_cfg.reverse_curve_threshold =
    this->get_parameter("reverse_curve_threshold").as_double();
  geo_cfg.reverse_curve_confirm_frames =
    static_cast<int>(this->get_parameter("reverse_curve_confirm_frames").as_int());
  geo_cfg.reverse_curve_clear_frames =
    static_cast<int>(this->get_parameter("reverse_curve_clear_frames").as_int());
  geo_cfg.nominal_near_width_ratio =
    this->get_parameter("nominal_near_width_ratio").as_double();
  geo_cfg.nominal_far_width_ratio =
    this->get_parameter("nominal_far_width_ratio").as_double();
  geo_cfg.wide_road_ratio_threshold =
    this->get_parameter("wide_road_ratio_threshold").as_double();
  geo_cfg.wide_band_min_reliability =
    this->get_parameter("wide_band_min_reliability").as_double();
  geo_cfg.enable_width_adaptive_fusion =
    this->get_parameter("enable_width_adaptive_fusion").as_bool();
  geo_cfg.wide_lane_boundary_blend =
    this->get_parameter("wide_lane_boundary_blend").as_double();
  geo_cfg.observation_filter_alpha =
    this->get_parameter("observation_filter_alpha").as_double();
  geo_cfg.fork_min_gap_px =
    static_cast<int>(this->get_parameter("fork_min_gap_px").as_int());
  geo_cfg.fork_min_branch_width_px =
    static_cast<int>(this->get_parameter("fork_min_branch_width_px").as_int());
  lane_geometry_.set_config(geo_cfg);

  line_lost_stop_time_ = this->get_parameter("line_lost_stop_time").as_double();
  line_lost_forward_speed_ = this->get_parameter("line_lost_forward_speed").as_double();
  line_lost_yaw_hold_factor_ = this->get_parameter("line_lost_yaw_hold_factor").as_double();
  line_lost_slow_time_ = this->get_parameter("line_lost_slow_time").as_double();
  line_lost_slow_factor_ = this->get_parameter("line_lost_slow_factor").as_double();
  line_lost_full_stop_time_ = this->get_parameter("line_lost_full_stop_time").as_double();

  TrackStateConfig state_cfg{};
  state_cfg.yellow_stop_duration = yellow_stop_duration_;
  state_cfg.yellow_clear_frames_required = yellow_clear_frames_required_;
  state_cfg.yellow_stop_min_time = yellow_stop_min_time_;
  state_cfg.odom_still_threshold = odom_still_threshold_;
  state_cfg.odom_still_hold = odom_still_hold_;
  state_cfg.odom_max_age_sec = odom_max_age_sec_;
  state_cfg.yellow_require_odom_still = yellow_require_odom_still_;
  state_cfg.yellow_max_hold_sec = yellow_max_hold_sec_;
  state_cfg.line_lost_stop_time = line_lost_stop_time_;
  track_state_machine_.set_config(state_cfg);

  MotionControllerConfig motion_cfg{};
  motion_cfg.target_speed = target_speed_;
  motion_cfg.max_speed = max_speed_;
  motion_cfg.min_speed = min_speed_;
  motion_cfg.max_yaw_rate = max_yaw_rate_;
  motion_cfg.low_confidence_threshold =
    this->get_parameter("low_confidence_threshold").as_double();
  motion_cfg.low_confidence_speed =
    this->get_parameter("low_confidence_speed").as_double();
  motion_cfg.low_confidence_yaw_hold =
    this->get_parameter("low_confidence_yaw_hold").as_double();
  motion_cfg.line_lost_forward_speed = line_lost_forward_speed_;
  motion_cfg.line_lost_yaw_hold_factor = line_lost_yaw_hold_factor_;
  motion_cfg.line_lost_slow_time = line_lost_slow_time_;
  motion_cfg.line_lost_slow_factor = line_lost_slow_factor_;
  motion_cfg.line_lost_full_stop_time = line_lost_full_stop_time_;
  motion_cfg.lost_line_safe_mode =
    this->get_parameter("lost_line_safe_mode").as_bool();
  motion_cfg.lost_line_safe_speed =
    this->get_parameter("lost_line_safe_speed").as_double();
  motion_cfg.lost_line_safe_stop_time =
    this->get_parameter("lost_line_safe_stop_time").as_double();
  motion_cfg.enable_clear_path_speed =
    this->get_parameter("enable_clear_path_speed").as_bool();
  motion_cfg.clear_straight_speed =
    this->get_parameter("clear_straight_speed").as_double();
  motion_cfg.max_accel_mps2 = this->get_parameter("max_accel_mps2").as_double();
  motion_cfg.max_decel_mps2 = this->get_parameter("max_decel_mps2").as_double();
  motion_controller_.set_config(motion_cfg);

  // Sync FinishGuard
  FinishGuardConfig fg_cfg{};
  fg_cfg.odom_scale_factor = this->get_parameter("odom_scale_factor").as_double();
  fg_cfg.finish_min_dist_m = this->get_parameter("finish_min_dist_m").as_double();
  fg_cfg.finish_force_dist_m = this->get_parameter("finish_force_dist_m").as_double();
  fg_cfg.min_cumulative_abs_yaw_rad = this->get_parameter("finish_min_cum_yaw_rad").as_double();
  fg_cfg.pre_brake_dist_m = this->get_parameter("yellow_pre_brake_dist_m").as_double();
  fg_cfg.creep_speed_mps = this->get_parameter("yellow_creep_speed_mps").as_double();
  fg_cfg.yellow_final_ramp_dist_m = this->get_parameter("yellow_final_ramp_dist_m").as_double();
  fg_cfg.yellow_final_creep_speed_mps =
    this->get_parameter("yellow_final_creep_speed_mps").as_double();
  fg_cfg.brake_decel_mps2 = this->get_parameter("yellow_brake_decel_mps2").as_double();
  fg_cfg.voltage_decel_slope = this->get_parameter("voltage_decel_slope").as_double();
  fg_cfg.enable_brake_adaptation = this->get_parameter("enable_brake_adaptation").as_bool();
  fg_cfg.control_latency_s = this->get_parameter("yellow_control_latency_s").as_double();
  fg_cfg.bumper_margin_m = this->get_parameter("yellow_bumper_margin_m").as_double();
  fg_cfg.rearm_travel_dist_m = this->get_parameter("yellow_rearm_dist_m").as_double();
  fg_cfg.enable_sqrt_brake_envelope =
    this->get_parameter("enable_sqrt_brake_envelope").as_bool();
  fg_cfg.enable_closed_loop_brake =
    this->get_parameter("enable_closed_loop_brake").as_bool();
  fg_cfg.brake_damping_gain = this->get_parameter("brake_damping_gain").as_double();
  fg_cfg.brake_min_cmd_mps = this->get_parameter("brake_min_cmd_mps").as_double();
  fg_cfg.brake_zero_cutoff_mps = this->get_parameter("brake_zero_cutoff_mps").as_double();
  finish_guard_.set_config(fg_cfg);

  // Sync First-Principles BEV + Topology Compass + 2-Stage Lattice planner & mapper
  BevDwaConfig bev_cfg{};
  bev_cfg.track_mode = track_mode_;
  bev_cfg.steering_controller_mode = this->get_parameter("steering_controller_mode").as_string();
  bev_cfg.pp_lookahead_base_m = this->get_parameter("pp_lookahead_base_m").as_double();
  bev_cfg.pp_lookahead_speed_gain = this->get_parameter("pp_lookahead_speed_gain").as_double();
  bev_cfg.pp_lookahead_min_m = this->get_parameter("pp_lookahead_min_m").as_double();
  bev_cfg.pp_lookahead_max_m = this->get_parameter("pp_lookahead_max_m").as_double();
  bev_cfg.pp_curv_ff_gain = this->get_parameter("pp_curv_ff_gain").as_double();
  bev_cfg.edge_max_dk_rate = this->get_parameter("edge_max_dk_rate").as_double();
  bev_cfg.enable_sharp_curve_agile_steer =
    this->get_parameter("enable_sharp_curve_agile_steer").as_bool();
  const bool concentric_curve_mode =
    this->get_parameter("enable_concentric_curve_mode").as_bool();
  bev_cfg.enable_concentric_curve_mode = concentric_curve_mode;
  bev_cfg.wheelbase_m = this->get_parameter("bev_wheelbase_m").as_double();
  bev_cfg.car_width_m = this->get_parameter("car_width_m").as_double();
  bev_cfg.car_length_m = this->get_parameter("car_length_m").as_double();
  bev_cfg.rear_axle_to_bumper_m = this->get_parameter("rear_axle_to_bumper_m").as_double();
  bev_cfg.kappa_max_left = this->get_parameter("bev_kappa_max_left").as_double();
  bev_cfg.kappa_max_right = this->get_parameter("bev_kappa_max_right").as_double();
  bev_cfg.max_yaw_rate = max_yaw_rate_;
  bev_cfg.control_latency_s = this->get_parameter("bev_control_latency_s").as_double();
  bev_cfg.imu_yaw_kp = this->get_parameter("bev_imu_yaw_kp").as_double();
  bev_cfg.steer_launch_v_floor = this->get_parameter("bev_steer_launch_v_floor").as_double();
  bev_cfg.border_margin_m = this->get_parameter("border_margin_m").as_double();
  bev_cfg.cone_margin_m = this->get_parameter("cone_margin_m").as_double();
  bev_cfg.no_entry_margin_m = this->get_parameter("no_entry_margin_m").as_double();
  bev_cfg.cruise_speed_mps = target_speed_;
  bev_cfg.clear_straight_speed_mps = motion_cfg.clear_straight_speed;
  bev_cfg.enable_clear_straight_boost = motion_cfg.enable_clear_path_speed;
  bev_cfg.min_speed_mps = min_speed_;
  bev_cfg.max_speed_mps = max_speed_;
  bev_cfg.max_lat_accel_mps2 = this->get_parameter("bev_max_lat_accel_mps2").as_double();
  bev_cfg.max_accel_mps2 = motion_cfg.max_accel_mps2;
  bev_cfg.max_decel_mps2 = motion_cfg.max_decel_mps2;
  bev_cfg.obstacle_speed_mps = this->get_parameter("obstacle_speed_mps").as_double();
  bev_cfg.no_entry_speed_mps = this->get_parameter("no_entry_speed_mps").as_double();
  bev_cfg.straight_obstacle_speed_mps =
    this->get_parameter("straight_obstacle_speed_mps").as_double();
  bev_cfg.enable_obs_realign_reverse =
    this->get_parameter("enable_obs_realign_reverse").as_bool();
  bev_cfg.obs_realign_trigger_dist_m =
    this->get_parameter("obs_realign_trigger_dist_m").as_double();
  bev_cfg.obs_realign_lat_margin_m =
    this->get_parameter("obs_realign_lat_margin_m").as_double();
  bev_cfg.enable_curve_cone_tactical_reverse =
    this->get_parameter("enable_curve_cone_tactical_reverse").as_bool();
  bev_cfg.curve_cone_tactical_rev_dist_m =
    this->get_parameter("curve_cone_tactical_rev_dist_m").as_double();
  bev_cfg.bev_memory_ttl_sec = this->get_parameter("bev_memory_ttl_sec").as_double();
  bev_cfg.centerline_bias = this->get_parameter("bev_centerline_bias").as_double();
  bev_cfg.rollout_horizon_m = this->get_parameter("bev_rollout_horizon_m").as_double();
  bev_cfg.forward_memory_ttl_sec = this->get_parameter("forward_memory_ttl_sec").as_double();
  bev_cfg.digit_approach_speed_mps = this->get_parameter("digit_approach_speed_mps").as_double();
  bev_cfg.digit_commit_dist_m = this->get_parameter("digit_commit_dist_m").as_double();
  bev_cfg.digit_min_confirm_obs =
    std::max(1, static_cast<int>(this->get_parameter("digit_min_confirm_obs").as_int()));
  bev_cfg.digit_pass_hold_m = this->get_parameter("digit_pass_hold_m").as_double();
  bev_cfg.digit_plateau_half_len_m = this->get_parameter("digit_plateau_half_len_m").as_double();
  bev_cfg.digit_border_margin_m = this->get_parameter("digit_border_margin_m").as_double();
  bev_cfg.digit_max_kappa = this->get_parameter("digit_max_kappa").as_double();
  bev_cfg.obs_digit_sep_m = this->get_parameter("obs_digit_sep_m").as_double();
  bev_cfg.enable_fork_digit_capture = this->get_parameter("enable_fork_digit_capture").as_bool();
  bev_cfg.fork_digit_overshoot_m = this->get_parameter("fork_digit_overshoot_m").as_double();
  bev_cfg.fork_digit_max_dist_m = this->get_parameter("fork_digit_max_dist_m").as_double();
  bev_cfg.fork_digit_max_shift_m = this->get_parameter("fork_digit_max_shift_m").as_double();
  bev_cfg.yellow_digit_gate_dist_m = this->get_parameter("yellow_digit_gate_dist_m").as_double();
  bev_cfg.fork_outer_branch = static_cast<int>(this->get_parameter("fork_outer_branch").as_int());
  bev_cfg.fork_manual_branch = static_cast<int>(this->get_parameter("fork_manual_branch").as_int());
  bev_cfg.fork_outer_time_penalty_s =
    this->get_parameter("fork_outer_time_penalty_s").as_double();
  bev_cfg.fork_min_votes = std::max(1, static_cast<int>(this->get_parameter("fork_min_votes").as_int()));
  bev_cfg.digit_min_conf = this->get_parameter("digit_min_conf").as_double();
  bev_cfg.allow_dual_digit_cover = allow_dual_digit_cover_;
  bev_cfg.max_digit_lateral_shift_m = this->get_parameter("max_digit_lateral_shift_m").as_double();
  bev_cfg.finish_min_cum_yaw_rad =
    (fg_cfg.min_cumulative_abs_yaw_rad > 0.1) ? fg_cfg.min_cumulative_abs_yaw_rad : 2.2;
  bev_cfg.finish_min_dist_m = fg_cfg.finish_min_dist_m;
  bev_cfg.finish_force_dist_m = fg_cfg.finish_force_dist_m;
  bev_cfg.yellow_rearm_dist_m = fg_cfg.rearm_travel_dist_m;
  bev_cfg.enable_anti_stall_escape = this->get_parameter("enable_anti_stall_escape").as_bool();
  enable_odom_freeze_fallback_ = this->get_parameter("enable_odom_freeze_fallback").as_bool();
  bev_cfg.enable_odom_freeze_fallback = enable_odom_freeze_fallback_;
  bev_cfg.stall_detect_sec = this->get_parameter("stall_detect_sec").as_double();
  bev_cfg.lost_escape_sec = this->get_parameter("lost_escape_sec").as_double();
  bev_cfg.escape_reverse_speed_mps = this->get_parameter("escape_reverse_speed_mps").as_double();
  bev_cfg.escape_reverse_dur_sec = this->get_parameter("escape_reverse_dur_sec").as_double();
  bev_cfg.escape_min_dur_sec = this->get_parameter("escape_min_dur_sec").as_double();
  bev_cfg.escape_reverse_kappa = this->get_parameter("escape_reverse_kappa").as_double();
  bev_cfg.max_escape_retries =
    std::max(0, static_cast<int>(this->get_parameter("max_escape_retries").as_int()));
  bev_cfg.escape_reset_arc_m = this->get_parameter("escape_reset_arc_m").as_double();
  bev_cfg.nominal_lane_width_m = this->get_parameter("default_lane_width_m").as_double();
  bev_dwa_planner_.set_config(bev_cfg);

  BevMapperConfig map_cfg{};
  map_cfg.blue_margin = img_cfg.blue_margin;
  map_cfg.lab_blue_b_max = img_cfg.lab_blue_b_max;
  map_cfg.red_h_low_1 = red_h_low_1_;
  map_cfg.red_h_high_1 = red_h_high_1_;
  map_cfg.red_h_low_2 = red_h_low_2_;
  map_cfg.red_h_high_2 = red_h_high_2_;
  map_cfg.red_s_min = red_s_min_;
  map_cfg.red_v_min = red_v_min_;
  map_cfg.no_entry_max_length_m = this->get_parameter("no_entry_max_length_m").as_double();
  map_cfg.cone_road_gate_pad_px =
    static_cast<int>(this->get_parameter("cone_road_gate_pad_px").as_int());
  bev_mapper_.set_config(map_cfg);

  EdgeLaneConfig edge_cfg{};
  edge_cfg.roi_top_ratio = roi_top_ratio_;
  edge_cfg.blue_margin = img_cfg.blue_margin;
  edge_cfg.edge_grad_thresh = static_cast<int>(this->get_parameter("edge_grad_thresh").as_int());
  edge_cfg.edge_dark_ratio = this->get_parameter("edge_dark_ratio").as_double();
  edge_cfg.glare_blue_b_minus_r =
    static_cast<int>(this->get_parameter("edge_glare_blue_b_minus_r").as_int());
  edge_cfg.glare_blue_b_minus_g =
    static_cast<int>(this->get_parameter("edge_glare_blue_b_minus_g").as_int());
  edge_cfg.glare_max_width_excess_m =
    this->get_parameter("edge_glare_max_width_excess_m").as_double();
  edge_cfg.glare_row_jump_px =
    static_cast<int>(this->get_parameter("edge_glare_row_jump_px").as_int());
  edge_cfg.nominal_lane_width_m = bev_cfg.nominal_lane_width_m;
  edge_cfg.rear_axle_to_bumper_m = bev_cfg.rear_axle_to_bumper_m;
  edge_cfg.car_width_m = bev_cfg.car_width_m;
  edge_cfg.border_margin_m = bev_cfg.border_margin_m;
  edge_cfg.cone_margin_m = bev_cfg.cone_margin_m;
  edge_cfg.no_entry_margin_m = bev_cfg.no_entry_margin_m;
  edge_cfg.cone_bypass_wall_margin_m =
    this->get_parameter("cone_bypass_wall_margin_m").as_double();
  edge_cfg.cone_curve_inside_bias_m =
    this->get_parameter("cone_curve_inside_bias_m").as_double();
  edge_cfg.cone_bypass_lead_in_m =
    this->get_parameter("cone_bypass_lead_in_m").as_double();
  edge_cfg.cone_bypass_hold_after_m =
    this->get_parameter("cone_bypass_hold_after_m").as_double();
  edge_cfg.cone_bypass_decay_rate_mps =
    this->get_parameter("cone_bypass_decay_rate_mps").as_double();
  edge_cfg.cone_min_intrusion_m =
    this->get_parameter("cone_min_intrusion_m").as_double();
  edge_cfg.enable_curve_cone_inner_guard =
    this->get_parameter("enable_curve_cone_inner_guard").as_bool();
  edge_cfg.enable_shadow_edge_guard =
    this->get_parameter("enable_shadow_edge_guard").as_bool();
  edge_cfg.enable_edge_geo_straightener =
    this->get_parameter("enable_edge_geo_straightener").as_bool();
  edge_cfg.enable_concentric_curve_mode = concentric_curve_mode;
  edge_cfg.curve_expand_gain = this->get_parameter("curve_expand_gain").as_double();
  edge_cfg.curve_expand_max_m = this->get_parameter("curve_expand_max_m").as_double();
  edge_cfg.curve_cone_ignore_margin_m =
    this->get_parameter("curve_cone_ignore_margin_m").as_double();
  edge_lane_tracker_.set_config(edge_cfg);
}

void LineFollowerNode::log_effective_parameters() const
{
  const auto & mcfg = motion_controller_.config();
  const auto & fcfg = finish_guard_.config();
  const BevDwaConfig & bevcfg = bev_dwa_planner_.config();

  RCLCPP_INFO(
    this->get_logger(),
    "[DEC] param effective #0 mode=%s lane_seg_mode=%s yellow_detect_mode=%s "
    "enable_semantic_hole_fill=%d allow_dual_digit_cover=%d "
    "target_speed=%.3f max_speed=%.2f min_speed=%.2f "
    "roi_top_ratio=%.3f roi_bottom_ratio=%.3f yellow_roi_bottom_ratio=%.3f "
    "yellow_stop_dur=%.2f yellow_brake_speed=%.3f yellow_brake_period_s=%.3f "
    "yellow_brake_pulse_s=%.3f yellow_brake_release_speed=%.3f yellow_brake_max_time_s=%.3f",
    track_mode_.c_str(), lane_seg_mode_.c_str(), yellow_detect_mode_.c_str(),
    enable_semantic_hole_fill_ ? 1 : 0,
    allow_dual_digit_cover_ ? 1 : 0,
    target_speed_, max_speed_, min_speed_,
    roi_top_ratio_, roi_bottom_ratio_, yellow_roi_bottom_ratio_,
    yellow_stop_duration_,
    yellow_brake_speed_, yellow_brake_period_s_, yellow_brake_pulse_s_,
    yellow_brake_release_speed_, yellow_brake_max_time_s_);

  RCLCPP_INFO(
    this->get_logger(),
    "[DEC] param effective #finals max_yaw_rate=%.3f "
    "yellow_roi_bottom_ratio=%.3f rear_axle_to_bumper_m=%.3f "
    "yellow_bumper_margin_m=%.3f yellow_pre_brake_dist_m=%.3f yellow_creep_speed_mps=%.3f "
    "yellow_stop_min_time=%.3f yellow_brake_decel_mps2=%.3f yellow_control_latency_s=%.3f "
    "obstacle_speed_mps=%.3f no_entry_speed_mps=%.3f "
    "border_margin_m=%.3f cone_margin_m=%.3f no_entry_margin_m=%.3f "
    "digit_min_conf=%.3f max_digit_lateral_shift_m=%.3f "
    "finish_min_dist_m=%.3f finish_force_dist_m=%.3f odom_scale_factor=%.3f "
    "use_homography=%d yellow_require_odom_still=%d lost_line_safe_mode=%d "
    "enable_cv_red_fallback=%d red_cone_area_ratio_threshold=%.5f red_hsv=[%d..%d,%d..%d,s>=%d,v>=%d] "
    "yellow_final_ramp_dist_m=%.3f yellow_final_creep_speed_mps=%.3f "
    "voltage_decel_slope=%.3f enable_brake_adaptation=%d crc_yellow_pad_y_px=%.1f "
    "enable_sqrt_brake_envelope=%d enable_closed_loop_brake=%d "
    "brake_damping_gain=%.2f brake_zero_cutoff_mps=%.3f "
    "enable_clear_path_speed=%d clear_straight_speed=%.2f "
    "max_accel_mps2=%.2f max_decel_mps2=%.2f",
    mcfg.max_yaw_rate,
    yellow_roi_bottom_ratio_, bevcfg.rear_axle_to_bumper_m,
    fcfg.bumper_margin_m, fcfg.pre_brake_dist_m, fcfg.creep_speed_mps,
    yellow_stop_min_time_, fcfg.brake_decel_mps2, fcfg.control_latency_s,
    bevcfg.obstacle_speed_mps, bevcfg.no_entry_speed_mps,
    bevcfg.border_margin_m, bevcfg.cone_margin_m, bevcfg.no_entry_margin_m,
    bevcfg.digit_min_conf, bevcfg.max_digit_lateral_shift_m,
    fcfg.finish_min_dist_m, fcfg.finish_force_dist_m, fcfg.odom_scale_factor,
    use_homography_ ? 1 : 0,
    yellow_require_odom_still_ ? 1 : 0,
    mcfg.lost_line_safe_mode ? 1 : 0,
    enable_cv_red_fallback_ ? 1 : 0,
    red_cone_area_ratio_threshold_,
    red_h_low_1_, red_h_high_1_, red_h_low_2_, red_h_high_2_, red_s_min_, red_v_min_,
    fcfg.yellow_final_ramp_dist_m, fcfg.yellow_final_creep_speed_mps,
    fcfg.voltage_decel_slope,
    fcfg.enable_brake_adaptation ? 1 : 0,
    crc_yellow_pad_y_px_,
    fcfg.enable_sqrt_brake_envelope ? 1 : 0,
    fcfg.enable_closed_loop_brake ? 1 : 0,
    fcfg.brake_damping_gain,
    fcfg.brake_zero_cutoff_mps,
    mcfg.enable_clear_path_speed ? 1 : 0,
    mcfg.clear_straight_speed,
    mcfg.max_accel_mps2,
    mcfg.max_decel_mps2);

  RCLCPP_INFO(
    this->get_logger(),
    "[DEC] param effective #bev "
    "ctrl_mode=%s pp_ld=[%.2f,%.2f,ff=%.2f] edge=[g=%d,r=%.2f] "
    "target_speed=%.2f max_yaw_rate=%.2f bev_max_lat_accel_mps2=%.2f "
    "bev_control_latency_s=%.3f bev_rollout_horizon_m=%.2f bev_imu_yaw_kp=%.2f "
    "enable_clear_path_speed=%d clear_straight_speed=%.2f "
    "border_margin_m=%.3f cone_margin_m=%.3f no_entry_margin_m=%.3f "
    "bev_centerline_bias=%.2f "
    "obstacle_speed_mps=%.2f no_entry_speed_mps=%.2f bev_memory_ttl_sec=%.2f "
    "detection_timeout_sec=%.2f "
    "bev_wheelbase_m=%.4f bev_kappa_max_left=%.2f bev_kappa_max_right=%.2f "
    "bev_steer_launch_v_floor=%.2f car_width_m=%.3f car_length_m=%.3f "
    "rear_axle_to_bumper_m=%.3f max_accel_mps2=%.2f max_decel_mps2=%.2f "
    "max_speed=%.2f min_speed=%.2f enable_anti_stall_escape=%d "
    "finish_min_cum_yaw_rad=%.2f finish_force_dist_m=%.2f brake_min_cmd_mps=%.2f "
    "imu_topic=%s edge_max_dk=%.1f fk_shift=%.2f yel_dig_gate=%.2f cone_pad=%d",
    bevcfg.steering_controller_mode.c_str(), bevcfg.pp_lookahead_base_m,
    bevcfg.pp_lookahead_speed_gain, bevcfg.pp_curv_ff_gain,
    edge_lane_tracker_.config().edge_grad_thresh,
    edge_lane_tracker_.config().edge_dark_ratio,
    target_speed_, max_yaw_rate_, bevcfg.max_lat_accel_mps2,
    bevcfg.control_latency_s, bevcfg.rollout_horizon_m, bevcfg.imu_yaw_kp,
    mcfg.enable_clear_path_speed ? 1 : 0, mcfg.clear_straight_speed,
    bevcfg.border_margin_m, bevcfg.cone_margin_m, bevcfg.no_entry_margin_m,
    bevcfg.centerline_bias,
    bevcfg.obstacle_speed_mps, bevcfg.no_entry_speed_mps, bevcfg.bev_memory_ttl_sec,
    detection_timeout_sec_,
    bevcfg.wheelbase_m, bevcfg.kappa_max_left, bevcfg.kappa_max_right,
    bevcfg.steer_launch_v_floor, bevcfg.car_width_m, bevcfg.car_length_m,
    bevcfg.rear_axle_to_bumper_m, mcfg.max_accel_mps2, mcfg.max_decel_mps2,
    max_speed_, min_speed_, bevcfg.enable_anti_stall_escape ? 1 : 0,
    bevcfg.finish_min_cum_yaw_rad, bevcfg.finish_force_dist_m, fcfg.brake_min_cmd_mps,
    imu_topic_.c_str(), bevcfg.edge_max_dk_rate, bevcfg.fork_digit_max_shift_m,
    bevcfg.yellow_digit_gate_dist_m, bev_mapper_.config().cone_road_gate_pad_px);

  const auto & ecfg = edge_lane_tracker_.config();
  RCLCPP_INFO(
    this->get_logger(),
    "[DEC] param effective #edge "
    "pp_lookahead_base_m=%.3f pp_lookahead_speed_gain=%.3f pp_curv_ff_gain=%.3f edge_max_dk_rate=%.2f "
    "straight_obstacle_speed_mps=%.3f enable_obs_realign_reverse=%d "
    "obs_realign_trigger_dist_m=%.3f obs_realign_lat_margin_m=%.4f "
    "enable_curve_cone_tactical_reverse=%d curve_cone_tactical_rev_dist_m=%.3f "
    "enable_curve_cone_inner_guard=%d enable_sharp_curve_agile_steer=%d "
    "enable_concentric_curve_mode=%d curve_expand_gain=%.3f curve_expand_max_m=%.3f "
    "curve_cone_ignore_margin_m=%.3f "
    "enable_shadow_edge_guard=%d enable_edge_geo_straightener=%d enable_odom_freeze_fallback=%d "
    "edge_glare_b_minus_r=%d edge_glare_b_minus_g=%d "
    "cone_bypass_wall_margin_m=%.4f cone_curve_inside_bias_m=%.3f "
    "cone_bypass_lead_in_m=%.3f cone_bypass_hold_after_m=%.3f cone_min_intrusion_m=%.4f "
    "enable_fork_digit_capture=%d fork_digit_overshoot_m=%.3f "
    "fork_digit_max_dist_m=%.3f fork_digit_max_shift_m=%.3f "
    "digit_pass_hold_m=%.3f digit_approach_speed_mps=%.3f "
    "digit_commit_dist_m=%.3f digit_min_confirm_obs=%d "
    "fork_min_votes=%d fork_outer_branch=%d fork_manual_branch=%d fork_outer_time_penalty_s=%.2f",
    bevcfg.pp_lookahead_base_m, bevcfg.pp_lookahead_speed_gain, bevcfg.pp_curv_ff_gain, bevcfg.edge_max_dk_rate,
    bevcfg.straight_obstacle_speed_mps, bevcfg.enable_obs_realign_reverse ? 1 : 0,
    bevcfg.obs_realign_trigger_dist_m, bevcfg.obs_realign_lat_margin_m,
    bevcfg.enable_curve_cone_tactical_reverse ? 1 : 0, bevcfg.curve_cone_tactical_rev_dist_m,
    ecfg.enable_curve_cone_inner_guard ? 1 : 0, bevcfg.enable_sharp_curve_agile_steer ? 1 : 0,
    ecfg.enable_concentric_curve_mode ? 1 : 0, ecfg.curve_expand_gain, ecfg.curve_expand_max_m,
    ecfg.curve_cone_ignore_margin_m,
    ecfg.enable_shadow_edge_guard ? 1 : 0, ecfg.enable_edge_geo_straightener ? 1 : 0,
    bevcfg.enable_odom_freeze_fallback ? 1 : 0,
    ecfg.glare_blue_b_minus_r, ecfg.glare_blue_b_minus_g,
    ecfg.cone_bypass_wall_margin_m, ecfg.cone_curve_inside_bias_m,
    ecfg.cone_bypass_lead_in_m, ecfg.cone_bypass_hold_after_m, ecfg.cone_min_intrusion_m,
    bevcfg.enable_fork_digit_capture ? 1 : 0, bevcfg.fork_digit_overshoot_m,
    bevcfg.fork_digit_max_dist_m, bevcfg.fork_digit_max_shift_m,
    bevcfg.digit_pass_hold_m, bevcfg.digit_approach_speed_mps,
    bevcfg.digit_commit_dist_m, bevcfg.digit_min_confirm_obs,
    bevcfg.fork_min_votes, bevcfg.fork_outer_branch, bevcfg.fork_manual_branch, bevcfg.fork_outer_time_penalty_s);
}

bool LineFollowerNode::brake_pulse_on(double elapsed_s) const
{
  if (yellow_brake_period_s_ <= 1e-3 ||
    yellow_brake_pulse_s_ <= 0.0 ||
    yellow_brake_pulse_s_ >= yellow_brake_period_s_)
  {
    return true;
  }
  return std::fmod(elapsed_s, yellow_brake_period_s_) < yellow_brake_pulse_s_;
}

void LineFollowerNode::publish_segment_info(bool force)
{
  if (!segment_pub_) {
    return;
  }
  const auto now = this->now();
  if (!force && (now - last_segment_pub_time_).seconds() < 1.0) {
    return;
  }
  last_segment_pub_time_ = now;

  char buf[160];
  const int rep_branch = bev_dwa_planner_.committed_branch();
  std::snprintf(
    buf, sizeof(buf), "mode=finals s=%.2f count=%d branch=%d final=%d",
    finish_guard_.total_arc_m(),
    track_state_machine_.state().yellow_line_detection_count,
    rep_branch,
    track_state_machine_.state().permanent_stop ? 1 : 0);

  std_msgs::msg::String msg;
  msg.data = buf;
  segment_pub_->publish(msg);
}

void LineFollowerNode::setup_interfaces()
{
  cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
  stop_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(stop_cmd_topic_, 10);
  state_pub_ = this->create_publisher<std_msgs::msg::String>(line_state_topic_, 10);
  segment_pub_ = this->create_publisher<std_msgs::msg::String>(segment_topic_, 10);
  segment_timer_ = this->create_wall_timer(
    std::chrono::milliseconds(500),
    [this]() {publish_segment_info(false);});

  // BEST_EFFORT + depth=1 avoids FastDDS RELIABLE 2s HEARTBEAT/GAP retransmission stalls
  // on 30fps 921KB /image_raw frames and always processes the freshest camera frame.
  rmw_qos_profile_t img_sub_qos = rmw_qos_profile_sensor_data;
  img_sub_qos.depth = 1;
  image_sub_ = image_transport::create_subscription(
    this,
    image_topic_,
    std::bind(&LineFollowerNode::image_callback, this, std::placeholders::_1),
    "raw",
    img_sub_qos);

  start_sub_ = this->create_subscription<std_msgs::msg::Bool>(
    start_topic_, 10, std::bind(&LineFollowerNode::start_callback, this, std::placeholders::_1));

  odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
    odom_topic_, rclcpp::QoS(1), std::bind(&LineFollowerNode::odom_callback, this, std::placeholders::_1));

  if (!ekf_odom_topic_.empty() && ekf_odom_topic_ != odom_topic_) {
    ekf_odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      ekf_odom_topic_, rclcpp::QoS(1),
      std::bind(&LineFollowerNode::ekf_odom_callback, this, std::placeholders::_1));
  }

  if (!imu_topic_.empty()) {
    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
      imu_topic_, rclcpp::QoS(5).best_effort(),
      std::bind(&LineFollowerNode::imu_callback, this, std::placeholders::_1));
  }

  if (!detection_topic_.empty()) {
    detection_sub_ = this->create_subscription<ai_msgs::msg::PerceptionTargets>(
      detection_topic_, rclcpp::QoS(1).best_effort(),
      std::bind(&LineFollowerNode::detection_callback, this, std::placeholders::_1));
  }

  if (!voltage_topic_.empty()) {
    voltage_sub_ = this->create_subscription<std_msgs::msg::Float32>(
      voltage_topic_, 10,
      std::bind(&LineFollowerNode::voltage_callback, this, std::placeholders::_1));
  }

  if (publish_debug_image_) {
    rmw_qos_profile_t dbg_pub_qos = rmw_qos_profile_default;
    dbg_pub_qos.depth = 2;
    debug_pub_ = image_transport::create_publisher(this, debug_image_topic_, dbg_pub_qos);
    debug_enabled_ = true;
  }
}

void LineFollowerNode::odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  const auto now = this->now();
  const double now_sec = now.seconds();
  track_state_machine_.update_odom(msg->twist.twist.linear.x, now_sec);

  const double yaw = quat_to_yaw(
    msg->pose.pose.orientation.x,
    msg->pose.pose.orientation.y,
    msg->pose.pose.orientation.z,
    msg->pose.pose.orientation.w);

  odom_pose_.valid = true;
  odom_pose_.x = msg->pose.pose.position.x;
  odom_pose_.y = msg->pose.pose.position.y;
  odom_pose_.yaw = yaw;
  odom_pose_.linear_v = msg->twist.twist.linear.x;
  odom_pose_.angular_w = msg->twist.twist.angular.z;
  odom_pose_.stamp_sec = now_sec;
  odom_pose_.source_id = 2;  // Task1: tag raw /odom for cross-source detection in planner

  double dyaw = 0.0;
  if (last_odom_yaw_valid_) {
    dyaw = wrap_angle_rad(yaw - last_odom_yaw_);
  }
  last_odom_yaw_ = yaw;
  last_odom_yaw_valid_ = true;

  if (odom_arc_valid_ && start_enabled_ && std::abs(msg->twist.twist.linear.x) >= 0.015) {
    const double dt = (now - last_odom_time_).seconds();
    if (dt > 0.0 && dt < 0.2) {
      // Update FinishGuard from /odom only when /odom_combined is not actively updating
      const bool ekf_active = ekf_pose_seen_ && ((now - last_ekf_odom_time_).seconds() < 0.9);
      if (!ekf_active) {
        const double ds_fwd = std::max(0.0, msg->twist.twist.linear.x) * dt;
        finish_guard_.update_motion(ds_fwd, dyaw);
      }
    }
  }
  last_odom_time_ = now;
  odom_arc_valid_ = true;
}

void LineFollowerNode::ekf_odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  const auto now = this->now();
  const double now_sec = now.seconds();

  const double yaw = quat_to_yaw(
    msg->pose.pose.orientation.x,
    msg->pose.pose.orientation.y,
    msg->pose.pose.orientation.z,
    msg->pose.pose.orientation.w);

  const double prev_x = ekf_pose_.x;
  const double prev_y = ekf_pose_.y;
  const bool had_prev = ekf_pose_seen_;

  ekf_pose_.valid = true;
  ekf_pose_.x = msg->pose.pose.position.x;
  ekf_pose_.y = msg->pose.pose.position.y;
  ekf_pose_.yaw = yaw;
  ekf_pose_.linear_v = msg->twist.twist.linear.x;
  ekf_pose_.angular_w = msg->twist.twist.angular.z;
  ekf_pose_.stamp_sec = now_sec;
  ekf_pose_.source_id = 1;  // Task1: tag /odom_combined for cross-source detection in planner

  double dyaw = 0.0;
  if (last_ekf_yaw_valid_) {
    dyaw = wrap_angle_rad(yaw - last_ekf_yaw_);
  }
  last_ekf_yaw_ = yaw;
  last_ekf_yaw_valid_ = true;

  // B7: Gate on start_enabled_ & non-trivial speed, and forward-project displacement onto heading
  if (had_prev && start_enabled_ && std::abs(ekf_pose_.linear_v) >= 0.015) {
    const double dt = (now - last_ekf_odom_time_).seconds();
    if (dt > 0.0 && dt < 0.25) {
      const double dx = ekf_pose_.x - prev_x;
      const double dy = ekf_pose_.y - prev_y;
      const double ds_pos = std::hypot(dx, dy);
      const double ds_fwd = (ds_pos > 1e-4 && ds_pos < 0.5) ?
        (dx * std::cos(yaw) + dy * std::sin(yaw)) :
        (std::max(0.0, ekf_pose_.linear_v) * dt);
      finish_guard_.update_motion(ds_fwd, dyaw);
    }
  }

  // Fallback standstill update if raw /odom hasn't been heard recently
  if (!odom_arc_valid_ || (now - last_odom_time_).seconds() > 0.35) {
    track_state_machine_.update_odom(msg->twist.twist.linear.x, now_sec);
  }

  ekf_pose_seen_ = true;
  last_ekf_odom_time_ = now;
}

void LineFollowerNode::imu_callback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
  if (!msg || !std::isfinite(msg->angular_velocity.z)) {
    return;
  }
  latest_imu_gyro_z_ = static_cast<double>(msg->angular_velocity.z);
  last_imu_time_ = this->now();
  imu_seen_ = true;
}

void LineFollowerNode::detection_callback(
  const ai_msgs::msg::PerceptionTargets::SharedPtr msg)
{
  if (!msg) {
    return;
  }

  std::vector<RawYoloBox> boxes;
  for (const auto & target : msg->targets) {
    const int tid = static_cast<int>(target.track_id);
    for (const auto & roi : target.rois) {
      if (roi.rect.width == 0U || roi.rect.height == 0U) {
        continue;
      }
      int digit = 0;
      const SemanticObjectType type = classify_detection_label(roi.type, digit);
      if (type == SemanticObjectType::UNKNOWN) {
        continue;
      }
      RawYoloBox box{};
      box.type = type;
      box.digit = digit;
      box.label = roi.type;
      box.confidence = static_cast<double>(roi.confidence);
      box.bbox_img = cv::Rect(
        static_cast<int>(roi.rect.x_offset),
        static_cast<int>(roi.rect.y_offset),
        static_cast<int>(roi.rect.width),
        static_cast<int>(roi.rect.height));
      box.track_id = tid;
      boxes.push_back(box);
    }
  }

  const double recv_sec = this->now().seconds();
  double cap_sec = static_cast<double>(msg->header.stamp.sec) +
    static_cast<double>(msg->header.stamp.nanosec) * 1e-9;
  if (!std::isfinite(cap_sec) || cap_sec <= 1.0 || std::abs(recv_sec - cap_sec) > 60.0) {
    cap_sec = recv_sec;
  }
  latest_raw_boxes_ = std::move(boxes);
  latest_det_stamp_sec_ = recv_sec;
  latest_det_capture_sec_ = cap_sec;
  latest_det_seq_++;
}

void LineFollowerNode::voltage_callback(const std_msgs::msg::Float32::SharedPtr msg)
{
  if (!msg) {
    return;
  }
  finish_guard_.update_battery_voltage(
    static_cast<double>(msg->data), this->now().seconds());
}

void LineFollowerNode::start_callback(const std_msgs::msg::Bool::SharedPtr msg)
{
  const bool new_state = msg->data;

  if (new_state == start_enabled_) {
    return;
  }

  const bool old_state = start_enabled_;
  const auto now = this->now();

  if (!old_state && new_state) {
    track_state_machine_.reset(now.seconds());
    curve_assist_ = CurveAssistState{};
    motion_state_ = MotionState{};
    motion_controller_.reset();
    yellow_brake_active_ = false;

    finish_guard_.reset();
    VehiclePose2D start_p = ekf_pose_seen_ ? ekf_pose_ : odom_pose_;
    if (imu_seen_ && (now - last_imu_time_).seconds() < 0.25) {
      start_p.has_raw_imu_gyro = true;
      start_p.raw_imu_gyro_z = latest_imu_gyro_z_;
    }
    bev_dwa_planner_.reset(now.seconds(), start_p);
    edge_lane_tracker_.reset();
    consumed_det_seq_ = latest_det_seq_;
    last_edge_track_sec_ = -1e9;
    last_ctrl_mode_tag_.clear();
    last_ctrl_branch_ = 0;
    last_ctrl_log_sec_ = -1e9;
    last_bev_summary_sec_ = -1e9;
    yellow_brake_measure_pending_ = false;
    yellow_brake_entry_speed_mps_ = 0.0;
    yellow_brake_start_arc_m_ = 0.0;

    RCLCPP_INFO(
      this->get_logger(),
      "New lap reset: yellow count=0, permanent stop cleared, finals guard/memory reset.");

    publish_segment_info(true);
  }

  start_enabled_ = new_state;

  if (!start_enabled_) {
    curve_assist_ = CurveAssistState{};
    last_finish_arc_at_step_ = -1.0;
    motion_controller_.reset();
    yellow_brake_active_ = false;
    bev_dwa_planner_.reset_preflight();
    preflight_logged_ = false;
  }

  RCLCPP_INFO(
    this->get_logger(),
    "Start signal changed: %s -> %s",
    old_state ? "true" : "false",
    start_enabled_ ? "true" : "false");
}

void LineFollowerNode::image_callback(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
{
  cv::Mat frame_bgr;
  try {
    frame_bgr = cv_bridge::toCvShare(msg, "bgr8")->image.clone();
  } catch (const cv_bridge::Exception & e) {
    RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
    return;
  }

  // B4: Re-sync parameters only when updated dynamically via ROS2 parameter service
  if (params_dirty_.exchange(false, std::memory_order_acq_rel)) {
    sync_runtime_parameters();
  }

  const auto now = this->now();
  const double now_sec = now.seconds();

  // Collect fresh YOLO boxes for semantic hole-filling, yellow hybrid, and digit blue-mask exemption
  std::vector<cv::Rect> fill_white_rects;
  std::vector<cv::Rect> yolo_yellow_rects;
  std::vector<cv::Rect> digit_exempt_rects;
  std::vector<DebugDetectionBox> debug_boxes;

  const double det_ref_sec = (latest_det_capture_sec_ > -1e8) ?
    latest_det_capture_sec_ : latest_det_stamp_sec_;
  const bool dets_fresh = (now_sec - det_ref_sec) <= detection_timeout_sec_;
  if (dets_fresh) {
    for (const auto & box : latest_raw_boxes_) {
      if (box.type == SemanticObjectType::BONUS_DIGIT) {
        digit_exempt_rects.push_back(box.bbox_img);
      }
      if (box.type == SemanticObjectType::BONUS_DIGIT ||
        box.type == SemanticObjectType::YELLOW_STOP_LINE)
      {
        if (enable_semantic_hole_fill_) {
          fill_white_rects.push_back(box.bbox_img);
        }
      }
      if (box.type == SemanticObjectType::YELLOW_STOP_LINE) {
        yolo_yellow_rects.push_back(box.bbox_img);
      }
    }
  }

  const int active_branch = bev_dwa_planner_.committed_branch();

  auto result_opt = process_image(frame_bgr, fill_white_rects, yolo_yellow_rects, active_branch);

  FinalsDebugOverlay finals_overlay{};
  finals_overlay.enabled = true;
  finals_overlay.lane_seg_mode = lane_seg_mode_;
  finals_overlay.detections = debug_boxes;

  const bool ekf_fresh_now = ekf_pose_seen_ && ((now - last_ekf_odom_time_).seconds() < 0.9);
  VehiclePose2D active_pose_now = ekf_fresh_now ? ekf_pose_ : odom_pose_;
  if (imu_seen_ && (now - last_imu_time_).seconds() < 0.25) {
    active_pose_now.has_raw_imu_gyro = true;
    active_pose_now.raw_imu_gyro_z = latest_imu_gyro_z_;
  }
  const double edge_dt_sec = (last_edge_track_sec_ > -1e8) ?
    std::clamp(now_sec - last_edge_track_sec_, 0.015, 0.15) : 0.05;
  last_edge_track_sec_ = now_sec;
  const bool use_edge_arc = (bev_dwa_planner_.config().steering_controller_mode == "edge_arc");

  bool raw_yellow_detected = result_opt && result_opt->yellow_line_detected;
  bool yellow_dist_valid = false;
  double yellow_d_bumper_m = 0.0;
  double yellow_y_lat_m = 0.0;
  if (raw_yellow_detected && result_opt && result_opt->yellow_is_geometric) {
    const double max_v_px = static_cast<double>(std::max(0, frame_bgr.rows - 1));
    const double v_yellow_bot = std::clamp(
      result_opt->yellow_bottom_y_full + crc_yellow_pad_y_px_, 0.0, max_v_px);
    yellow_dist_valid = ground_projector_.pixel_to_ground(
      result_opt->yellow_center_x_full, v_yellow_bot, yellow_d_bumper_m, yellow_y_lat_m);
  }

  std::vector<BevRedOverlayBox> bev_red_boxes;
  EdgeLaneResult edge_res{};
  std::vector<EdgeObstacleBox> edge_obstacles;

  if (use_edge_arc) {
    if (start_enabled_) {
      bev_dwa_planner_.begin_edge_frame(active_pose_now, now_sec);
    }
    std::vector<EdgeImgBox> edge_exempt;
    edge_exempt.reserve(digit_exempt_rects.size());
    for (const auto & r : digit_exempt_rects) {
      edge_exempt.push_back(EdgeImgBox{r.x, r.y, r.width, r.height});
    }

    const int e_branch = bev_dwa_planner_.active_branch_bias();
    const bool e_t_turn = bev_dwa_planner_.is_t_right_turn_phase();
    bool c_goal_act = false;
    double c_goal_loc = 0.0;
    bool c_forb_rev = false;
    double c_rev_loc = kPi;
    bev_dwa_planner_.get_edge_compass_hints(c_goal_act, c_goal_loc, c_forb_rev, c_rev_loc);
    edge_res = edge_lane_tracker_.track(
      frame_bgr.data,
      frame_bgr.cols,
      frame_bgr.rows,
      static_cast<int>(frame_bgr.step),
      ground_projector_,
      edge_exempt,
      EdgeYellowCue{},
      edge_obstacles,
      e_branch,
      e_t_turn,
      edge_dt_sec,
      /*finalize_obstacles=*/false,
      c_goal_act,
      c_goal_loc,
      c_forb_rev,
      c_rev_loc);

    // Strict yellow stop-line gate: evaluate in_road_ratio on actual yellow pixels (diagonal-safe!)
    // AND match 33x2cm ground geometry with close-range / diagonal tolerance
    if (raw_yellow_detected && result_opt && result_opt->yellow_is_geometric && edge_res.valid) {
      const cv::Rect yb = result_opt->yellow_bbox_full &
        cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);
      int yellow_px = 0;
      int yellow_in_road_px = 0;
      int rect_in_road_px = 0;
      int rect_sample_px = 0;
      if (yb.width > 0 && yb.height > 0) {
        cv::Mat yb_hsv;
        cv::cvtColor(frame_bgr(yb), yb_hsv, cv::COLOR_BGR2HSV);
        for (int py = 0; py < yb.height; py += 2) {
          const cv::Vec3b * hsv_row = yb_hsv.ptr<cv::Vec3b>(py);
          for (int px = 0; px < yb.width; px += 2) {
            const int gx = yb.x + px;
            const int gy = yb.y + py;
            const bool on_road = edge_res.is_pixel_on_road(gx, gy, 10);
            rect_sample_px++;
            if (on_road) {
              rect_in_road_px++;
            }
            const cv::Vec3b & hsv = hsv_row[px];
            if (hsv[0] >= yellow_h_low_ && hsv[0] <= yellow_h_high_ &&
              hsv[1] >= yellow_s_min_ && hsv[2] >= yellow_v_min_)
            {
              yellow_px++;
              if (on_road) {
                yellow_in_road_px++;
              }
            }
          }
        }
      }
      const double in_road_ratio = (yellow_px >= 10) ?
        (static_cast<double>(yellow_in_road_px) / static_cast<double>(yellow_px)) :
        ((rect_sample_px > 0) ?
          (static_cast<double>(rect_in_road_px) / static_cast<double>(rect_sample_px)) : 0.0);
      double ground_w = 0.0;
      double ground_depth = 0.0;
      double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0, dt_m = 0.0, yt_m = 0.0;
      const double max_v_px = static_cast<double>(std::max(0, frame_bgr.rows - 1));
      const double v_bot = std::clamp(result_opt->yellow_bottom_y_full + crc_yellow_pad_y_px_, 0.0, max_v_px);
      if (yb.width > 1 &&
        ground_projector_.pixel_to_ground(static_cast<double>(yb.x), v_bot, dl, yl) &&
        ground_projector_.pixel_to_ground(static_cast<double>(yb.x + yb.width - 1), v_bot, dr, yr))
      {
        ground_w = std::abs(yl - yr);
      }
      if (ground_projector_.pixel_to_ground(
          result_opt->yellow_center_x_full, static_cast<double>(yb.y), dt_m, yt_m) &&
        yellow_dist_valid)
      {
        ground_depth = dt_m - yellow_d_bumper_m;
      }
      const double min_gw = (yellow_d_bumper_m < 0.28) ? 0.10 : 0.16;
      const double bbox_fill = (rect_sample_px > 0 && yellow_px > 0) ?
        (static_cast<double>(yellow_px) / static_cast<double>(rect_sample_px)) : 1.0;
      const double max_gd = (bbox_fill < 0.55) ? 0.50 : 0.34;
      const bool valid_yellow_rect =
        (in_road_ratio >= 0.50) && yellow_dist_valid &&
        (yellow_d_bumper_m >= -0.04) && (yellow_d_bumper_m <= 1.05) &&
        (ground_w >= min_gw && ground_w <= 0.68) &&
        (ground_depth >= -0.02 && ground_depth <= max_gd);
      if (!valid_yellow_rect) {
        raw_yellow_detected = false;
        yellow_dist_valid = false;
        result_opt->yellow_line_detected = false;
        result_opt->yellow_is_geometric = false;
      } else {
        EdgeYellowCue ycue{};
        ycue.detected = true;
        ycue.bbox = EdgeImgBox{yb.x, yb.y, yb.width, yb.height};
        ycue.d_bumper_m = yellow_d_bumper_m;
        edge_lane_tracker_.evaluate_and_truncate_dead_end_yellow(
          frame_bgr.data, frame_bgr.cols, frame_bgr.rows,
          static_cast<int>(frame_bgr.step), ycue, ground_projector_, edge_res);
      }
    }

    if (edge_res.valid) {
      const int r_top = result_opt ? result_opt->roi_top :
        std::clamp(static_cast<int>(frame_bgr.rows * (1.0 - roi_top_ratio_)), 0, frame_bgr.rows - 1);
      const int span_h = frame_bgr.rows - r_top;
      if (span_h > 0) {
        cv::Mat edge_road_span(span_h, frame_bgr.cols, CV_8UC1, cv::Scalar(0));
        for (int vy = 0; vy < span_h; ++vy) {
          const int v = r_top + vy;
          const int u0 = edge_res.row_u_min[static_cast<size_t>(v)];
          const int u1 = edge_res.row_u_max[static_cast<size_t>(v)];
          if (u0 >= 0 && u1 >= u0 && u1 < frame_bgr.cols) {
            uint8_t * row_p = edge_road_span.ptr<uint8_t>(vy);
            std::memset(row_p + u0, 255, static_cast<size_t>(u1 - u0 + 1));
          }
        }
        bev_mapper_.set_external_road_span(edge_road_span, r_top);
        std::vector<cv::Rect> red_digit_exempt;
        if (dets_fresh) {
          for (const auto & box : latest_raw_boxes_) {
            if (box.type != SemanticObjectType::BONUS_DIGIT) {
              continue;
            }
            if (box.digit == 1 && box.confidence < 0.55) {
              continue;  // Guard against vertical red no-entry bars misread as low-conf '1'
            }
            double dd = 0.0, yy = 0.0;
            if (bev_mapper_.validate_yolo_digit(frame_bgr, box.bbox_img, ground_projector_, dd, yy)) {
              red_digit_exempt.push_back(box.bbox_img);
            }
          }
        }
        if (enable_cv_red_fallback_) {
          bev_mapper_.extract_red_obstacles_with_mask(
            frame_bgr, edge_road_span, r_top, ground_projector_, edge_obstacles, bev_red_boxes,
            red_digit_exempt);
        }
      }
      if (start_enabled_) {
        bev_dwa_planner_.update_ego_obstacle_queue(edge_obstacles, edge_res.kappa_road, edge_res);
        const std::vector<EdgeObstacleBox> active_obs = bev_dwa_planner_.active_ego_obstacles();
        edge_lane_tracker_.apply_red_obstacles(active_obs, ground_projector_, edge_dt_sec, edge_res);
        edge_obstacles = active_obs;
      } else {
        edge_lane_tracker_.apply_red_obstacles(edge_obstacles, ground_projector_, edge_dt_sec, edge_res);
      }
    }

    finals_overlay.edge_arc_mode = true;
    finals_overlay.edge_left_px.reserve(edge_res.left_edge_px.size());
    for (const auto & p : edge_res.left_edge_px) {
      finals_overlay.edge_left_px.emplace_back(p.u, p.v);
    }
    finals_overlay.edge_right_px.reserve(edge_res.right_edge_px.size());
    for (const auto & p : edge_res.right_edge_px) {
      finals_overlay.edge_right_px.emplace_back(p.u, p.v);
    }
    finals_overlay.edge_center_px.reserve(edge_res.center_px.size());
    for (const auto & p : edge_res.center_px) {
      finals_overlay.edge_center_px.emplace_back(p.u, p.v);
    }
  }

  if (!start_enabled_) {
    curve_assist_ = CurveAssistState{};
    last_finish_arc_at_step_ = -1.0;

    if (result_opt) {
      if (use_edge_arc) {
        bev_dwa_planner_.update_standstill_check_from_edge(edge_res, active_pose_now);
      }
      const auto & pf = bev_dwa_planner_.preflight_status();
      if (pf.checked && !preflight_logged_) {
        preflight_logged_ = true;
        RCLCPP_INFO(
          this->get_logger(),
          "[DEC] preflight ok=%d width=%.3fm center=%+.3fm angle=%+.1fdeg gyro_bias=%+.4f warn=%s",
          pf.homography_ok ? 1 : 0,
          pf.measured_lane_width_m,
          pf.measured_center_y_m,
          pf.measured_edge_angle_deg,
          pf.gyro_bias_rps,
          pf.warning_msg.empty() ? "none" : pf.warning_msg.c_str());
      }
      finals_overlay.preflight_warning = pf.warning_msg;
      BevDwaPlanResult idle_plan{};
      idle_plan.measured_lane_width_m = pf.measured_lane_width_m;
      finals_overlay.bev_inset_bgr = BevMapper::render_edge_arc_inset(
        edge_res, edge_obstacles, idle_plan, pf, false, 0.0, 210);
      finals_overlay.active_mode_tag = "edge_standby";
    }

    if (!waiting_log_initialized_) {
      waiting_log_initialized_ = true;
      last_waiting_log_time_ = now;
    } else if ((now - last_waiting_log_time_).seconds() > 2.0) {
      RCLCPP_INFO(this->get_logger(), "Line follower is not started, waiting for start signal...");
      last_waiting_log_time_ = now;
    }

    if (result_opt && debug_enabled_) {
      publish_debug_image(msg, frame_bgr, *result_opt, finals_overlay);
    }

    // Standby uses /cmd_vel_follower=0 (never locks /cmd_vel_stop for 0.5s on start!)
    publish_cmd_vel(0.0, 0.0, false);
    return;
  }

  // ============================================================
  // FIRST-PRINCIPLES BEV + TOPOLOGY COMPASS + 2-STAGE LATTICE PIPELINE
  // ============================================================
  {
    // 1) Physical pixel & ground-size validation of YOLO BONUS_DIGIT boxes
    //    (100% immune to red-stripe='1' & blue-border='6'/'2' false positives!)
    std::vector<GroundDetection> bev_valid_digits;
    std::vector<DebugDetectionBox> bev_debug_boxes;
    const bool new_det_packet = (latest_det_seq_ != consumed_det_seq_);
    if (dets_fresh) {
      for (const auto & box : latest_raw_boxes_) {
        if (box.type != SemanticObjectType::BONUS_DIGIT) {
          continue;
        }
        double d_m = 0.0;
        double y_m = 0.0;
        if (bev_mapper_.validate_yolo_digit(
            frame_bgr, box.bbox_img, ground_projector_, d_m, y_m, bev_red_boxes)) {
          if (new_det_packet) {
            GroundDetection gd{};
            gd.type = SemanticObjectType::BONUS_DIGIT;
            gd.digit = box.digit;
            gd.confidence = box.confidence;
            gd.d_bumper_m = d_m;
            gd.y_lat_m = y_m;
            gd.track_id = box.track_id;
            gd.stamp_sec = det_ref_sec;
            bev_valid_digits.push_back(gd);
          }

          DebugDetectionBox dbox{};
          dbox.bbox_img = box.bbox_img;
          dbox.label = box.label;
          dbox.confidence = box.confidence;
          dbox.d_bumper_m = d_m;
          dbox.y_lat_m = y_m;
          dbox.is_digit = true;
          bev_debug_boxes.push_back(dbox);
        }
      }
      if (new_det_packet) {
        consumed_det_seq_ = latest_det_seq_;
      }
    }
    for (const auto & rb : bev_red_boxes) {
      DebugDetectionBox dbox{};
      dbox.bbox_img = rb.bbox_img;
      dbox.label = rb.is_no_entry ? "[BEV]no_entry" : "[BEV]cone";
      dbox.confidence = 0.85;
      dbox.d_bumper_m = rb.d_bumper_m;
      dbox.y_lat_m = rb.y_lat_m;
      dbox.is_no_entry = rb.is_no_entry;
      dbox.is_blocking = !rb.is_no_entry;
      bev_debug_boxes.push_back(dbox);
    }
    finals_overlay.detections = bev_debug_boxes;

    // 2) Yellow stop evaluation (zero yellow-count dependence; dual visual+distance rearm!)
    const bool line_detected_raw = use_edge_arc ?
      edge_res.valid : (result_opt && result_opt->line_detected);
    const TrackState prev_state = track_state_machine_.state().last_state;

    const double cur_v = track_state_machine_.state().odom_seen ?
      track_state_machine_.state().odom_speed : motion_state_.last_linear;

    // Additive switch: when enable_odom_freeze_fallback is true and FinishGuard arc has stalled
    // despite forward command > 0.08 m/s while |odom_speed| < 0.02, advance FinishGuard from command.
    const double fg_arc_now = finish_guard_.total_arc_m();
    if (enable_odom_freeze_fallback_ &&
      last_finish_arc_at_step_ >= 0.0 &&
      (fg_arc_now - last_finish_arc_at_step_) < 1e-4 &&
      motion_state_.last_linear > 0.08 &&
      std::abs(cur_v) < 0.02 &&
      !track_state_machine_.state().yellow_line_stop_active &&
      !track_state_machine_.state().permanent_stop &&
      edge_dt_sec > 0.0 && edge_dt_sec <= 0.20)
    {
      finish_guard_.update_motion(
        0.85 * motion_state_.last_linear * edge_dt_sec,
        std::abs(motion_state_.last_yaw) * edge_dt_sec);
    }
    last_finish_arc_at_step_ = finish_guard_.total_arc_m();

    const bool img_dead_end = result_opt && result_opt->yellow_has_dead_end_ahead;
    const bool bev_dead_end = use_edge_arc && edge_res.edge_dead_end_ahead;
    const bool dead_end = img_dead_end || bev_dead_end;

    const YellowStopAdvice yellow_advice = finish_guard_.evaluate_yellow_stop(
      raw_yellow_detected,
      yellow_dist_valid,
      yellow_d_bumper_m,
      cur_v,
      dead_end,
      now_sec);

    // Finish gate: immune to random yellow lines & +/-25% odom error (with cmd_speed_arc fallback)
    const double eff_total_arc_m = std::max(
      finish_guard_.total_arc_m(), 0.80 * bev_dwa_planner_.cmd_speed_arc_m());
    const bool bev_is_finish =
      (dead_end &&
        eff_total_arc_m >= finish_guard_.config().finish_min_dist_m &&
        bev_dwa_planner_.cum_abs_yaw_rad() >= bev_dwa_planner_.config().finish_min_cum_yaw_rad) ||
      (eff_total_arc_m >= finish_guard_.config().finish_force_dist_m);

    finals_overlay.yellow_dist_valid = yellow_dist_valid;
    finals_overlay.yellow_d_bumper_m = yellow_d_bumper_m;
    finals_overlay.yellow_is_finish = bev_is_finish;
    finals_overlay.yellow_dead_end_ahead = dead_end;

    const bool already_stopping =
      track_state_machine_.state().yellow_line_stop_active ||
      track_state_machine_.state().permanent_stop;
    const bool sm_yellow_trigger = already_stopping ?
      raw_yellow_detected :
      (bev_dwa_planner_.is_yellow_rearmed() && yellow_advice.trigger_stop);

    const TrackStepEvents step_events =
      track_state_machine_.step(sm_yellow_trigger, line_detected_raw, now_sec, bev_is_finish);
    const auto & sm_state = track_state_machine_.state();

    if (step_events.yellow_stop_begin) {
      finish_guard_.mark_yellow_stop_triggered();
      bev_dwa_planner_.notify_yellow_stop_triggered(now_sec);
      if (bev_dwa_planner_.is_in_fork_decision_phase()) {
        bev_dwa_planner_.decay_fork_votes(0.35);
      } else {
        bev_dwa_planner_.clear_fork_votes();
      }

      yellow_brake_entry_speed_mps_ = sm_state.odom_seen ?
        sm_state.odom_speed : std::abs(motion_state_.last_linear);
      yellow_brake_start_arc_m_ = finish_guard_.total_arc_m();
      yellow_brake_measure_pending_ = true;

      const bool fast_enough = !sm_state.odom_seen ||
        (sm_state.odom_linear_x > finish_guard_.config().brake_zero_cutoff_mps);
      yellow_brake_active_ = (yellow_brake_speed_ > 0.0) && fast_enough;
      yellow_brake_start_ = now;
      last_brake_cmd_time_ = now;
      if (yellow_brake_active_) {
        RCLCPP_INFO(
          this->get_logger(),
          "[DEC] yellow brake_begin cl=1 v=%.2f min_cmd=%.2f gain=%.2f cutoff=%.3f max=%.2f a_eff=%.2f",
          yellow_brake_speed_,
          finish_guard_.config().brake_min_cmd_mps,
          finish_guard_.config().brake_damping_gain,
          finish_guard_.config().brake_zero_cutoff_mps,
          yellow_brake_max_time_s_,
          finish_guard_.effective_brake_decel_mps2(now_sec));
      }
      RCLCPP_INFO(
        this->get_logger(),
        "[DEC] yellow stop_begin count=%d s=%.2f finish=%d dead_end=%d cum_yaw=%.2f",
        sm_state.yellow_line_detection_count,
        finish_guard_.total_arc_m(),
        bev_is_finish ? 1 : 0,
        dead_end ? 1 : 0,
        bev_dwa_planner_.cum_abs_yaw_rad());
    } else if (yellow_brake_measure_pending_) {
      if (step_events.odom_still_ok) {
        yellow_brake_measure_pending_ = false;
        const double stop_travel_m = finish_guard_.total_arc_m() - yellow_brake_start_arc_m_;
        finish_guard_.update_measured_yellow_stop(
          yellow_brake_entry_speed_mps_, stop_travel_m, now_sec);
      } else if (!step_events.yellow_hold_stop) {
        yellow_brake_measure_pending_ = false;
      }
    }

    if (step_events.yellow_stop_end) {
      yellow_brake_active_ = false;
      const int chosen = bev_dwa_planner_.finalize_fork_decision();
      if (chosen != 0) {
        finish_guard_.mark_fork_passed();
        RCLCPP_INFO(
          this->get_logger(),
          "[DEC] fork_decision branch=%d phase=%s s=%.2f",
          chosen,
          topology_phase_to_string(bev_dwa_planner_.phase()),
          finish_guard_.total_arc_m());
      }
      RCLCPP_INFO(
        this->get_logger(),
        "[DEC] yellow stop_end dur=%.2f odom_v=%.3f fresh=%d still=%d",
        step_events.since_yellow_detection,
        sm_state.odom_speed,
        step_events.odom_fresh ? 1 : 0,
        step_events.odom_still_ok ? 1 : 0);
    }

    if (step_events.yellow_final_stop) {
      publish_segment_info(true);
      RCLCPP_INFO(
        this->get_logger(),
        "[DEC] yellow final_stop count=%d s=%.2f",
        sm_state.yellow_line_detection_count,
        finish_guard_.total_arc_m());
    } else {
      publish_segment_info(false);
    }

    // 3) Run Edge-Arc OR BEV + Topology Compass + Ackermann Execution Step
    const double yel_cap = (yellow_advice.pre_brake && !yellow_advice.trigger_stop) ?
      yellow_advice.speed_cap_mps : 1e9;
    const bool edge_near_cone = edge_res.has_active_cone;
    const bool edge_near_no_entry = edge_res.has_active_no_entry;
    const double det_age_sec = dets_fresh ?
      std::clamp(now_sec - det_ref_sec, 0.0, 0.30) : 0.0;
    const BevDwaPlanResult bev_plan = bev_dwa_planner_.step_edge_arc(
      edge_res,
      edge_near_cone,
      edge_near_no_entry,
      active_pose_now,
      bev_valid_digits,
      raw_yellow_detected,
      yellow_dist_valid,
      yellow_d_bumper_m,
      yel_cap,
      step_events.yellow_hold_stop,
      now_sec,
      det_age_sec,
      new_det_packet);

    double linear_speed = 0.0;
    double yaw_rate = 0.0;
    bool publish_stop_cmd = false;
    TrackState current_state = TrackState::TRACKING;

    if (step_events.yellow_hold_stop) {
      current_state = TrackState::YELLOW_LINE_DETECTED;
      yaw_rate = 0.0;
      if (yellow_brake_active_) {
        const double brake_elapsed = (now - yellow_brake_start_).seconds();
        const double cl_cmd = sm_state.odom_seen ?
          finish_guard_.compute_closed_loop_brake_cmd(
            sm_state.odom_linear_x, brake_elapsed, yellow_brake_speed_, yellow_brake_max_time_s_) :
          ((brake_elapsed < 0.15) ? -yellow_brake_speed_ : 0.0);
        if (cl_cmd < -1e-9) {
          linear_speed = cl_cmd;
          publish_stop_cmd = false;
        } else {
          yellow_brake_active_ = false;
          const bool timeout =
            yellow_brake_max_time_s_ > 0.0 && brake_elapsed >= yellow_brake_max_time_s_;
          RCLCPP_INFO(
            this->get_logger(),
            "[DEC] yellow brake_end dur=%.2f v=%.3f why=%s brake_cmd=+0.000 a_eff=%.2f",
            brake_elapsed,
            sm_state.odom_linear_x,
            timeout ? "timeout" : "zero_cutoff",
            finish_guard_.effective_brake_decel_mps2(now_sec));
          linear_speed = 0.0;
          publish_stop_cmd = sm_state.permanent_stop;
        }
      } else {
        linear_speed = 0.0;
        publish_stop_cmd = sm_state.permanent_stop;
      }
    } else if (line_detected_raw || bev_plan.chosen_safe_len_m > 0.05 || bev_plan.escape_active) {
      current_state = TrackState::TRACKING;
      linear_speed = bev_plan.linear_speed_mps;
      yaw_rate = bev_plan.yaw_rate_rps;
      publish_stop_cmd = false;
    } else {
      current_state = step_events.base_state;
      const MotionCommand lcmd = motion_controller_.compute_lost_line_command(
        step_events.since_line_detection, motion_state_);
      linear_speed = lcmd.linear_speed;
      yaw_rate = lcmd.yaw_rate;
      publish_stop_cmd = lcmd.publish_stop;
    }

    MotionController::record_motion(step_events.yellow_stop_now, linear_speed, yaw_rate, motion_state_);

    // 4) Structured [DEC] ctrl log & rich BEV panel overlay
    const bool ctrl_changed =
      (bev_plan.mode_tag != last_ctrl_mode_tag_) ||
      (bev_plan.committed_branch != last_ctrl_branch_);
    if (ctrl_changed || (now_sec - last_ctrl_log_sec_) >= 0.20) {
      const int det_age_ms = (det_ref_sec > -1e8) ?
        static_cast<int>(std::round((now_sec - det_ref_sec) * 1000.0)) : -1;
      RCLCPP_INFO(
        this->get_logger(),
        "[DEC] ctrl mode=%s phase=%s branch=%d k=%+.2f k2=%+.2f kr=%+.2f ey=%+.3f ld=%.2f L=%.2f th=%+.1fd "
        "v=%.2f yaw=%+.2f w_bev=%.2f s=%.2f clr=[w=%+.2f,o=%+.2f] obs=%d obsd=%.2f fkdig=%d glr=%d esc=%d "
        "arc=%d/%d cap=%.2f goal=%+.0fd dig=L%d(%d)R%d(%d) age=%dms flg=%d",
        bev_plan.mode_tag.c_str(),
        topology_phase_to_string(bev_plan.phase),
        bev_plan.committed_branch,
        bev_plan.chosen_kappa,
        bev_plan.chosen_kappa2,
        bev_plan.road_kappa_fit,
        bev_plan.lat_err_m,
        bev_plan.lookahead_m,
        bev_plan.chosen_safe_len_m,
        bev_plan.rel_yaw_rad * (180.0 / kPi),
        linear_speed,
        yaw_rate,
        bev_plan.measured_lane_width_m,
        finish_guard_.total_arc_m(),
        bev_plan.min_wall_clearance_m,
        bev_plan.min_obs_clearance_m,
        bev_plan.has_near_obstacle ? 1 : 0,
        bev_plan.nearest_obs_d_m < 10.0 ? bev_plan.nearest_obs_d_m : -1.0,
        bev_plan.fork_digit_capture_active ? 1 : 0,
        bev_plan.glare_rows_clamped,
        bev_plan.escape_retries_used,
        static_cast<int>(bev_plan.candidates.size()),
        bev_plan.feasible_arc_count,
        bev_plan.speed_cap_mps,
        bev_plan.goal_yaw_rad * (180.0 / kPi),
        bev_plan.fork_left_digit, bev_plan.fork_left_votes,
        bev_plan.fork_right_digit, bev_plan.fork_right_votes,
        det_age_ms,
        (bev_plan.has_feasible_arc ? 1 : 0) |
        (bev_plan.escape_active ? 2 : 0) |
        (bev_plan.visual_dead_end_ahead ? 4 : 0) |
        (bev_plan.has_no_entry_near ? 8 : 0) |
        (bev_plan.is_finish_line ? 16 : 0));
      last_ctrl_mode_tag_ = bev_plan.mode_tag;
      last_ctrl_branch_ = bev_plan.committed_branch;
      last_ctrl_log_sec_ = now_sec;
    }

    // 1s 低频白盒摘要：面板 HUD 专用，含弯道弧度与纯跟踪控制项分解。
    // 放在 ctrl 之后独立节流，避免把完整分解塞进 5Hz 日志造成 CPU/IO 浪费。
    if (ctrl_changed || (now_sec - last_bev_summary_sec_) >= 1.0) {
      const BevArcCandidate & c = bev_plan.chosen_candidate;
      const int summary_age_ms = (det_ref_sec > -1e8) ?
        static_cast<int>(std::round((now_sec - det_ref_sec) * 1000.0)) : -1;
      RCLCPP_INFO(
        this->get_logger(),
        "[DEC] bev summary phase=%s br=%d k1=%+.2f k2=%+.2f kr=%+.2f L=%.2f score=%+.2f "
        "cost=[sa=%+.2f,so=%+.2f,hd=%+.2f,br=%+.2f,di=%+.2f,cl=%+.2f,sm=%+.2f] "
        "goal=%+.0fd rel=%+.0fd cap=%.2f arc=%d/%d age=%dms clr=[w=%+.2f,o=%+.2f] "
        "dig=L%d(%d)R%d(%d) flg=%d",
        topology_phase_to_string(bev_plan.phase),
        bev_plan.committed_branch,
        c.kappa, c.kappa2, bev_plan.road_kappa_fit, c.safe_len_m, c.score,
        c.cost_safe_len, -c.cost_soft, -c.cost_heading, -c.cost_branch,
        c.cost_digit, c.cost_clearance, -c.cost_smooth,
        bev_plan.goal_yaw_rad * (180.0 / kPi),
        bev_plan.rel_yaw_rad * (180.0 / kPi),
        bev_plan.speed_cap_mps,
        static_cast<int>(bev_plan.candidates.size()),
        bev_plan.feasible_arc_count,
        summary_age_ms,
        c.min_wall_clr_m, c.min_obs_clr_m,
        bev_plan.fork_left_digit, bev_plan.fork_left_votes,
        bev_plan.fork_right_digit, bev_plan.fork_right_votes,
        (bev_plan.has_feasible_arc ? 1 : 0) |
        (bev_plan.escape_active ? 2 : 0) |
        (bev_plan.visual_dead_end_ahead ? 4 : 0) |
        (bev_plan.has_no_entry_near ? 8 : 0) |
        (bev_plan.is_finish_line ? 16 : 0));
      last_bev_summary_sec_ = now_sec;
    }

    finals_overlay.active_mode_tag = bev_plan.mode_tag;
    finals_overlay.speed_cap_mps = bev_plan.speed_cap_mps;
    finals_overlay.preferred_branch = bev_plan.committed_branch;
    finals_overlay.preflight_warning = bev_dwa_planner_.preflight_status().warning_msg;
    finals_overlay.bev_inset_bgr = BevMapper::render_edge_arc_inset(
      edge_res,
      edge_obstacles,
      bev_plan,
      bev_dwa_planner_.preflight_status(),
      raw_yellow_detected && yellow_dist_valid,
      yellow_d_bumper_m,
      210);

    char fbuf[96];
    std::snprintf(
      fbuf, sizeof(fbuf), "BEV %s L:%d(%d) R:%d(%d) br=%d",
      topology_phase_to_string(bev_plan.phase),
      bev_plan.fork_left_digit, bev_plan.fork_left_votes,
      bev_plan.fork_right_digit, bev_plan.fork_right_votes,
      bev_plan.committed_branch);
    finals_overlay.fork_vote_status = fbuf;

    char gbuf[96];
    std::snprintf(
      gbuf, sizeof(gbuf), "k1=%+.2f k2=%+.2f feas=%d s=%.2fm arc=%.2fm",
      bev_plan.chosen_kappa,
      bev_plan.chosen_kappa2,
      bev_plan.feasible_arc_count,
      bev_plan.chosen_s_split_m,
      finish_guard_.total_arc_m());
    finals_overlay.finish_guard_status = gbuf;

    if (result_opt && debug_enabled_) {
      publish_debug_image(msg, frame_bgr, *result_opt, finals_overlay);
    }

    publish_cmd_vel(linear_speed, yaw_rate, publish_stop_cmd);

    if (current_state != prev_state) {
      RCLCPP_INFO(
        this->get_logger(),
        "[DEC] state change from=%s to=%s",
        state_to_string(prev_state).c_str(),
        state_to_string(current_state).c_str());
    }
    if (current_state != prev_state ||
      current_state == TrackState::LOST ||
      current_state == TrackState::YELLOW_LINE_DETECTED)
    {
      publish_state(current_state);
    }
    track_state_machine_.commit_state(current_state);
  }
}

std::optional<ProcessingResult> LineFollowerNode::process_image(
  const cv::Mat & frame_bgr,
  const std::vector<cv::Rect> & fill_white_rects,
  const std::vector<cv::Rect> & yolo_yellow_rects,
  int preferred_branch)
{
  const auto segmented_opt =
    image_processor_.segment(frame_bgr, fill_white_rects, yolo_yellow_rects);
  if (!segmented_opt) {
    return std::nullopt;
  }

  return lane_geometry_.evaluate(*segmented_opt, curve_assist_, preferred_branch);
}

std::string LineFollowerNode::state_to_string(TrackState state) const
{
  return track_state_to_string(state);
}

void LineFollowerNode::publish_cmd_vel(double linear_speed, double yaw_rate, bool publish_stop)
{
  geometry_msgs::msg::Twist cmd;
  cmd.linear.x = linear_speed;
  cmd.angular.z = yaw_rate;
  cmd_vel_pub_->publish(cmd);

  if (stop_pub_ && publish_stop && (linear_speed == 0.0 && yaw_rate == 0.0)) {
    stop_pub_->publish(cmd);
  }
}

void LineFollowerNode::publish_state(TrackState state)
{
  std_msgs::msg::String msg;
  msg.data = state_to_string(state);
  state_pub_->publish(msg);
}

void LineFollowerNode::publish_debug_image(
  const sensor_msgs::msg::Image::ConstSharedPtr & source,
  const cv::Mat & frame_bgr,
  const ProcessingResult & result,
  const FinalsDebugOverlay & finals_overlay)
{
  if (!debug_enabled_ || result.binary_mask.empty()) {
    return;
  }

  if (debug_image_max_fps_ > 0.0) {
    const double now_sec = this->now().seconds();
    const double min_interval = 1.0 / debug_image_max_fps_;
    if ((now_sec - last_debug_pub_sec_) < min_interval) {
      return;
    }
    last_debug_pub_sec_ = now_sec;
  }

  const cv::Mat overlay = debug_renderer_.render(
    frame_bgr,
    result,
    curve_assist_,
    enable_curve_assist_,
    finals_overlay);

  if (overlay.empty()) {
    return;
  }

  cv_bridge::CvImage debug_image;
  debug_image.header = source->header;
  debug_image.encoding = "bgr8";
  debug_image.image = overlay;

  debug_pub_.publish(debug_image.toImageMsg());
}

double LineFollowerNode::clamp(double value, double min_value, double max_value)
{
  return clamp_value(value, min_value, max_value);
}

}  // namespace line_follower
