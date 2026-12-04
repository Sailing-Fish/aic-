#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "line_follower/bev_dwa_planner.hpp"
#include "line_follower/edge_lane_tracker.hpp"
#include "line_follower/finals_types.hpp"
#include "line_follower/finish_guard.hpp"
#include "line_follower/ground_projector.hpp"
#include "line_follower/line_follower_types.hpp"
#include "line_follower/motion_controller.hpp"
#include "line_follower/track_state_machine.hpp"

#if defined(_WIN32)
#define BRAIN_API __declspec(dllexport)
#else
#define BRAIN_API __attribute__((visibility("default")))
#endif

extern "C" {

struct BrainDetectionC
{
  int32_t obj_type;   // 0=UNKNOWN, 1=RED_CONE, 2=RED_NO_ENTRY, 3=BONUS_DIGIT, 4=YELLOW_STOP_LINE
  int32_t digit;      // 1..8 when BONUS_DIGIT, else 0
  double confidence;
  double x;           // pixel bbox top-left x in full image
  double y;           // pixel bbox top-left y in full image
  double w;           // pixel bbox width
  double h;           // pixel bbox height
  int32_t track_id;   // -1 if unavailable
  int32_t _pad;
};

struct BrainCvRedBoxC
{
  double x;           // pixel bbox top-left x in full image
  double y;           // pixel bbox top-left y in full image
  double w;           // pixel bbox width
  double h;           // pixel bbox height
  double confidence;  // default 0.60
  double fill_ratio;  // < 0 if not provided; >= 0 uses exact C++ formula
  int32_t is_no_entry;
  int32_t _pad;
};

struct BrainStepInput
{
  int32_t image_width;
  int32_t image_height;

  int32_t lane_valid;
  int32_t near_valid;        // -1 = infer from lane_valid, 0/1 explicit
  int32_t far_valid;         // -1 = infer from lane_valid, 0/1 explicit
  int32_t has_lateral_error; // 1 if lateral_error explicitly supplied

  double lateral_error;      // [-1, 1] fused & filtered lateral error
  double near_error;         // [-1, 1]
  double far_error;          // [-1, 1]
  double heading_error;      // [-1, 1] (obs.heading_proxy)
  double curvature_proxy;    // [0, 1], < 0 means compute from near/far/heading
  double confidence;         // [0, 1]
  double near_width_ratio;   // [0, 1]
  double far_width_ratio;    // [0, 1]
  double lane_width_ratio;   // [0, 1], < 0 means compute from near/far width

  int32_t has_left_edge;
  int32_t has_right_edge;
  int32_t edges_are_px;      // 0 = normalized [-1, 1], 1 = pixel x
  int32_t _pad0;
  double left_edge;
  double right_edge;

  int32_t fork_detected;
  int32_t use_external_reverse_curve;
  int32_t reverse_curve_active;
  int32_t _pad1;
  double left_branch_error;
  double right_branch_error;

  int32_t yellow_detected;
  int32_t yellow_is_geometric;
  int32_t yellow_dead_end;
  int32_t _pad2;
  double yellow_bottom_y;    // pixels [0, H] (if in (0, 1], auto-scaled by H)
  double yellow_center_x;    // pixels [0, W] (< 0 defaults to W * 0.5)
  double yellow_width_ratio;

  int32_t has_odom;
  int32_t _pad3;
  double odom_x;
  double odom_y;
  double odom_yaw;
  double odom_v;
  double odom_w;

  double voltage;            // <= 0 or NaN means unused
  double timestamp_sec;

  const BrainDetectionC * detections;
  int32_t num_detections;
  int32_t _pad4;

  const BrainCvRedBoxC * cv_red_boxes;
  int32_t num_cv_red_boxes;
  int32_t _pad5;
};

struct BrainStepOutput
{
  double v_cmd;
  double w_cmd;
  int32_t state;                  // 0=LOST, 1=TRACKING, 2=YELLOW_LINE_DETECTED
  int32_t publish_stop;

  double corridor_left_m;         // safe_y_max_m
  double corridor_right_m;        // safe_y_min_m
  double corridor_target_y_m;     // target_y_m
  double lane_left_m;
  double lane_right_m;
  double speed_cap_mps;

  int32_t active_digit;           // 1..8 when digit_target_active, else 0
  int32_t digit_target_active;
  int32_t obstacle_count;
  int32_t near_obstacle_count;
  int32_t far_obstacle_count;
  int32_t has_blocking_obstacle;
  int32_t preferred_branch;       // -1, 0, +1

  int32_t cbf_active;
  double cbf_min_clearance_m;

  int32_t finish_armed;
  int32_t permanent_stop;
  int32_t yellow_stop_active;
  int32_t yellow_brake_active;
  int32_t yellow_count;
  int32_t yellow_dist_valid;
  int32_t yellow_is_finish;
  int32_t yellow_rearmed;
  double yellow_d_bumper_m;

  double total_arc_m;
  double friction_scale;
  double effective_brake_decel;
  double v_safe_cap_mps;
  double clear_path_score;
  double brake_cmd_mps;
  double effective_brake_decel_mps2;

  int32_t corridor_left_px;
  int32_t corridor_right_px;
  int32_t corridor_ref_px;
  int32_t corridor_row_y;

  char state_name[32];
  char active_mode_tag[32];
  char yellow_phase[32];
  char cbf_limiting_source[32];
};

}  // extern "C"

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kMaxBrakeSpeed = 1.5;

double wrap_angle_rad(double angle)
{
  while (angle > kPi) {
    angle -= 2.0 * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0 * kPi;
  }
  return angle;
}

void copy_str(char * dst, std::size_t dst_size, const std::string & src)
{
  if (dst == nullptr || dst_size == 0) {
    return;
  }
  const std::size_t n = std::min(dst_size - 1, src.size());
  if (n > 0) {
    std::memcpy(dst, src.data(), n);
  }
  dst[n] = '\0';
}

line_follower::SemanticObjectType decode_obj_type(int32_t code)
{
  switch (code) {
    case 1:
      return line_follower::SemanticObjectType::RED_CONE;
    case 2:
      return line_follower::SemanticObjectType::RED_NO_ENTRY;
    case 3:
      return line_follower::SemanticObjectType::BONUS_DIGIT;
    case 4:
      return line_follower::SemanticObjectType::YELLOW_STOP_LINE;
    default:
      return line_follower::SemanticObjectType::UNKNOWN;
  }
}

inline void bgr_to_hsv_cv(uint8_t b, uint8_t g, uint8_t r, int & h, int & s, int & v)
{
  const int bi = static_cast<int>(b);
  const int gi = static_cast<int>(g);
  const int ri = static_cast<int>(r);
  const int cmax = std::max({bi, gi, ri});
  const int cmin = std::min({bi, gi, ri});
  const int diff = cmax - cmin;
  v = cmax;
  s = (cmax > 0) ? ((255 * diff + cmax / 2) / cmax) : 0;
  if (diff <= 0) {
    h = 0;
    return;
  }
  double hf = 0.0;
  if (cmax == ri) {
    hf = 60.0 * static_cast<double>(gi - bi) / static_cast<double>(diff);
  } else if (cmax == gi) {
    hf = 120.0 + 60.0 * static_cast<double>(bi - ri) / static_cast<double>(diff);
  } else {
    hf = 240.0 + 60.0 * static_cast<double>(ri - gi) / static_cast<double>(diff);
  }
  if (hf < 0.0) {
    hf += 360.0;
  }
  h = static_cast<int>(std::lround(0.5 * hf)) % 180;
}

struct BrainInstance
{
  // Mode switches
  std::string track_mode{"fork"};
  std::string steering_controller_mode{"edge_arc"};
  double pp_lookahead_base_m{0.22};
  double pp_lookahead_speed_gain{0.22};
  double pp_lookahead_min_m{0.20};
  double pp_lookahead_max_m{0.42};
  double pp_curv_ff_gain{0.22};
  double edge_max_dk_rate{16.0};
  int edge_grad_thresh{28};
  double edge_dark_ratio{0.58};
  int blue_margin{22};
  int red_wall_margin{45};
  int edge_glare_blue_b_minus_r{24};
  int edge_glare_blue_b_minus_g{12};
  double edge_glare_max_width_excess_m{0.12};
  int edge_glare_row_jump_px{45};
  bool enable_shadow_edge_guard{false};
  bool enable_edge_geo_straightener{true};
  double cone_bypass_wall_margin_m{0.032};
  double cone_curve_inside_bias_m{0.08};
  double cone_bypass_lead_in_m{0.28};
  double cone_bypass_hold_after_m{0.18};
  double cone_bypass_decay_rate_mps{0.45};
  double cone_min_intrusion_m{0.03};
  int cone_road_gate_pad_px{16};
  double no_entry_max_length_m{0.42};
  int yellow_h_low{16};
  int yellow_h_high{40};
  int yellow_s_min{52};
  int yellow_v_min{48};
  double digit_commit_dist_m{0.44};
  int digit_min_confirm_obs{3};
  double digit_pass_hold_m{0.18};
  double digit_plateau_half_len_m{0.06};
  double digit_border_margin_m{0.015};
  double digit_max_kappa{1.45};
  double obs_digit_sep_m{0.15};
  bool enable_fork_digit_capture{true};
  double fork_digit_overshoot_m{0.06};
  double fork_digit_max_dist_m{0.45};
  double fork_digit_max_shift_m{0.22};
  double yellow_digit_gate_dist_m{0.42};
  double t_turn_min_right_kappa{-1.6};
  double escape_reverse_kappa{1.85};
  double escape_reverse_speed_mps{0.22};
  double escape_reverse_dur_sec{1.45};
  double escape_min_dur_sec{0.95};
  double stall_detect_sec{1.0};
  double lost_escape_sec{0.85};
  int max_escape_retries{3};
  double escape_reset_arc_m{0.80};
  std::string lane_seg_mode{"relative_border"};
  std::string yellow_detect_mode{"geometric_cv"};
  bool enable_obstacle_memory{true};
  bool enable_cv_red_fallback{true};
  bool allow_dual_digit_cover{false};
  bool enable_cbf_shield{false};
  bool enable_risk_aware_decision{true};
  bool enable_brake_adaptation{true};

  // CRC padding & timeouts
  double crc_no_entry_pad_y_px{0.0};
  double crc_cone_pad_y_px{0.0};
  double crc_yellow_pad_y_px{0.0};
  double detection_timeout_sec{0.22};

  // Motion & ROI
  double target_speed{0.44};
  double max_speed{0.85};
  double min_speed{0.0};
  double max_yaw_rate{1.6};
  double speed_gain_damping{0.45};
  bool enable_clear_path_speed{true};
  double clear_straight_speed{0.62};
  double clear_preview_dist_m{0.95};
  double max_accel_mps2{0.90};
  double max_decel_mps2{2.20};
  double active_decel_kp{0.45};
  double roi_top_ratio{0.68};
  double roi_bottom_ratio{0.18};
  double yellow_roi_bottom_ratio{0.0};

  // Lane geometry band & curve assist params
  double far_band_top_ratio{0.28};
  double far_band_bottom_ratio{0.48};
  double near_band_top_ratio{0.55};
  double near_band_bottom_ratio{0.80};
  double near_band_weight{0.60};
  double far_band_weight{0.40};
  double wide_road_ratio_threshold{0.84};
  bool enable_width_adaptive_fusion{true};
  bool enable_continuous_curve_assist{true};
  double reverse_curve_min_error{0.12};
  double reverse_curve_threshold{0.35};
  int reverse_curve_confirm_frames{3};
  int reverse_curve_clear_frames{4};
  double low_confidence_threshold{0.55};
  double low_confidence_speed{0.24};
  double low_confidence_yaw_hold{0.80};

  // Yellow stop & reverse-brake params
  double yellow_stop_duration{1.0};
  int yellow_clear_frames_required{10};
  double yellow_stop_min_time{0.35};
  double odom_still_threshold{0.02};
  double odom_still_hold{0.18};
  double odom_max_age_sec{0.20};
  bool yellow_require_odom_still{true};
  double yellow_max_hold_sec{3.0};
  double yellow_brake_speed{0.0};
  double yellow_brake_period_s{0.2};
  double yellow_brake_pulse_s{0.0};
  double yellow_brake_release_speed{0.08};
  double yellow_brake_max_time_s{0.8};

  // Lost-line params
  double line_lost_stop_time{0.6};
  double line_lost_forward_speed{0.15};
  double line_lost_yaw_hold_factor{0.85};
  double line_lost_slow_time{0.4};
  double line_lost_slow_factor{0.4};
  double line_lost_full_stop_time{1.2};
  bool lost_line_safe_mode{true};
  double lost_line_safe_speed{0.12};
  double lost_line_safe_stop_time{0.35};

  // GroundProjector params
  bool use_homography{false};
  std::vector<double> homography_matrix{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double cam_height_m{0.11};
  double cam_pitch_deg{12.5};
  double focal_px{325.0};
  double cam_cx{320.0};
  double cam_cy{240.0};
  double front_overhang_m{0.06};
  int image_width{640};
  int image_height{480};

  // ObstacleMemory params
  double obstacle_merge_radius_m{0.16};
  double obstacle_memory_ttl_sec{1.8};
  double car_length_m{0.280};
  double rear_axle_to_bumper_m{0.18};
  double obstacle_rear_keep_margin_m{0.15};

  // CorridorPlanner params
  double car_width_m{0.191};
  double default_lane_width_m{0.430};
  double border_margin_m{0.020};
  double cone_margin_m{0.025};
  double no_entry_margin_m{0.030};
  double obstacle_lookahead_m{1.10};
  double obstacle_steer_horizon_m{0.65};
  double obstacle_curve_min_horizon_m{0.45};
  double obstacle_stagger_gap_m{0.25};
  double obstacle_rear_keep_m{0.28};
  double obstacle_speed_mps{0.26};
  double no_entry_speed_mps{0.22};
  double straight_obstacle_speed_mps{0.42};
  bool enable_obs_realign_reverse{true};
  double obs_realign_trigger_dist_m{0.14};
  double obs_realign_lat_margin_m{0.010};
  bool enable_curve_cone_tactical_reverse{false};
  double curve_cone_tactical_rev_dist_m{0.06};
  bool enable_curve_cone_inner_guard{false};
  bool enable_sharp_curve_agile_steer{false};
  bool enable_odom_freeze_fallback{true};
  bool enable_concentric_curve_mode{false};
  double curve_expand_gain{0.030};
  double curve_expand_max_m{0.040};
  double curve_cone_ignore_margin_m{0.015};
  double blocked_creep_speed_mps{0.12};
  int fork_outer_branch{-1};
  int fork_manual_branch{0};
  double fork_outer_time_penalty_s{3.0};
  int fork_min_votes{3};
  double fork_commit_dist_m{1.10};
  double digit_min_conf{0.55};
  int digit_min_frames{2};
  double digit_lookahead_max_m{1.15};
  double max_digit_lateral_shift_m{0.12};
  double digit_approach_speed_mps{0.20};
  double forward_memory_ttl_sec{0.40};
  double corridor_kp_y{3.8};
  double corridor_heading_gain{0.85};

  // CBF Shield params
  double cbf_wheelbase_m{0.142};
  double cbf_max_steer_deg{35.0};
  int cbf_horizon_steps{6};
  double cbf_step_dt_sec{0.06};
  double cbf_gamma{0.60};

  // FinishGuard params
  double odom_scale_factor{1.0};
  double finish_min_dist_m{8.5};
  double finish_force_dist_m{11.5};
  double finish_min_cum_yaw_rad{0.0};
  double yellow_pre_brake_dist_m{0.70};
  double yellow_creep_speed_mps{0.24};
  double yellow_final_ramp_dist_m{0.35};
  double yellow_final_creep_speed_mps{0.18};
  double yellow_brake_decel_mps2{1.8};
  double voltage_decel_slope{0.0};
  double yellow_control_latency_s{0.10};
  double yellow_bumper_margin_m{0.08};
  double yellow_rearm_dist_m{0.35};
  bool enable_sqrt_brake_envelope{true};
  bool enable_closed_loop_brake{true};
  double brake_damping_gain{0.85};
  double brake_min_cmd_mps{0.0};
  double brake_zero_cutoff_mps{0.025};

  // First-principles BEV + Topology Compass + 2-Stage Ackermann State Lattice params
  std::string bev_planner_mode{"bev_dwa"};
  double bev_wheelbase_m{0.1395};
  double bev_kappa_max_left{2.38};
  double bev_kappa_max_right{2.80};
  double bev_control_latency_s{0.15};
  double bev_imu_yaw_kp{0.35};
  double bev_steer_launch_v_floor{0.16};
  double bev_max_lat_accel_mps2{0.26};
  double bev_memory_ttl_sec{1.50};
  double bev_centerline_bias{0.60};
  double bev_rollout_horizon_m{0.85};
  double bev_lookahead_min_m{0.28};
  double bev_lookahead_time_s{0.65};
  double bev_curv_ff_gain{0.55};
  double bev_stanley_k_y{1.20};
  bool enable_anti_stall_escape{true};

  // Pure C++17 modules
  line_follower::GroundProjector ground_projector{};
  line_follower::FinishGuard finish_guard{};
  line_follower::TrackStateMachine track_state_machine{};
  line_follower::MotionController motion_controller{};
  line_follower::BevDwaPlanner bev_dwa_planner{};
  line_follower::EdgeLaneTracker edge_lane_tracker{};

  // Runtime states matching LineFollowerNode
  line_follower::CurveAssistState curve_assist{};
  line_follower::MotionState motion_state{};
  line_follower::VehiclePose2D odom_pose{};
  bool odom_pose_seen{false};
  double last_odom_yaw{0.0};
  bool last_odom_yaw_valid{false};
  double last_odom_time_sec{0.0};
  double last_edge_step_sec{0.0};
  bool has_last_edge_step{false};
  double last_finish_arc_at_step{-1.0};

  bool yellow_brake_active{false};
  double yellow_brake_start_sec{0.0};
  bool yellow_brake_measure_pending{false};
  double yellow_brake_entry_speed_mps{0.0};
  double yellow_brake_start_arc_m{0.0};

  bool has_stepped{false};
  bool params_dirty{true};

  BrainInstance()
  {
    sync_configs();
    reset(0.0);
  }

  void sync_configs()
  {
    using namespace line_follower;

    if (track_mode != "fork" && track_mode != "roundabout") {
      track_mode = "fork";
    }
    crc_no_entry_pad_y_px = std::max(0.0, crc_no_entry_pad_y_px);
    crc_cone_pad_y_px = std::max(0.0, crc_cone_pad_y_px);
    crc_yellow_pad_y_px = std::max(0.0, crc_yellow_pad_y_px);
    detection_timeout_sec = std::max(0.05, detection_timeout_sec);

    target_speed = std::max(0.0, target_speed);
    max_speed = std::max(0.0, max_speed);
    min_speed = std::max(0.0, min_speed);
    max_yaw_rate = std::max(0.0, max_yaw_rate);
    speed_gain_damping = std::max(0.0, speed_gain_damping);
    roi_top_ratio = clamp_value(roi_top_ratio, 0.0, 1.0);
    roi_bottom_ratio = clamp_value(roi_bottom_ratio, 0.0, 0.5);
    yellow_roi_bottom_ratio = clamp_value(yellow_roi_bottom_ratio, 0.0, 0.5);

    yellow_clear_frames_required = std::max(1, yellow_clear_frames_required);
    yellow_brake_speed = std::clamp(yellow_brake_speed, 0.0, kMaxBrakeSpeed);
    yellow_brake_period_s = std::max(0.0, yellow_brake_period_s);
    yellow_brake_pulse_s = std::max(0.0, yellow_brake_pulse_s);
    yellow_brake_release_speed = std::max(0.0, yellow_brake_release_speed);
    yellow_brake_max_time_s = std::max(0.0, yellow_brake_max_time_s);

    // 1. GroundProjector
    GroundProjectorConfig proj_cfg{};
    proj_cfg.use_homography = false;
    proj_cfg.cam_height_m = cam_height_m;
    proj_cfg.cam_pitch_deg = cam_pitch_deg;
    proj_cfg.focal_px = focal_px;
    proj_cfg.cx = cam_cx;
    proj_cfg.cy = cam_cy;
    proj_cfg.front_overhang_m = front_overhang_m;
    proj_cfg.image_width = std::max(1, image_width);
    proj_cfg.image_height = std::max(1, image_height);
    ground_projector.set_config(proj_cfg);
    if (use_homography) {
      if (!ground_projector.set_homography_from_vector(homography_matrix, true)) {
        use_homography = false;
      }
    }

    // 2. TrackStateMachine
    TrackStateConfig state_cfg{};
    state_cfg.yellow_stop_duration = yellow_stop_duration;
    state_cfg.yellow_clear_frames_required = yellow_clear_frames_required;
    state_cfg.yellow_stop_min_time = yellow_stop_min_time;
    state_cfg.odom_still_threshold = odom_still_threshold;
    state_cfg.odom_still_hold = odom_still_hold;
    state_cfg.odom_max_age_sec = odom_max_age_sec;
    state_cfg.yellow_require_odom_still = yellow_require_odom_still;
    state_cfg.yellow_max_hold_sec = yellow_max_hold_sec;
    state_cfg.line_lost_stop_time = line_lost_stop_time;
    track_state_machine.set_config(state_cfg);

    // 3. MotionController
    MotionControllerConfig motion_cfg{};
    motion_cfg.target_speed = target_speed;
    motion_cfg.max_speed = max_speed;
    motion_cfg.min_speed = min_speed;
    motion_cfg.max_yaw_rate = max_yaw_rate;
    motion_cfg.speed_gain_damping = speed_gain_damping;
    motion_cfg.low_confidence_threshold = low_confidence_threshold;
    motion_cfg.low_confidence_speed = low_confidence_speed;
    motion_cfg.low_confidence_yaw_hold = low_confidence_yaw_hold;
    motion_cfg.line_lost_forward_speed = line_lost_forward_speed;
    motion_cfg.line_lost_yaw_hold_factor = line_lost_yaw_hold_factor;
    motion_cfg.line_lost_slow_time = line_lost_slow_time;
    motion_cfg.line_lost_slow_factor = line_lost_slow_factor;
    motion_cfg.line_lost_full_stop_time = line_lost_full_stop_time;
    motion_cfg.lost_line_safe_mode = lost_line_safe_mode;
    motion_cfg.lost_line_safe_speed = lost_line_safe_speed;
    motion_cfg.lost_line_safe_stop_time = lost_line_safe_stop_time;
    motion_cfg.corridor_kp_y = corridor_kp_y;
    motion_cfg.corridor_heading_gain = corridor_heading_gain;
    motion_cfg.enable_clear_path_speed = enable_clear_path_speed;
    motion_cfg.clear_straight_speed = clear_straight_speed;
    motion_cfg.clear_preview_dist_m = clear_preview_dist_m;
    motion_cfg.max_accel_mps2 = max_accel_mps2;
    motion_cfg.max_decel_mps2 = max_decel_mps2;
    motion_cfg.active_decel_kp = active_decel_kp;
    motion_controller.set_config(motion_cfg);

    // 4. FinishGuard
    FinishGuardConfig fg_cfg{};
    fg_cfg.odom_scale_factor = odom_scale_factor;
    fg_cfg.finish_min_dist_m = finish_min_dist_m;
    fg_cfg.finish_force_dist_m = finish_force_dist_m;
    fg_cfg.min_cumulative_abs_yaw_rad = finish_min_cum_yaw_rad;
    fg_cfg.pre_brake_dist_m = yellow_pre_brake_dist_m;
    fg_cfg.creep_speed_mps = yellow_creep_speed_mps;
    fg_cfg.yellow_final_ramp_dist_m = yellow_final_ramp_dist_m;
    fg_cfg.yellow_final_creep_speed_mps = yellow_final_creep_speed_mps;
    fg_cfg.brake_decel_mps2 = yellow_brake_decel_mps2;
    fg_cfg.voltage_decel_slope = voltage_decel_slope;
    fg_cfg.enable_brake_adaptation = enable_brake_adaptation;
    fg_cfg.control_latency_s = yellow_control_latency_s;
    fg_cfg.bumper_margin_m = yellow_bumper_margin_m;
    fg_cfg.rearm_travel_dist_m = yellow_rearm_dist_m;
    fg_cfg.enable_sqrt_brake_envelope = enable_sqrt_brake_envelope;
    fg_cfg.enable_closed_loop_brake = enable_closed_loop_brake;
    fg_cfg.brake_damping_gain = brake_damping_gain;
    fg_cfg.brake_min_cmd_mps = brake_min_cmd_mps;
    fg_cfg.brake_zero_cutoff_mps = brake_zero_cutoff_mps;
    finish_guard.set_config(fg_cfg);

    // 5. BevDwaPlanner
    line_follower::BevDwaConfig bev_cfg{};
    bev_cfg.track_mode = track_mode;
    bev_cfg.steering_controller_mode = steering_controller_mode;
    bev_cfg.pp_lookahead_base_m = pp_lookahead_base_m;
    bev_cfg.pp_lookahead_speed_gain = pp_lookahead_speed_gain;
    bev_cfg.pp_lookahead_min_m = pp_lookahead_min_m;
    bev_cfg.pp_lookahead_max_m = pp_lookahead_max_m;
    bev_cfg.pp_curv_ff_gain = pp_curv_ff_gain;
    bev_cfg.edge_max_dk_rate = edge_max_dk_rate;
    bev_cfg.enable_sharp_curve_agile_steer = enable_sharp_curve_agile_steer;
    bev_cfg.enable_concentric_curve_mode = enable_concentric_curve_mode;
    bev_cfg.wheelbase_m = bev_wheelbase_m;
    bev_cfg.car_width_m = car_width_m;
    bev_cfg.car_length_m = car_length_m;
    bev_cfg.rear_axle_to_bumper_m = rear_axle_to_bumper_m;
    bev_cfg.kappa_max_left = bev_kappa_max_left;
    bev_cfg.kappa_max_right = bev_kappa_max_right;
    bev_cfg.max_yaw_rate = max_yaw_rate;
    bev_cfg.control_latency_s = bev_control_latency_s;
    bev_cfg.imu_yaw_kp = bev_imu_yaw_kp;
    bev_cfg.steer_launch_v_floor = bev_steer_launch_v_floor;
    bev_cfg.lookahead_min_m = bev_lookahead_min_m;
    bev_cfg.lookahead_time_s = bev_lookahead_time_s;
    bev_cfg.curv_ff_gain = bev_curv_ff_gain;
    bev_cfg.stanley_k_y = bev_stanley_k_y;
    bev_cfg.border_margin_m = border_margin_m;
    bev_cfg.cone_margin_m = cone_margin_m;
    bev_cfg.no_entry_margin_m = no_entry_margin_m;
    bev_cfg.cruise_speed_mps = target_speed;
    bev_cfg.clear_straight_speed_mps = clear_straight_speed;
    bev_cfg.enable_clear_straight_boost = enable_clear_path_speed;
    bev_cfg.min_speed_mps = min_speed;
    bev_cfg.max_speed_mps = max_speed;
    bev_cfg.max_lat_accel_mps2 = bev_max_lat_accel_mps2;
    bev_cfg.max_accel_mps2 = max_accel_mps2;
    bev_cfg.max_decel_mps2 = max_decel_mps2;
    bev_cfg.obstacle_speed_mps = obstacle_speed_mps;
    bev_cfg.no_entry_speed_mps = no_entry_speed_mps;
    bev_cfg.straight_obstacle_speed_mps = straight_obstacle_speed_mps;
    bev_cfg.enable_obs_realign_reverse = enable_obs_realign_reverse;
    bev_cfg.obs_realign_trigger_dist_m = obs_realign_trigger_dist_m;
    bev_cfg.obs_realign_lat_margin_m = obs_realign_lat_margin_m;
    bev_cfg.enable_curve_cone_tactical_reverse = enable_curve_cone_tactical_reverse;
    bev_cfg.curve_cone_tactical_rev_dist_m = curve_cone_tactical_rev_dist_m;
    bev_cfg.bev_memory_ttl_sec = bev_memory_ttl_sec;
    bev_cfg.centerline_bias = bev_centerline_bias;
    bev_cfg.rollout_horizon_m = bev_rollout_horizon_m;
    bev_cfg.forward_memory_ttl_sec = forward_memory_ttl_sec;
    bev_cfg.fork_outer_branch = fork_outer_branch;
    bev_cfg.fork_manual_branch = fork_manual_branch;
    bev_cfg.fork_outer_time_penalty_s = fork_outer_time_penalty_s;
    bev_cfg.fork_min_votes = std::max(1, fork_min_votes);
    bev_cfg.digit_min_conf = digit_min_conf;
    bev_cfg.allow_dual_digit_cover = allow_dual_digit_cover;
    bev_cfg.max_digit_lateral_shift_m = max_digit_lateral_shift_m;
    bev_cfg.digit_approach_speed_mps = digit_approach_speed_mps;
    bev_cfg.digit_commit_dist_m = digit_commit_dist_m;
    bev_cfg.digit_min_confirm_obs = std::max(1, digit_min_confirm_obs);
    bev_cfg.digit_pass_hold_m = digit_pass_hold_m;
    bev_cfg.digit_plateau_half_len_m = digit_plateau_half_len_m;
    bev_cfg.digit_border_margin_m = digit_border_margin_m;
    bev_cfg.digit_max_kappa = digit_max_kappa;
    bev_cfg.obs_digit_sep_m = obs_digit_sep_m;
    bev_cfg.enable_fork_digit_capture = enable_fork_digit_capture;
    bev_cfg.fork_digit_overshoot_m = fork_digit_overshoot_m;
    bev_cfg.fork_digit_max_dist_m = fork_digit_max_dist_m;
    bev_cfg.fork_digit_max_shift_m = fork_digit_max_shift_m;
    bev_cfg.yellow_digit_gate_dist_m = yellow_digit_gate_dist_m;
    bev_cfg.t_turn_min_right_kappa = t_turn_min_right_kappa;
    bev_cfg.escape_reverse_kappa = escape_reverse_kappa;
    bev_cfg.escape_reverse_speed_mps = escape_reverse_speed_mps;
    bev_cfg.escape_reverse_dur_sec = escape_reverse_dur_sec;
    bev_cfg.escape_min_dur_sec = escape_min_dur_sec;
    bev_cfg.stall_detect_sec = stall_detect_sec;
    bev_cfg.lost_escape_sec = lost_escape_sec;
    bev_cfg.max_escape_retries = std::max(0, max_escape_retries);
    bev_cfg.escape_reset_arc_m = escape_reset_arc_m;
    bev_cfg.finish_min_cum_yaw_rad =
      (finish_min_cum_yaw_rad > 0.1) ? finish_min_cum_yaw_rad : 2.2;
    bev_cfg.finish_min_dist_m = fg_cfg.finish_min_dist_m;
    bev_cfg.finish_force_dist_m = finish_force_dist_m;
    bev_cfg.yellow_rearm_dist_m = yellow_rearm_dist_m;
    bev_cfg.enable_anti_stall_escape = enable_anti_stall_escape;
    bev_cfg.enable_odom_freeze_fallback = enable_odom_freeze_fallback;
    bev_cfg.nominal_lane_width_m = default_lane_width_m;
    bev_dwa_planner.set_config(bev_cfg);

    // 6. EdgeLaneTracker
    EdgeLaneConfig edge_cfg{};
    edge_cfg.roi_top_ratio = roi_top_ratio;
    edge_cfg.blue_margin = blue_margin;
    edge_cfg.edge_grad_thresh = edge_grad_thresh;
    edge_cfg.edge_dark_ratio = edge_dark_ratio;
    edge_cfg.red_wall_margin = red_wall_margin;
    edge_cfg.nominal_lane_width_m = default_lane_width_m;
    edge_cfg.rear_axle_to_bumper_m = rear_axle_to_bumper_m;
    edge_cfg.car_width_m = car_width_m;
    edge_cfg.border_margin_m = border_margin_m;
    edge_cfg.cone_margin_m = cone_margin_m;
    edge_cfg.no_entry_margin_m = no_entry_margin_m;
    edge_cfg.cone_bypass_wall_margin_m = cone_bypass_wall_margin_m;
    edge_cfg.cone_curve_inside_bias_m = cone_curve_inside_bias_m;
    edge_cfg.cone_bypass_lead_in_m = cone_bypass_lead_in_m;
    edge_cfg.cone_bypass_hold_after_m = cone_bypass_hold_after_m;
    edge_cfg.cone_bypass_decay_rate_mps = cone_bypass_decay_rate_mps;
    edge_cfg.cone_min_intrusion_m = cone_min_intrusion_m;
    edge_cfg.enable_curve_cone_inner_guard = enable_curve_cone_inner_guard;
    edge_cfg.enable_shadow_edge_guard = enable_shadow_edge_guard;
    edge_cfg.enable_edge_geo_straightener = enable_edge_geo_straightener;
    edge_cfg.enable_concentric_curve_mode = enable_concentric_curve_mode;
    edge_cfg.curve_expand_gain = curve_expand_gain;
    edge_cfg.curve_expand_max_m = curve_expand_max_m;
    edge_cfg.curve_cone_ignore_margin_m = curve_cone_ignore_margin_m;
    edge_cfg.glare_blue_b_minus_r = edge_glare_blue_b_minus_r;
    edge_cfg.glare_blue_b_minus_g = edge_glare_blue_b_minus_g;
    edge_cfg.glare_max_width_excess_m = edge_glare_max_width_excess_m;
    edge_cfg.glare_row_jump_px = edge_glare_row_jump_px;
    edge_lane_tracker.set_config(edge_cfg);

    params_dirty = false;
  }

  void reset(double now_sec)
  {
    if (params_dirty) {
      sync_configs();
    }
    track_state_machine.mutable_state() = line_follower::TrackRuntimeState{};
    track_state_machine.reset(now_sec);
    curve_assist = line_follower::CurveAssistState{};
    motion_state = line_follower::MotionState{};
    motion_controller.reset();
    finish_guard.reset();
    bev_dwa_planner.reset(now_sec);
    edge_lane_tracker.reset();

    odom_pose = line_follower::VehiclePose2D{};
    odom_pose_seen = false;
    last_odom_yaw = 0.0;
    last_odom_yaw_valid = false;
    last_odom_time_sec = now_sec;
    last_edge_step_sec = now_sec;
    has_last_edge_step = false;
    last_finish_arc_at_step = -1.0;

    yellow_brake_active = false;
    yellow_brake_start_sec = now_sec;
    yellow_brake_measure_pending = false;
    yellow_brake_entry_speed_mps = 0.0;
    yellow_brake_start_arc_m = 0.0;
    has_stepped = false;
  }

  bool brake_pulse_on(double elapsed_s) const
  {
    if (yellow_brake_period_s <= 1e-3 ||
      yellow_brake_pulse_s <= 0.0 ||
      yellow_brake_pulse_s >= yellow_brake_period_s)
    {
      return true;
    }
    return std::fmod(elapsed_s, yellow_brake_period_s) < yellow_brake_pulse_s;
  }

  void update_odom(
    double x,
    double y,
    double yaw,
    double linear_v,
    double angular_w,
    double now_sec)
  {
    track_state_machine.update_odom(linear_v, now_sec);

    const double prev_x = odom_pose.x;
    const double prev_y = odom_pose.y;
    const bool had_prev = odom_pose_seen;

    odom_pose.valid = true;
    odom_pose.x = x;
    odom_pose.y = y;
    odom_pose.yaw = yaw;
    odom_pose.linear_v = linear_v;
    odom_pose.angular_w = angular_w;
    odom_pose.stamp_sec = now_sec;

    double dyaw = 0.0;
    if (last_odom_yaw_valid) {
      dyaw = wrap_angle_rad(yaw - last_odom_yaw);
    }
    last_odom_yaw = yaw;
    last_odom_yaw_valid = true;

    // Identical to LineFollowerNode::ekf_odom_callback (B7 forward projection)
    if (had_prev && std::abs(linear_v) >= 0.015) {
      const double dt = now_sec - last_odom_time_sec;
      if (dt > 0.0 && dt < 0.25) {
        const double dx = x - prev_x;
        const double dy = y - prev_y;
        const double ds_pos = std::hypot(dx, dy);
        const double ds_fwd = (ds_pos > 1e-4 && ds_pos < 0.5) ?
          (dx * std::cos(yaw) + dy * std::sin(yaw)) :
          (std::max(0.0, linear_v) * dt);
        finish_guard.update_motion(ds_fwd, dyaw);
      }
    }

    odom_pose_seen = true;
    last_odom_time_sec = now_sec;
  }

  void step(const BrainStepInput & in, BrainStepOutput & out)
  {
    using namespace line_follower;

    std::memset(&out, 0, sizeof(out));
    out.yellow_d_bumper_m = -1.0;
    out.corridor_left_px = -1;
    out.corridor_right_px = -1;
    out.corridor_ref_px = -1;
    out.corridor_row_y = -1;

    if (in.image_width > 0 && in.image_height > 0 &&
      (in.image_width != image_width || in.image_height != image_height))
    {
      image_width = in.image_width;
      image_height = in.image_height;
      params_dirty = true;
    }

    if (params_dirty) {
      sync_configs();
    }

    const double now_sec = in.timestamp_sec;
    if (!has_stepped) {
      track_state_machine.mutable_state().yellow_line_detection_time_sec = now_sec;
      track_state_machine.mutable_state().last_detection_time_sec = now_sec;
      has_stepped = true;
    }

    // 1. Update battery voltage & odom (matching ROS2 callbacks prior to image_callback)
    if (std::isfinite(in.voltage) && in.voltage > 0.0) {
      finish_guard.update_battery_voltage(in.voltage, now_sec);
    }
    if (in.has_odom != 0) {
      update_odom(in.odom_x, in.odom_y, in.odom_yaw, in.odom_v, in.odom_w, now_sec);
    }

    const int img_w = std::max(1, image_width);
    const int img_h = std::max(1, image_height);
    const double max_v_px = static_cast<double>(std::max(0, img_h - 1));
    const double image_center_x = 0.5 * static_cast<double>(img_w);

    // 2. Project YOLO / mock detections into bumper ground frame (matching lines 1131-1198)
    std::vector<GroundDetection> ground_detections;
    std::vector<GroundDetection> yolo_red_dets;

    if (in.detections != nullptr && in.num_detections > 0) {
      for (int32_t i = 0; i < in.num_detections; ++i) {
        const BrainDetectionC & box = in.detections[i];
        const SemanticObjectType obj_type = decode_obj_type(box.obj_type);
        if (obj_type == SemanticObjectType::UNKNOWN) {
          continue;
        }
        if (box.w <= 0.0 || box.h <= 0.0) {
          continue;
        }

        const double u_bot = box.x + 0.5 * box.w;
        double crc_pad_y = 0.0;
        if (obj_type == SemanticObjectType::RED_NO_ENTRY) {
          crc_pad_y = crc_no_entry_pad_y_px;
        } else if (obj_type == SemanticObjectType::RED_CONE) {
          crc_pad_y = crc_cone_pad_y_px;
        } else if (obj_type == SemanticObjectType::YELLOW_STOP_LINE) {
          crc_pad_y = crc_yellow_pad_y_px;
        }
        const double v_bot = std::clamp(box.y + box.h + crc_pad_y, 0.0, max_v_px);

        double d_m = 0.0;
        double y_m = 0.0;
        if (ground_projector.pixel_to_ground(u_bot, v_bot, d_m, y_m)) {
          GroundDetection gd{};
          gd.type = obj_type;
          gd.digit = box.digit;
          gd.confidence = box.confidence;
          gd.d_bumper_m = d_m;
          gd.y_lat_m = y_m;
          gd.track_id = box.track_id;
          gd.stamp_sec = now_sec;

          if (obj_type == SemanticObjectType::RED_CONE) {
            gd.half_len_m = 0.0675;
            gd.half_wid_m = 0.0675;
          } else if (obj_type == SemanticObjectType::RED_NO_ENTRY) {
            double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
            double est_hw = 0.065;
            if (ground_projector.pixel_to_ground(box.x, v_bot, dl, yl) &&
              ground_projector.pixel_to_ground(box.x + box.w, v_bot, dr, yr))
            {
              est_hw = std::clamp(0.5 * std::abs(yl - yr), 0.065, 0.13);
            }
            gd.half_wid_m = est_hw;
            gd.half_len_m = (est_hw > 0.095) ? 0.065 : 0.12;
          } else {
            gd.half_len_m = 0.05;
            gd.half_wid_m = 0.05;
          }

          if (obj_type == SemanticObjectType::RED_CONE ||
            obj_type == SemanticObjectType::RED_NO_ENTRY)
          {
            yolo_red_dets.push_back(gd);
          } else {
            ground_detections.push_back(gd);
          }
        }
      }
    }

    const bool line_detected = (in.lane_valid != 0);

    // 3. Project CV red boxes & count active obstacles
    int obs_count = 0;
    bool has_no_entry_ahead = false;
    {
      std::vector<GroundDetection> cv_red_dets;
      if (enable_cv_red_fallback && line_detected &&
        in.cv_red_boxes != nullptr && in.num_cv_red_boxes > 0)
      {
        for (int32_t i = 0; i < in.num_cv_red_boxes; ++i) {
          const BrainCvRedBoxC & r_img = in.cv_red_boxes[i];
          if (r_img.w <= 0.0 || r_img.h <= 0.0) {
            continue;
          }
          const double u_bot = r_img.x + 0.5 * r_img.w;
          const double v_raw = std::clamp(r_img.y + r_img.h, 0.0, max_v_px);
          double d_m = 0.0;
          double y_m = 0.0;
          if (!ground_projector.pixel_to_ground(u_bot, v_raw, d_m, y_m)) {
            continue;
          }
          if (d_m < 0.02 || d_m > 1.45 || std::abs(y_m) > 0.35) {
            continue;
          }
          GroundDetection gd{};
          gd.type = (r_img.is_no_entry != 0) ?
            SemanticObjectType::RED_NO_ENTRY : SemanticObjectType::RED_CONE;
          gd.confidence = (r_img.confidence > 0.0) ? r_img.confidence : 0.60;
          gd.d_bumper_m = d_m;
          gd.y_lat_m = y_m;
          gd.stamp_sec = now_sec;
          cv_red_dets.push_back(gd);
        }
      }
      const RedFusionSummary red_fusion = fuse_red_obstacles_or(yolo_red_dets, cv_red_dets, 0.24);
      for (const auto & gd : red_fusion.fused_red_detections) {
        obs_count++;
        if (gd.type == SemanticObjectType::RED_NO_ENTRY) {
          has_no_entry_ahead = true;
        }
        ground_detections.push_back(gd);
      }
    }

    // 5. Two-stage zero-touch yellow line stop & FinishGuard gating
    const bool raw_yellow_detected = (in.yellow_detected != 0);
    const bool dead_end = (in.yellow_dead_end != 0);

    bool has_metric_dist = false;
    double yellow_d_bumper_m = 0.0;
    double yellow_y_lat_m = 0.0;

    if (raw_yellow_detected && (in.yellow_is_geometric != 0)) {
      double y_bot_full = in.yellow_bottom_y;
      if (y_bot_full > 0.0 && y_bot_full <= 1.0) {
        y_bot_full *= static_cast<double>(img_h);
      }
      const double y_cx_full = (in.yellow_center_x >= 0.0) ? in.yellow_center_x : image_center_x;
      const double v_yellow_bot = std::clamp(y_bot_full + crc_yellow_pad_y_px, 0.0, max_v_px);
      has_metric_dist = ground_projector.pixel_to_ground(
        y_cx_full, v_yellow_bot, yellow_d_bumper_m, yellow_y_lat_m);
    }

    const double cur_v = track_state_machine.state().odom_seen ?
      track_state_machine.state().odom_speed : motion_state.last_linear;

    const YellowStopAdvice yellow_advice = finish_guard.evaluate_yellow_stop(
      raw_yellow_detected,
      has_metric_dist,
      yellow_d_bumper_m,
      cur_v,
      dead_end,
      now_sec);

    const bool already_stopping =
      track_state_machine.state().yellow_line_stop_active ||
      track_state_machine.state().permanent_stop;
    const bool sm_yellow_trigger = already_stopping ?
      raw_yellow_detected :
      (finish_guard.is_yellow_rearmed() && yellow_advice.trigger_stop);
    const bool external_is_finish = yellow_advice.is_finish_line;

    // 6. TrackStateMachine step & yellow brake / friction adaptation
    const TrackStepEvents step_events =
      track_state_machine.step(sm_yellow_trigger, line_detected, now_sec, external_is_finish);
    const auto & sm_state = track_state_machine.state();

    if (step_events.yellow_stop_begin) {
      finish_guard.mark_yellow_stop_triggered();
      bev_dwa_planner.notify_yellow_stop_triggered(now_sec);
      bev_dwa_planner.clear_fork_votes();

      yellow_brake_entry_speed_mps = sm_state.odom_seen ?
        sm_state.odom_speed : std::abs(motion_state.last_linear);
      yellow_brake_start_arc_m = finish_guard.total_arc_m();
      yellow_brake_measure_pending = true;

      const bool entry_fast_enough_for_brake =
        finish_guard.config().enable_closed_loop_brake ?
        (!sm_state.odom_seen || (sm_state.odom_linear_x > finish_guard.config().brake_zero_cutoff_mps)) :
        (!sm_state.odom_seen || (sm_state.odom_linear_x > yellow_brake_release_speed));
      yellow_brake_active = (yellow_brake_speed > 0.0) && entry_fast_enough_for_brake;
      yellow_brake_start_sec = now_sec;
    } else if (yellow_brake_measure_pending) {
      if (step_events.odom_still_ok) {
        yellow_brake_measure_pending = false;
        const double stop_travel_m =
          finish_guard.total_arc_m() - yellow_brake_start_arc_m;
        finish_guard.update_measured_yellow_stop(
          yellow_brake_entry_speed_mps, stop_travel_m, now_sec);
      } else if (!step_events.yellow_hold_stop) {
        yellow_brake_measure_pending = false;
      }
    }

    if (step_events.yellow_stop_end) {
      yellow_brake_active = false;
      const int chosen = bev_dwa_planner.finalize_fork_decision();
      if (chosen != 0) {
        finish_guard.mark_fork_passed();
      }
    }

    if (step_events.yellow_hold_stop && !sm_state.permanent_stop) {
      bev_dwa_planner.update_fork_votes(ground_detections, true);
    }

    // 7. Control hierarchy: Yellow Stop > MotionController > Lost-Line Safety
    double linear_speed = 0.0;
    double yaw_rate = 0.0;
    TrackState current_state = TrackState::LOST;
    bool publish_stop_cmd = false;

    double y_lane_left_m = 0.5 * default_lane_width_m;
    double y_lane_right_m = -y_lane_left_m;
    double safe_y_max_m = y_lane_left_m;
    double safe_y_min_m = y_lane_right_m;
    double target_y_m = 0.0;
    double speed_cap_mps = target_speed;
    std::string active_mode_tag = "lost";

    const double a_eff_now = finish_guard.effective_brake_decel_mps2(now_sec);
    double v_safe_cap_mps = 0.0;
    double clear_path_score = 0.0;
    double brake_cmd_mps = 0.0;

    if (step_events.yellow_hold_stop) {
      current_state = TrackState::YELLOW_LINE_DETECTED;
      linear_speed = 0.0;
      yaw_rate = 0.0;
      publish_stop_cmd = true;
      active_mode_tag = sm_state.permanent_stop ? "finish_stop" : "yellow_stop";
      speed_cap_mps = 0.0;

      if (yellow_brake_active) {
        const double brake_elapsed = now_sec - yellow_brake_start_sec;
        if (finish_guard.config().enable_closed_loop_brake && sm_state.odom_seen) {
          const double cl_cmd = finish_guard.compute_closed_loop_brake_cmd(
            sm_state.odom_linear_x,
            brake_elapsed,
            yellow_brake_speed,
            yellow_brake_max_time_s);
          if (cl_cmd < -1e-9) {
            publish_stop_cmd = false;
            linear_speed = cl_cmd;
            brake_cmd_mps = cl_cmd;
          } else {
            yellow_brake_active = false;
          }
        } else {
          const bool reverse_guard =
            sm_state.odom_seen && sm_state.odom_linear_x <= 0.01;
          const bool slow_enough =
            yellow_brake_release_speed > 0.0 &&
            brake_elapsed >= 0.04 &&
            sm_state.odom_seen &&
            sm_state.odom_linear_x <= yellow_brake_release_speed;
          const bool timeout =
            yellow_brake_max_time_s > 0.0 && brake_elapsed >= yellow_brake_max_time_s;

          if (reverse_guard || slow_enough || timeout) {
            yellow_brake_active = false;
          } else {
            publish_stop_cmd = false;
            linear_speed = brake_pulse_on(brake_elapsed) ? -yellow_brake_speed : 0.0;
            brake_cmd_mps = linear_speed;
          }
        }
      }
      motion_controller.notify_external_speed(0.0, now_sec);
    } else if (line_detected) {
      current_state = TrackState::TRACKING;

      const bool near_valid = (in.near_valid < 0) ? true : (in.near_valid != 0);
      const bool far_valid = (in.far_valid < 0) ? true : (in.far_valid != 0);
      const double near_err = near_valid ? in.near_error : 0.0;
      const double far_err = far_valid ? in.far_error : 0.0;

      curve_assist.near_valid = near_valid;
      curve_assist.far_valid = far_valid;
      curve_assist.near_error = near_err;
      curve_assist.far_error = far_err;
      curve_assist.curve_level = 0.0;
      if (near_valid) {
        curve_assist.curve_level = std::max(curve_assist.curve_level, std::abs(near_err));
      }
      if (far_valid) {
        curve_assist.curve_level = std::max(curve_assist.curve_level, std::abs(far_err));
      }
      double lane_width_ratio = in.lane_width_ratio;
      if (lane_width_ratio < 0.0) {
        lane_width_ratio = (near_valid && far_valid) ?
          0.5 * (in.near_width_ratio + in.far_width_ratio) : 0.5;
      }
      double curvature_proxy = (in.curvature_proxy >= 0.0) ? in.curvature_proxy : std::abs(in.heading_error);
      active_mode_tag = "cruise";
      speed_cap_mps = motion_controller.config().enable_clear_path_speed ?
        std::max(target_speed, motion_controller.config().clear_straight_speed) : target_speed;
      if (finish_guard.is_yellow_rearmed() && yellow_advice.pre_brake && !yellow_advice.trigger_stop) {
        speed_cap_mps = std::min(speed_cap_mps, yellow_advice.speed_cap_mps);
      }

      v_safe_cap_mps = finish_guard.compute_safe_speed_ceiling(clear_preview_dist_m, 0.0, now_sec);
      ClearPathInput cp_in{};
      cp_in.has_active_obstacle = (obs_count > 0);
      cp_in.has_no_entry_ahead = has_no_entry_ahead;
      cp_in.has_yellow_ahead =
        finish_guard.is_yellow_rearmed() &&
        (raw_yellow_detected || yellow_advice.pre_brake || yellow_advice.trigger_stop);
      cp_in.confidence = in.confidence;
      cp_in.curvature_proxy = curvature_proxy;
      cp_in.heading_proxy = in.heading_error;
      cp_in.lateral_err_m = target_y_m;
      cp_in.lane_width_ratio = lane_width_ratio;
      cp_in.v_safe_cap_mps = v_safe_cap_mps;
      cp_in.odom_linear_x = sm_state.odom_linear_x;
      cp_in.odom_valid = sm_state.odom_seen;

      const AdaptiveSpeedResult adaptive_res = motion_controller.step_adaptive_corridor_command(
        target_y_m, 0.0, in.heading_error, curvature_proxy, in.confidence,
        speed_cap_mps, curve_assist, motion_state, cp_in, now_sec);
      clear_path_score = adaptive_res.clear_path_score;
      speed_cap_mps = adaptive_res.effective_speed_cap_mps;
      linear_speed = adaptive_res.command.linear_speed;
      yaw_rate = adaptive_res.command.yaw_rate;
      publish_stop_cmd = adaptive_res.command.publish_stop;
    } else {
      current_state = step_events.base_state;
      const MotionCommand cmd =
        motion_controller.compute_lost_line_command(step_events.since_line_detection, motion_state);
      linear_speed = cmd.linear_speed;
      yaw_rate = cmd.yaw_rate;
      publish_stop_cmd = cmd.publish_stop;
      active_mode_tag = "lost";
      speed_cap_mps = linear_speed;
      v_safe_cap_mps = linear_speed;
      motion_controller.notify_external_speed(linear_speed, now_sec);
    }

    const bool yellow_stop_now = step_events.yellow_stop_now;
    MotionController::record_motion(yellow_stop_now, linear_speed, yaw_rate, motion_state);
    track_state_machine.commit_state(current_state);

    out.v_cmd = linear_speed;
    out.w_cmd = yaw_rate;
    out.state = static_cast<int32_t>(current_state);
    out.publish_stop = publish_stop_cmd ? 1 : 0;
    out.corridor_left_m = safe_y_max_m;
    out.corridor_right_m = safe_y_min_m;
    out.corridor_target_y_m = target_y_m;
    out.lane_left_m = y_lane_left_m;
    out.lane_right_m = y_lane_right_m;
    out.speed_cap_mps = speed_cap_mps;
    out.obstacle_count = obs_count;
    out.preferred_branch = bev_dwa_planner.committed_branch();
    out.finish_armed = finish_guard.is_finish_armed() ? 1 : 0;
    out.permanent_stop = sm_state.permanent_stop ? 1 : 0;
    out.yellow_stop_active = sm_state.yellow_line_stop_active ? 1 : 0;
    out.yellow_brake_active = yellow_brake_active ? 1 : 0;
    out.yellow_count = sm_state.yellow_line_detection_count;
    out.yellow_dist_valid = has_metric_dist ? 1 : 0;
    out.yellow_is_finish = yellow_advice.is_finish_line ? 1 : 0;
    out.yellow_rearmed = finish_guard.is_yellow_rearmed() ? 1 : 0;
    out.yellow_d_bumper_m = has_metric_dist ? yellow_d_bumper_m : -1.0;
    out.total_arc_m = finish_guard.total_arc_m();
    out.friction_scale = finish_guard.friction_scale();
    out.effective_brake_decel = a_eff_now;
    out.v_safe_cap_mps = v_safe_cap_mps;
    out.clear_path_score = clear_path_score;
    out.brake_cmd_mps = brake_cmd_mps;
    out.effective_brake_decel_mps2 = a_eff_now;

    std::string yphase = "none";
    if (step_events.yellow_hold_stop) {
      if (yellow_brake_active) {
        yphase = "braking";
      } else if (sm_state.permanent_stop) {
        yphase = "finished";
      } else {
        yphase = "stopped";
      }
    } else if (finish_guard.is_yellow_rearmed() && yellow_advice.pre_brake) {
      yphase = "pre_brake";
    }

    copy_str(out.state_name, sizeof(out.state_name), track_state_to_string(current_state));
    copy_str(out.active_mode_tag, sizeof(out.active_mode_tag), active_mode_tag);
    copy_str(out.yellow_phase, sizeof(out.yellow_phase), yphase);
    copy_str(out.cbf_limiting_source, sizeof(out.cbf_limiting_source), "none");
  }

  void step_edge_arc_frame(
    const uint8_t * bgr_data,
    int32_t img_w_in,
    int32_t img_h_in,
    int32_t stride_bytes,
    const BrainStepInput & in,
    int32_t yel_x,
    int32_t yel_y,
    int32_t yel_w,
    int32_t yel_h,
    bool has_new_det_packet,
    BrainStepOutput & out,
    int32_t * out_left_uv,
    int32_t * out_left_n,
    int32_t * out_right_uv,
    int32_t * out_right_n,
    int32_t * out_center_uv,
    int32_t * out_center_n,
    int32_t max_pts,
    double * out_kappa_cmd,
    int32_t * out_phase)
  {
    using namespace line_follower;

    std::memset(&out, 0, sizeof(out));
    out.yellow_d_bumper_m = -1.0;
    out.corridor_left_px = -1;
    out.corridor_right_px = -1;
    out.corridor_ref_px = -1;
    out.corridor_row_y = -1;
    if (out_left_n != nullptr) { *out_left_n = 0; }
    if (out_right_n != nullptr) { *out_right_n = 0; }
    if (out_center_n != nullptr) { *out_center_n = 0; }
    if (out_kappa_cmd != nullptr) { *out_kappa_cmd = 0.0; }
    if (out_phase != nullptr) { *out_phase = 0; }

    if (img_w_in > 0 && img_h_in > 0 &&
      (img_w_in != image_width || img_h_in != image_height))
    {
      image_width = img_w_in;
      image_height = img_h_in;
      params_dirty = true;
    }
    if (params_dirty) {
      sync_configs();
    }

    const double now_sec = in.timestamp_sec;
    if (!has_stepped) {
      track_state_machine.mutable_state().yellow_line_detection_time_sec = now_sec;
      track_state_machine.mutable_state().last_detection_time_sec = now_sec;
      has_stepped = true;
    }
    double edge_dt_sec = 0.033;
    if (has_last_edge_step && std::isfinite(now_sec)) {
      const double raw_dt = now_sec - last_edge_step_sec;
      if (raw_dt > 0.005 && raw_dt < 0.25) {
        edge_dt_sec = raw_dt;
      }
    }
    if (std::isfinite(now_sec)) {
      last_edge_step_sec = now_sec;
      has_last_edge_step = true;
    }

    // 1. Update battery voltage & odom
    if (std::isfinite(in.voltage) && in.voltage > 0.0) {
      finish_guard.update_battery_voltage(in.voltage, now_sec);
    }
    if (in.has_odom != 0) {
      update_odom(in.odom_x, in.odom_y, in.odom_yaw, in.odom_v, in.odom_w, now_sec);
    }
    const VehiclePose2D active_pose_now = odom_pose;
    bev_dwa_planner.begin_edge_frame(active_pose_now, now_sec);

    const int img_w = std::max(1, img_w_in);
    const int img_h = std::max(1, img_h_in);
    const double max_v_px = static_cast<double>(std::max(0, img_h - 1));
    const double image_center_x = 0.5 * static_cast<double>(img_w);

    // 2. Digit exempt boxes & ground projections (red boxes wait for edge_res road gating!)
    std::vector<EdgeImgBox> edge_exempt;
    std::vector<GroundDetection> bev_valid_digits;
    std::vector<GroundDetection> yolo_red_dets;
    if (in.detections != nullptr && in.num_detections > 0) {
      for (int32_t i = 0; i < in.num_detections; ++i) {
        const BrainDetectionC & box = in.detections[i];
        const SemanticObjectType obj_type = decode_obj_type(box.obj_type);
        if (obj_type == SemanticObjectType::UNKNOWN || box.w <= 0.0 || box.h <= 0.0) {
          continue;
        }
        if (obj_type == SemanticObjectType::BONUS_DIGIT) {
          if (box.digit == 1 && box.confidence < 0.55) {
            // Protect red no-entry strip from low-conf '1' hole-fill
          } else {
            edge_exempt.push_back(EdgeImgBox{
              static_cast<int>(std::floor(box.x)),
              static_cast<int>(std::floor(box.y)),
              std::max(1, static_cast<int>(std::ceil(box.w))),
              std::max(1, static_cast<int>(std::ceil(box.h)))});
          }
          const double u_bot = box.x + 0.5 * box.w;
          const double v_bot = std::clamp(box.y + box.h, 0.0, max_v_px);
          double d_m = 0.0, y_m = 0.0;
          if (ground_projector.pixel_to_ground(u_bot, v_bot, d_m, y_m) &&
            d_m >= 0.04 && d_m <= 1.25 && std::abs(y_m) <= 0.65)
          {
            GroundDetection gd{};
            gd.type = SemanticObjectType::BONUS_DIGIT;
            gd.digit = box.digit;
            gd.confidence = box.confidence;
            gd.d_bumper_m = d_m;
            gd.y_lat_m = y_m;
            gd.track_id = box.track_id;
            gd.stamp_sec = now_sec;
            gd.half_len_m = 0.05;
            gd.half_wid_m = 0.05;
            bev_valid_digits.push_back(gd);
          }
        } else if (obj_type == SemanticObjectType::RED_CONE ||
          obj_type == SemanticObjectType::RED_NO_ENTRY)
        {
          const double u_bot = box.x + 0.5 * box.w;
          const double pad_y = (obj_type == SemanticObjectType::RED_NO_ENTRY) ?
            crc_no_entry_pad_y_px : crc_cone_pad_y_px;
          const double v_bot = std::clamp(box.y + box.h + pad_y, 0.0, max_v_px);
          double d_m = 0.0, y_m = 0.0;
          if (ground_projector.pixel_to_ground(u_bot, v_bot, d_m, y_m)) {
            GroundDetection gd{};
            gd.type = obj_type;
            gd.confidence = box.confidence;
            gd.d_bumper_m = d_m;
            gd.y_lat_m = y_m;
            gd.track_id = box.track_id;
            gd.stamp_sec = now_sec;
            if (obj_type == SemanticObjectType::RED_CONE) {
              gd.half_len_m = 0.0675;
              gd.half_wid_m = 0.0675;
            } else {
              double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
              double est_hw = 0.065;
              if (ground_projector.pixel_to_ground(box.x, v_bot, dl, yl) &&
                ground_projector.pixel_to_ground(box.x + box.w, v_bot, dr, yr))
              {
                est_hw = std::clamp(0.5 * std::abs(yl - yr), 0.065, 0.13);
              }
              gd.half_wid_m = est_hw;
              gd.half_len_m = (est_hw > 0.095) ? 0.065 : 0.12;
            }
            yolo_red_dets.push_back(gd);
          }
        }
      }
    }

    // 3. Crawl road borders directly on BGR image (exact real-car EdgeLaneTracker::track)
    std::vector<EdgeObstacleBox> edge_obstacles;
    const int e_branch = bev_dwa_planner.active_branch_bias();
    const bool e_t_turn = bev_dwa_planner.is_t_right_turn_phase();
    bool c_goal_act = false;
    double c_goal_loc = 0.0;
    bool c_forb_rev = false;
    double c_rev_loc = kPi;
    bev_dwa_planner.get_edge_compass_hints(c_goal_act, c_goal_loc, c_forb_rev, c_rev_loc);

    EdgeLaneResult edge_res = edge_lane_tracker.track(
      bgr_data,
      img_w,
      img_h,
      stride_bytes,
      ground_projector,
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

    // 4. Diagonal-safe yellow stop-line gate & Finish dead-end truncation
    bool raw_yellow_detected = (in.yellow_detected != 0);
    bool has_metric_dist = false;
    double yellow_d_bumper_m = 0.0;
    double yellow_y_lat_m = 0.0;
    if (raw_yellow_detected && (in.yellow_is_geometric != 0)) {
      double y_bot_full = in.yellow_bottom_y;
      if (y_bot_full > 0.0 && y_bot_full <= 1.0) {
        y_bot_full *= static_cast<double>(img_h);
      }
      const double y_cx_full = (in.yellow_center_x >= 0.0) ? in.yellow_center_x : image_center_x;
      const double v_yellow_bot = std::clamp(y_bot_full + crc_yellow_pad_y_px, 0.0, max_v_px);
      has_metric_dist = ground_projector.pixel_to_ground(
        y_cx_full, v_yellow_bot, yellow_d_bumper_m, yellow_y_lat_m);
    }

    if (raw_yellow_detected && (in.yellow_is_geometric != 0) && edge_res.valid && yel_w > 0 && yel_h > 0) {
      const int x0 = std::clamp(yel_x, 0, img_w - 1);
      const int y0 = std::clamp(yel_y, 0, img_h - 1);
      const int x1 = std::clamp(yel_x + yel_w, x0 + 1, img_w);
      const int y1 = std::clamp(yel_y + yel_h, y0 + 1, img_h);
      int yellow_px = 0;
      int yellow_in_road_px = 0;
      int rect_in_road_px = 0;
      int rect_sample_px = 0;
      if (bgr_data != nullptr && stride_bytes >= img_w * 3) {
        for (int py = y0; py < y1; py += 2) {
          const uint8_t * row_p = bgr_data + static_cast<size_t>(py) * static_cast<size_t>(stride_bytes);
          for (int px = x0; px < x1; px += 2) {
            const bool on_road = edge_res.is_pixel_on_road(px, py, 10);
            rect_sample_px++;
            if (on_road) {
              rect_in_road_px++;
            }
            const int idx3 = px * 3;
            int h = 0, s = 0, v = 0;
            bgr_to_hsv_cv(row_p[idx3], row_p[idx3 + 1], row_p[idx3 + 2], h, s, v);
            if (h >= yellow_h_low && h <= yellow_h_high && s >= yellow_s_min && v >= yellow_v_min) {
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
      double y_bot_full = in.yellow_bottom_y;
      if (y_bot_full > 0.0 && y_bot_full <= 1.0) {
        y_bot_full *= static_cast<double>(img_h);
      }
      const double y_cx_full = (in.yellow_center_x >= 0.0) ? in.yellow_center_x : image_center_x;
      const double v_bot = std::clamp(y_bot_full + crc_yellow_pad_y_px, 0.0, max_v_px);
      if ((x1 - x0) > 1 &&
        ground_projector.pixel_to_ground(static_cast<double>(x0), v_bot, dl, yl) &&
        ground_projector.pixel_to_ground(static_cast<double>(x1 - 1), v_bot, dr, yr))
      {
        ground_w = std::abs(yl - yr);
      }
      if (has_metric_dist &&
        ground_projector.pixel_to_ground(y_cx_full, static_cast<double>(y0), dt_m, yt_m))
      {
        ground_depth = dt_m - yellow_d_bumper_m;
      }
      const double min_gw = (yellow_d_bumper_m < 0.28) ? 0.10 : 0.16;
      const double bbox_fill = (rect_sample_px > 0 && yellow_px > 0) ?
        (static_cast<double>(yellow_px) / static_cast<double>(rect_sample_px)) : 1.0;
      const double max_gd = (bbox_fill < 0.55) ? 0.50 : 0.34;
      const bool valid_yellow_rect =
        (in_road_ratio >= 0.50) && has_metric_dist &&
        (yellow_d_bumper_m >= -0.04) && (yellow_d_bumper_m <= 1.05) &&
        (ground_w >= min_gw && ground_w <= 0.68) &&
        (ground_depth >= -0.02 && ground_depth <= max_gd);
      if (!valid_yellow_rect) {
        raw_yellow_detected = false;
        has_metric_dist = false;
      } else {
        EdgeYellowCue ycue{};
        ycue.detected = true;
        ycue.bbox = EdgeImgBox{x0, y0, x1 - x0, y1 - y0};
        ycue.d_bumper_m = yellow_d_bumper_m;
        edge_lane_tracker.evaluate_and_truncate_dead_end_yellow(
          bgr_data, img_w, img_h, stride_bytes, ycue, ground_projector, edge_res);
      }
    }

    // 5. Build EdgeObstacleBoxes from CV red boxes + YOLO red boxes & update ego obstacle queue
    int obs_count = 0;
    if (edge_res.valid) {
      std::vector<GroundDetection> cv_red_dets;
      if (enable_cv_red_fallback && in.cv_red_boxes != nullptr && in.num_cv_red_boxes > 0) {
        const int road_pad = std::max(16, cone_road_gate_pad_px);
        for (int32_t i = 0; i < in.num_cv_red_boxes; ++i) {
          const BrainCvRedBoxC & r_img = in.cv_red_boxes[i];
          if (r_img.w <= 0.0 || r_img.h <= 0.0) {
            continue;
          }
          const bool is_ne = (r_img.is_no_entry != 0);
          const double pad_y = is_ne ? crc_no_entry_pad_y_px : crc_cone_pad_y_px;
          const double u_bot = r_img.x + 0.5 * r_img.w;
          const double v_bot = std::clamp(r_img.y + r_img.h - 1.0 + pad_y, 0.0, max_v_px);
          double d_base = 0.0, y_base = 0.0;
          if (!ground_projector.pixel_to_ground(u_bot, v_bot, d_base, y_base)) {
            continue;
          }
          const double d_floor = is_ne ? 0.02 : -0.02;
          if (d_base < d_floor || d_base > 1.25 || std::abs(y_base) > 0.72) {
            continue;
          }
          const int u_l_out = std::clamp(static_cast<int>(std::lround(r_img.x - 8.0)), 0, img_w - 1);
          const int u_q1_i = std::clamp(static_cast<int>(std::lround(r_img.x + 0.25 * r_img.w)), 0, img_w - 1);
          const int u_mid_i = std::clamp(static_cast<int>(std::lround(r_img.x + 0.5 * r_img.w)), 0, img_w - 1);
          const int u_q3_i = std::clamp(static_cast<int>(std::lround(r_img.x + 0.75 * r_img.w)), 0, img_w - 1);
          const int u_r_out = std::clamp(static_cast<int>(std::lround(r_img.x + r_img.w + 8.0)), 0, img_w - 1);
          const int v_bot_i = std::clamp(static_cast<int>(std::lround(r_img.y + r_img.h - 1.0)), 0, img_h - 1);
          const int v_mid_bot_i = std::clamp(static_cast<int>(std::lround(r_img.y + 0.75 * r_img.h)), 0, img_h - 1);
          const bool on_road_contact =
            edge_res.is_pixel_on_road(u_mid_i, v_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_q1_i, v_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_q3_i, v_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_l_out, v_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_r_out, v_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_mid_i, v_mid_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_q1_i, v_mid_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_q3_i, v_mid_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_l_out, v_mid_bot_i, road_pad) ||
            edge_res.is_pixel_on_road(u_r_out, v_mid_bot_i, road_pad);
          if (!on_road_contact) {
            continue;
          }

          EdgeObstacleBox box_m{};
          box_m.is_no_entry = is_ne;
          box_m.touches_frame_border =
            (r_img.x <= 6.0) || ((r_img.x + r_img.w) >= static_cast<double>(img_w - 6)) ||
            ((r_img.y + r_img.h) >= static_cast<double>(img_h - 6));

          if (!is_ne) {
            double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0;
            double radius = 0.070;
            if (ground_projector.pixel_to_ground(r_img.x, v_bot, dl, yl) &&
              ground_projector.pixel_to_ground(r_img.x + r_img.w - 1.0, v_bot, dr, yr))
            {
              radius = std::clamp(0.5 * std::abs(yl - yr), 0.060, 0.085);
            }
            const double dc = d_base + 0.5 * radius;
            box_m.d_min = std::max(-0.02, dc - radius);
            box_m.d_max = dc + radius;
            box_m.y_min = y_base - radius;
            box_m.y_max = y_base + radius;
          } else {
            double dl = 0.0, yl = 0.0, dr = 0.0, yr = 0.0, dt_m = 0.0, yt_m = 0.0;
            double hw = 0.075;
            if (ground_projector.pixel_to_ground(r_img.x, v_bot, dl, yl) &&
              ground_projector.pixel_to_ground(r_img.x + r_img.w - 1.0, v_bot, dr, yr))
            {
              hw = std::clamp(0.5 * std::abs(yl - yr), 0.055, 0.16);
            }
            double d_hi = d_base + 0.14;
            if (ground_projector.pixel_to_ground(u_bot, std::max(0.0, r_img.y), dt_m, yt_m) &&
              dt_m > d_base)
            {
              d_hi = std::min(dt_m, d_base + std::max(0.15, no_entry_max_length_m));
            }
            box_m.d_min = d_base;
            box_m.d_max = std::max(d_base + 0.08, d_hi);
            box_m.y_min = y_base - hw;
            box_m.y_max = y_base + hw;
          }
          edge_obstacles.push_back(box_m);

          GroundDetection gd{};
          gd.type = is_ne ? SemanticObjectType::RED_NO_ENTRY : SemanticObjectType::RED_CONE;
          gd.confidence = (r_img.confidence > 0.0) ? r_img.confidence : 0.60;
          gd.d_bumper_m = 0.5 * (box_m.d_min + box_m.d_max);
          gd.y_lat_m = 0.5 * (box_m.y_min + box_m.y_max);
          gd.stamp_sec = now_sec;
          cv_red_dets.push_back(gd);
        }
      }
      // Fuse any YOLO red boxes not already matched by CV red boxes
      const RedFusionSummary red_fusion = fuse_red_obstacles_or(yolo_red_dets, cv_red_dets, 0.24);
      for (const auto & gd : red_fusion.fused_red_detections) {
        bool already_in = false;
        for (const auto & ex : edge_obstacles) {
          const double d_c = 0.5 * (ex.d_min + ex.d_max);
          const double y_c = 0.5 * (ex.y_min + ex.y_max);
          if (std::hypot(gd.d_bumper_m - d_c, gd.y_lat_m - y_c) <= 0.24) {
            already_in = true;
            break;
          }
        }
        if (!already_in) {
          EdgeObstacleBox box_m{};
          box_m.is_no_entry = (gd.type == SemanticObjectType::RED_NO_ENTRY);
          box_m.d_min = gd.d_bumper_m - gd.half_len_m;
          box_m.d_max = gd.d_bumper_m + gd.half_len_m;
          box_m.y_min = gd.y_lat_m - gd.half_wid_m;
          box_m.y_max = gd.y_lat_m + gd.half_wid_m;
          edge_obstacles.push_back(box_m);
        }
      }

      bev_dwa_planner.update_ego_obstacle_queue(edge_obstacles, edge_res.kappa_road, edge_res);
      const std::vector<EdgeObstacleBox> active_obs = bev_dwa_planner.active_ego_obstacles();
      edge_lane_tracker.apply_red_obstacles(active_obs, ground_projector, edge_dt_sec, edge_res);
      obs_count = static_cast<int>(active_obs.size());
    }

    // 6. Yellow stop evaluation & TrackStateMachine step (matches line_follower_node.cpp!)
    const bool line_detected_raw = edge_res.valid;
    const double cur_v = track_state_machine.state().odom_seen ?
      track_state_machine.state().odom_speed : motion_state.last_linear;

    const double fg_arc_now = finish_guard.total_arc_m();
    if (enable_odom_freeze_fallback &&
      last_finish_arc_at_step >= 0.0 &&
      (fg_arc_now - last_finish_arc_at_step) < 1e-4 &&
      motion_state.last_linear > 0.08 &&
      std::abs(cur_v) < 0.02 &&
      !track_state_machine.state().yellow_line_stop_active &&
      !track_state_machine.state().permanent_stop &&
      edge_dt_sec > 0.0 && edge_dt_sec <= 0.20)
    {
      finish_guard.update_motion(
        0.85 * motion_state.last_linear * edge_dt_sec,
        std::abs(motion_state.last_yaw) * edge_dt_sec);
    }
    last_finish_arc_at_step = finish_guard.total_arc_m();

    const bool dead_end = (in.yellow_dead_end != 0) || edge_res.edge_dead_end_ahead;

    const YellowStopAdvice yellow_advice = finish_guard.evaluate_yellow_stop(
      raw_yellow_detected,
      has_metric_dist,
      yellow_d_bumper_m,
      cur_v,
      dead_end,
      now_sec);

    const double eff_total_arc_m = std::max(
      finish_guard.total_arc_m(), 0.80 * bev_dwa_planner.cmd_speed_arc_m());
    const bool bev_is_finish =
      (dead_end &&
        eff_total_arc_m >= finish_guard.config().finish_min_dist_m &&
        bev_dwa_planner.cum_abs_yaw_rad() >= bev_dwa_planner.config().finish_min_cum_yaw_rad) ||
      (eff_total_arc_m >= finish_guard.config().finish_force_dist_m);

    const bool already_stopping =
      track_state_machine.state().yellow_line_stop_active ||
      track_state_machine.state().permanent_stop;
    const bool sm_yellow_trigger = already_stopping ?
      raw_yellow_detected :
      (bev_dwa_planner.is_yellow_rearmed() && yellow_advice.trigger_stop);

    const TrackStepEvents step_events =
      track_state_machine.step(sm_yellow_trigger, line_detected_raw, now_sec, bev_is_finish);
    const auto & sm_state = track_state_machine.state();

    if (step_events.yellow_stop_begin) {
      finish_guard.mark_yellow_stop_triggered();
      bev_dwa_planner.notify_yellow_stop_triggered(now_sec);
      if (bev_dwa_planner.is_in_fork_decision_phase()) {
        bev_dwa_planner.decay_fork_votes(0.35);
      } else {
        bev_dwa_planner.clear_fork_votes();
      }

      yellow_brake_entry_speed_mps = sm_state.odom_seen ?
        sm_state.odom_speed : std::abs(motion_state.last_linear);
      yellow_brake_start_arc_m = finish_guard.total_arc_m();
      yellow_brake_measure_pending = true;

      const bool fast_enough =
        finish_guard.config().enable_closed_loop_brake ?
        (!sm_state.odom_seen || (sm_state.odom_linear_x > finish_guard.config().brake_zero_cutoff_mps)) :
        (!sm_state.odom_seen || (sm_state.odom_linear_x > yellow_brake_release_speed));
      yellow_brake_active = (yellow_brake_speed > 0.0) && fast_enough;
      yellow_brake_start_sec = now_sec;
    } else if (yellow_brake_measure_pending) {
      if (step_events.odom_still_ok) {
        yellow_brake_measure_pending = false;
        const double stop_travel_m = finish_guard.total_arc_m() - yellow_brake_start_arc_m;
        finish_guard.update_measured_yellow_stop(
          yellow_brake_entry_speed_mps, stop_travel_m, now_sec);
      } else if (!step_events.yellow_hold_stop) {
        yellow_brake_measure_pending = false;
      }
    }

    if (step_events.yellow_stop_end) {
      yellow_brake_active = false;
      const int chosen = bev_dwa_planner.finalize_fork_decision();
      if (chosen != 0) {
        finish_guard.mark_fork_passed();
      }
    }

    if (step_events.yellow_hold_stop && !sm_state.permanent_stop &&
      bev_dwa_planner.is_in_fork_decision_phase())
    {
      bev_dwa_planner.update_fork_votes(bev_valid_digits, true);
    }

    // 7. Run exact BevDwaPlanner::step_edge_arc!
    const double yel_cap = (yellow_advice.pre_brake && !yellow_advice.trigger_stop) ?
      yellow_advice.speed_cap_mps : 1e9;
    const BevDwaPlanResult bev_plan = bev_dwa_planner.step_edge_arc(
      edge_res,
      edge_res.has_active_cone,
      edge_res.has_active_no_entry,
      active_pose_now,
      bev_valid_digits,
      raw_yellow_detected,
      has_metric_dist,
      yellow_d_bumper_m,
      yel_cap,
      step_events.yellow_hold_stop,
      now_sec,
      0.0,
      has_new_det_packet);

    double linear_speed = 0.0;
    double yaw_rate = 0.0;
    bool publish_stop_cmd = false;
    TrackState current_state = TrackState::TRACKING;
    double speed_cap_mps = target_speed;
    std::string active_mode_tag = bev_plan.mode_tag;
    const double a_eff_now = finish_guard.effective_brake_decel_mps2(now_sec);
    double brake_cmd_mps = 0.0;

    if (step_events.yellow_hold_stop) {
      current_state = TrackState::YELLOW_LINE_DETECTED;
      linear_speed = 0.0;
      yaw_rate = 0.0;
      publish_stop_cmd = true;
      active_mode_tag = sm_state.permanent_stop ? "finish_stop" : "yellow_stop";
      speed_cap_mps = 0.0;

      if (yellow_brake_active) {
        const double brake_elapsed = now_sec - yellow_brake_start_sec;
        if (finish_guard.config().enable_closed_loop_brake && sm_state.odom_seen) {
          const double cl_cmd = finish_guard.compute_closed_loop_brake_cmd(
            sm_state.odom_linear_x,
            brake_elapsed,
            yellow_brake_speed,
            yellow_brake_max_time_s);
          if (cl_cmd < -1e-9) {
            publish_stop_cmd = false;
            linear_speed = cl_cmd;
            brake_cmd_mps = cl_cmd;
          } else {
            yellow_brake_active = false;
          }
        } else {
          const bool reverse_guard =
            sm_state.odom_seen && sm_state.odom_linear_x <= 0.01;
          const bool slow_enough =
            yellow_brake_release_speed > 0.0 &&
            brake_elapsed >= 0.04 &&
            sm_state.odom_seen &&
            sm_state.odom_linear_x <= yellow_brake_release_speed;
          const bool timeout =
            yellow_brake_max_time_s > 0.0 && brake_elapsed >= yellow_brake_max_time_s;
          if (reverse_guard || slow_enough || timeout) {
            yellow_brake_active = false;
          } else {
            publish_stop_cmd = false;
            linear_speed = brake_pulse_on(brake_elapsed) ? -yellow_brake_speed : 0.0;
            brake_cmd_mps = linear_speed;
          }
        }
      }
      motion_controller.notify_external_speed(0.0, now_sec);
    } else if (bev_plan.escape_active) {
      current_state = line_detected_raw ? TrackState::TRACKING : step_events.base_state;
      linear_speed = bev_plan.linear_speed_mps;
      yaw_rate = bev_plan.yaw_rate_rps;
      publish_stop_cmd = false;
      speed_cap_mps = std::abs(linear_speed);
      motion_controller.notify_external_speed(linear_speed, now_sec);
    } else if (line_detected_raw) {
      current_state = TrackState::TRACKING;
      linear_speed = bev_plan.linear_speed_mps;
      yaw_rate = bev_plan.yaw_rate_rps;
      publish_stop_cmd = false;
      speed_cap_mps = bev_plan.speed_cap_mps;
      motion_controller.notify_external_speed(linear_speed, now_sec);
    } else {
      current_state = step_events.base_state;
      const MotionCommand cmd =
        motion_controller.compute_lost_line_command(step_events.since_line_detection, motion_state);
      linear_speed = cmd.linear_speed;
      yaw_rate = cmd.yaw_rate;
      publish_stop_cmd = cmd.publish_stop;
      active_mode_tag = "edge_lost";
      speed_cap_mps = linear_speed;
      motion_controller.notify_external_speed(linear_speed, now_sec);
    }

    const bool yellow_stop_now = step_events.yellow_stop_now;
    MotionController::record_motion(yellow_stop_now, linear_speed, yaw_rate, motion_state);
    track_state_machine.commit_state(current_state);

    // Project corridor bracket around lookahead slice for HUD consistency
    double c_left_m = 0.5 * default_lane_width_m;
    double c_right_m = -0.5 * default_lane_width_m;
    double c_target_y_m = bev_plan.lookahead_y_m;
    for (const auto & sl : bev_plan.corridor_slices) {
      if (sl.valid && sl.d_m >= bev_plan.lookahead_m - 0.02) {
        c_left_m = sl.y_safe_left;
        c_right_m = sl.y_safe_right;
        c_target_y_m = sl.y_target;
        break;
      }
    }
    {
      const double ref_d = std::max(0.12, bev_plan.lookahead_m);
      double ul = 0.0, vl = 0.0, ur = 0.0, vr = 0.0, ut = 0.0, vt = 0.0;
      if (ground_projector.ground_to_pixel(ref_d, c_left_m, ul, vl) &&
        ground_projector.ground_to_pixel(ref_d, c_right_m, ur, vr) &&
        ground_projector.ground_to_pixel(ref_d, c_target_y_m, ut, vt))
      {
        out.corridor_left_px = static_cast<int32_t>(std::lround(ul));
        out.corridor_right_px = static_cast<int32_t>(std::lround(ur));
        out.corridor_ref_px = static_cast<int32_t>(std::lround(ut));
        out.corridor_row_y = static_cast<int32_t>(std::lround(vt));
      }
    }

    out.v_cmd = linear_speed;
    out.w_cmd = yaw_rate;
    out.state = static_cast<int32_t>(current_state);
    out.publish_stop = publish_stop_cmd ? 1 : 0;
    out.corridor_left_m = c_left_m;
    out.corridor_right_m = c_right_m;
    out.corridor_target_y_m = c_target_y_m;
    out.lane_left_m = 0.5 * bev_plan.measured_lane_width_m;
    out.lane_right_m = -0.5 * bev_plan.measured_lane_width_m;
    out.speed_cap_mps = speed_cap_mps;
    out.active_digit = bev_plan.target_digit;
    out.digit_target_active = bev_plan.digit_target_active ? 1 : 0;
    out.obstacle_count = obs_count;
    out.near_obstacle_count = bev_plan.has_near_obstacle ? obs_count : 0;
    out.far_obstacle_count = 0;
    out.has_blocking_obstacle = bev_plan.has_near_obstacle ? 1 : 0;
    out.preferred_branch = bev_dwa_planner.committed_branch();
    out.finish_armed = (eff_total_arc_m >= finish_guard.config().finish_min_dist_m) ? 1 : 0;
    out.permanent_stop = sm_state.permanent_stop ? 1 : 0;
    out.yellow_stop_active = sm_state.yellow_line_stop_active ? 1 : 0;
    out.yellow_brake_active = yellow_brake_active ? 1 : 0;
    out.yellow_count = sm_state.yellow_line_detection_count;
    out.yellow_dist_valid = has_metric_dist ? 1 : 0;
    out.yellow_is_finish = bev_is_finish ? 1 : 0;
    out.yellow_rearmed = bev_dwa_planner.is_yellow_rearmed() ? 1 : 0;
    out.yellow_d_bumper_m = has_metric_dist ? yellow_d_bumper_m : -1.0;
    out.total_arc_m = eff_total_arc_m;
    out.friction_scale = finish_guard.friction_scale();
    out.effective_brake_decel = a_eff_now;
    out.v_safe_cap_mps = finish_guard.compute_safe_speed_ceiling(clear_preview_dist_m, 0.0, now_sec);
    out.clear_path_score = edge_res.straight_free_len_m;
    out.brake_cmd_mps = brake_cmd_mps;
    out.effective_brake_decel_mps2 = a_eff_now;

    std::string yphase = "none";
    if (step_events.yellow_hold_stop) {
      if (yellow_brake_active) {
        yphase = "braking";
      } else if (sm_state.permanent_stop) {
        yphase = "finished";
      } else {
        yphase = "stopped";
      }
    } else if (bev_dwa_planner.is_yellow_rearmed() && yellow_advice.pre_brake) {
      yphase = "pre_brake";
    }

    copy_str(out.state_name, sizeof(out.state_name), track_state_to_string(current_state));
    copy_str(out.active_mode_tag, sizeof(out.active_mode_tag), active_mode_tag);
    copy_str(out.yellow_phase, sizeof(out.yellow_phase), yphase);
    copy_str(out.cbf_limiting_source, sizeof(out.cbf_limiting_source), "none");

    // Populate image-space edge overlays for simulator HUD
    const int32_t lim = std::max(0, max_pts);
    if (out_left_uv != nullptr && out_left_n != nullptr) {
      const int32_t n = std::min(lim, static_cast<int32_t>(edge_res.left_edge_px.size()));
      *out_left_n = n;
      for (int32_t i = 0; i < n; ++i) {
        out_left_uv[i * 2 + 0] = edge_res.left_edge_px[static_cast<size_t>(i)].u;
        out_left_uv[i * 2 + 1] = edge_res.left_edge_px[static_cast<size_t>(i)].v;
      }
    }
    if (out_right_uv != nullptr && out_right_n != nullptr) {
      const int32_t n = std::min(lim, static_cast<int32_t>(edge_res.right_edge_px.size()));
      *out_right_n = n;
      for (int32_t i = 0; i < n; ++i) {
        out_right_uv[i * 2 + 0] = edge_res.right_edge_px[static_cast<size_t>(i)].u;
        out_right_uv[i * 2 + 1] = edge_res.right_edge_px[static_cast<size_t>(i)].v;
      }
    }
    if (out_center_uv != nullptr && out_center_n != nullptr) {
      const int32_t n = std::min(lim, static_cast<int32_t>(edge_res.center_px.size()));
      *out_center_n = n;
      for (int32_t i = 0; i < n; ++i) {
        out_center_uv[i * 2 + 0] = edge_res.center_px[static_cast<size_t>(i)].u;
        out_center_uv[i * 2 + 1] = edge_res.center_px[static_cast<size_t>(i)].v;
      }
    }
    if (out_kappa_cmd != nullptr) {
      *out_kappa_cmd = bev_plan.chosen_kappa;
    }
    if (out_phase != nullptr) {
      *out_phase = static_cast<int32_t>(bev_plan.phase);
    }
  }
};

}  // namespace

extern "C" {

BRAIN_API void * brain_create()
{
  return new BrainInstance();
}

BRAIN_API void brain_destroy(void * handle)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  delete inst;
}

BRAIN_API void brain_reset(void * handle, double now_sec)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return;
  }
  inst->reset(now_sec);
}

BRAIN_API int32_t brain_set_param_double(void * handle, const char * name, double value)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || name == nullptr || !std::isfinite(value)) {
    return -1;
  }
  const std::string k(name);

  if (k == "target_speed") {
    inst->target_speed = value;
  } else if (k == "max_speed") {
    inst->max_speed = value;
  } else if (k == "min_speed") {
    inst->min_speed = value;
  } else if (k == "max_yaw_rate") {
    inst->max_yaw_rate = value;
  } else if (k == "speed_gain_damping") {
    inst->speed_gain_damping = value;
  } else if (k == "roi_top_ratio") {
    inst->roi_top_ratio = value;
  } else if (k == "roi_bottom_ratio") {
    inst->roi_bottom_ratio = value;
  } else if (k == "yellow_roi_bottom_ratio") {
    inst->yellow_roi_bottom_ratio = value;
  } else if (k == "far_band_top_ratio") {
    inst->far_band_top_ratio = value;
  } else if (k == "far_band_bottom_ratio") {
    inst->far_band_bottom_ratio = value;
  } else if (k == "near_band_top_ratio") {
    inst->near_band_top_ratio = value;
  } else if (k == "near_band_bottom_ratio") {
    inst->near_band_bottom_ratio = value;
  } else if (k == "near_band_weight") {
    inst->near_band_weight = value;
  } else if (k == "far_band_weight") {
    inst->far_band_weight = value;
  } else if (k == "wide_road_ratio_threshold") {
    inst->wide_road_ratio_threshold = value;
  } else if (k == "reverse_curve_min_error") {
    inst->reverse_curve_min_error = value;
  } else if (k == "reverse_curve_threshold") {
    inst->reverse_curve_threshold = value;
  } else if (k == "low_confidence_threshold") {
    inst->low_confidence_threshold = value;
  } else if (k == "low_confidence_speed") {
    inst->low_confidence_speed = value;
  } else if (k == "low_confidence_yaw_hold") {
    inst->low_confidence_yaw_hold = value;
  } else if (k == "yellow_stop_duration") {
    inst->yellow_stop_duration = value;
  } else if (k == "yellow_stop_min_time") {
    inst->yellow_stop_min_time = value;
  } else if (k == "odom_still_threshold") {
    inst->odom_still_threshold = value;
  } else if (k == "odom_still_hold") {
    inst->odom_still_hold = value;
  } else if (k == "odom_max_age_sec") {
    inst->odom_max_age_sec = value;
  } else if (k == "yellow_max_hold_sec") {
    inst->yellow_max_hold_sec = value;
  } else if (k == "yellow_brake_speed") {
    inst->yellow_brake_speed = value;
  } else if (k == "yellow_brake_period_s") {
    inst->yellow_brake_period_s = value;
  } else if (k == "yellow_brake_pulse_s") {
    inst->yellow_brake_pulse_s = value;
  } else if (k == "yellow_brake_release_speed") {
    inst->yellow_brake_release_speed = value;
  } else if (k == "yellow_brake_max_time_s") {
    inst->yellow_brake_max_time_s = value;
  } else if (k == "line_lost_stop_time") {
    inst->line_lost_stop_time = value;
  } else if (k == "line_lost_forward_speed") {
    inst->line_lost_forward_speed = value;
  } else if (k == "line_lost_yaw_hold_factor") {
    inst->line_lost_yaw_hold_factor = value;
  } else if (k == "line_lost_slow_time") {
    inst->line_lost_slow_time = value;
  } else if (k == "line_lost_slow_factor") {
    inst->line_lost_slow_factor = value;
  } else if (k == "line_lost_full_stop_time") {
    inst->line_lost_full_stop_time = value;
  } else if (k == "lost_line_safe_speed") {
    inst->lost_line_safe_speed = value;
  } else if (k == "lost_line_safe_stop_time") {
    inst->lost_line_safe_stop_time = value;
  } else if (k == "cam_height_m") {
    inst->cam_height_m = value;
  } else if (k == "cam_pitch_deg") {
    inst->cam_pitch_deg = value;
  } else if (k == "focal_px") {
    inst->focal_px = value;
  } else if (k == "cam_cx") {
    inst->cam_cx = value;
  } else if (k == "cam_cy") {
    inst->cam_cy = value;
  } else if (k == "front_overhang_m") {
    inst->front_overhang_m = value;
  } else if (k == "obstacle_merge_radius_m") {
    inst->obstacle_merge_radius_m = value;
  } else if (k == "obstacle_memory_ttl_sec") {
    inst->obstacle_memory_ttl_sec = value;
  } else if (k == "car_length_m") {
    inst->car_length_m = value;
  } else if (k == "rear_axle_to_bumper_m") {
    inst->rear_axle_to_bumper_m = value;
  } else if (k == "obstacle_rear_keep_margin_m") {
    inst->obstacle_rear_keep_margin_m = value;
  } else if (k == "car_width_m") {
    inst->car_width_m = value;
  } else if (k == "default_lane_width_m") {
    inst->default_lane_width_m = value;
  } else if (k == "border_margin_m") {
    inst->border_margin_m = value;
  } else if (k == "cone_margin_m") {
    inst->cone_margin_m = value;
  } else if (k == "no_entry_margin_m") {
    inst->no_entry_margin_m = value;
  } else if (k == "obstacle_lookahead_m") {
    inst->obstacle_lookahead_m = value;
  } else if (k == "obstacle_steer_horizon_m") {
    inst->obstacle_steer_horizon_m = value;
  } else if (k == "obstacle_curve_min_horizon_m") {
    inst->obstacle_curve_min_horizon_m = value;
  } else if (k == "obstacle_stagger_gap_m") {
    inst->obstacle_stagger_gap_m = value;
  } else if (k == "obstacle_rear_keep_m") {
    inst->obstacle_rear_keep_m = value;
  } else if (k == "obstacle_speed_mps") {
    inst->obstacle_speed_mps = value;
  } else if (k == "no_entry_speed_mps") {
    inst->no_entry_speed_mps = value;
  } else if (k == "straight_obstacle_speed_mps") {
    inst->straight_obstacle_speed_mps = value;
  } else if (k == "obs_realign_trigger_dist_m") {
    inst->obs_realign_trigger_dist_m = value;
  } else if (k == "obs_realign_lat_margin_m") {
    inst->obs_realign_lat_margin_m = value;
  } else if (k == "curve_cone_tactical_rev_dist_m") {
    inst->curve_cone_tactical_rev_dist_m = value;
  } else if (k == "blocked_creep_speed_mps") {
    inst->blocked_creep_speed_mps = value;
  } else if (k == "fork_outer_time_penalty_s") {
    inst->fork_outer_time_penalty_s = value;
  } else if (k == "fork_commit_dist_m") {
    inst->fork_commit_dist_m = value;
  } else if (k == "digit_min_conf") {
    inst->digit_min_conf = value;
  } else if (k == "digit_lookahead_max_m") {
    inst->digit_lookahead_max_m = value;
  } else if (k == "max_digit_lateral_shift_m") {
    inst->max_digit_lateral_shift_m = value;
  } else if (k == "digit_approach_speed_mps") {
    inst->digit_approach_speed_mps = value;
  } else if (k == "forward_memory_ttl_sec") {
    inst->forward_memory_ttl_sec = value;
  } else if (k == "corridor_kp_y") {
    inst->corridor_kp_y = value;
  } else if (k == "corridor_heading_gain") {
    inst->corridor_heading_gain = value;
  } else if (k == "cbf_wheelbase_m") {
    inst->cbf_wheelbase_m = value;
  } else if (k == "cbf_max_steer_deg") {
    inst->cbf_max_steer_deg = value;
  } else if (k == "cbf_step_dt_sec") {
    inst->cbf_step_dt_sec = value;
  } else if (k == "cbf_gamma") {
    inst->cbf_gamma = value;
  } else if (k == "crc_no_entry_pad_y_px") {
    inst->crc_no_entry_pad_y_px = value;
  } else if (k == "crc_cone_pad_y_px") {
    inst->crc_cone_pad_y_px = value;
  } else if (k == "crc_yellow_pad_y_px") {
    inst->crc_yellow_pad_y_px = value;
  } else if (k == "detection_timeout_sec") {
    inst->detection_timeout_sec = value;
  } else if (k == "odom_scale_factor") {
    inst->odom_scale_factor = value;
  } else if (k == "finish_min_dist_m") {
    inst->finish_min_dist_m = value;
  } else if (k == "finish_force_dist_m") {
    inst->finish_force_dist_m = value;
  } else if (k == "finish_min_cum_yaw_rad") {
    inst->finish_min_cum_yaw_rad = value;
  } else if (k == "yellow_pre_brake_dist_m") {
    inst->yellow_pre_brake_dist_m = value;
  } else if (k == "yellow_creep_speed_mps") {
    inst->yellow_creep_speed_mps = value;
  } else if (k == "yellow_final_ramp_dist_m") {
    inst->yellow_final_ramp_dist_m = value;
  } else if (k == "yellow_final_creep_speed_mps") {
    inst->yellow_final_creep_speed_mps = value;
  } else if (k == "yellow_brake_decel_mps2") {
    inst->yellow_brake_decel_mps2 = value;
  } else if (k == "voltage_decel_slope") {
    inst->voltage_decel_slope = value;
  } else if (k == "yellow_control_latency_s") {
    inst->yellow_control_latency_s = value;
  } else if (k == "yellow_bumper_margin_m") {
    inst->yellow_bumper_margin_m = value;
  } else if (k == "yellow_rearm_dist_m") {
    inst->yellow_rearm_dist_m = value;
  } else if (k == "brake_damping_gain") {
    inst->brake_damping_gain = value;
  } else if (k == "brake_min_cmd_mps") {
    inst->brake_min_cmd_mps = value;
  } else if (k == "brake_zero_cutoff_mps") {
    inst->brake_zero_cutoff_mps = value;
  } else if (k == "bev_wheelbase_m") {
    inst->bev_wheelbase_m = value;
  } else if (k == "bev_kappa_max_left") {
    inst->bev_kappa_max_left = value;
  } else if (k == "bev_kappa_max_right") {
    inst->bev_kappa_max_right = value;
  } else if (k == "bev_control_latency_s") {
    inst->bev_control_latency_s = value;
  } else if (k == "bev_imu_yaw_kp") {
    inst->bev_imu_yaw_kp = value;
  } else if (k == "bev_steer_launch_v_floor") {
    inst->bev_steer_launch_v_floor = value;
  } else if (k == "bev_max_lat_accel_mps2") {
    inst->bev_max_lat_accel_mps2 = value;
  } else if (k == "bev_memory_ttl_sec") {
    inst->bev_memory_ttl_sec = value;
  } else if (k == "bev_centerline_bias") {
    inst->bev_centerline_bias = value;
  } else if (k == "bev_rollout_horizon_m") {
    inst->bev_rollout_horizon_m = value;
  } else if (k == "bev_lookahead_min_m") {
    inst->bev_lookahead_min_m = value;
  } else if (k == "bev_lookahead_time_s") {
    inst->bev_lookahead_time_s = value;
  } else if (k == "bev_curv_ff_gain") {
    inst->bev_curv_ff_gain = value;
  } else if (k == "bev_stanley_k_y") {
    inst->bev_stanley_k_y = value;
  } else if (k == "pp_lookahead_base_m") {
    inst->pp_lookahead_base_m = value;
  } else if (k == "pp_lookahead_speed_gain") {
    inst->pp_lookahead_speed_gain = value;
  } else if (k == "pp_curv_ff_gain") {
    inst->pp_curv_ff_gain = value;
  } else if (k == "pp_lookahead_min_m") {
    inst->pp_lookahead_min_m = value;
  } else if (k == "pp_lookahead_max_m") {
    inst->pp_lookahead_max_m = value;
  } else if (k == "edge_max_dk_rate") {
    inst->edge_max_dk_rate = value;
  } else if (k == "edge_dark_ratio") {
    inst->edge_dark_ratio = value;
  } else if (k == "edge_glare_max_width_excess_m") {
    inst->edge_glare_max_width_excess_m = value;
  } else if (k == "cone_bypass_wall_margin_m") {
    inst->cone_bypass_wall_margin_m = value;
  } else if (k == "cone_curve_inside_bias_m") {
    inst->cone_curve_inside_bias_m = value;
  } else if (k == "cone_bypass_lead_in_m") {
    inst->cone_bypass_lead_in_m = value;
  } else if (k == "cone_bypass_hold_after_m") {
    inst->cone_bypass_hold_after_m = value;
  } else if (k == "cone_bypass_decay_rate_mps") {
    inst->cone_bypass_decay_rate_mps = value;
  } else if (k == "cone_min_intrusion_m") {
    inst->cone_min_intrusion_m = value;
  } else if (k == "curve_expand_gain") {
    inst->curve_expand_gain = value;
  } else if (k == "curve_expand_max_m") {
    inst->curve_expand_max_m = value;
  } else if (k == "curve_cone_ignore_margin_m") {
    inst->curve_cone_ignore_margin_m = value;
  } else if (k == "no_entry_max_length_m") {
    inst->no_entry_max_length_m = value;
  } else if (k == "digit_commit_dist_m") {
    inst->digit_commit_dist_m = value;
  } else if (k == "digit_pass_hold_m") {
    inst->digit_pass_hold_m = value;
  } else if (k == "digit_plateau_half_len_m") {
    inst->digit_plateau_half_len_m = value;
  } else if (k == "digit_border_margin_m") {
    inst->digit_border_margin_m = value;
  } else if (k == "digit_max_kappa") {
    inst->digit_max_kappa = value;
  } else if (k == "obs_digit_sep_m") {
    inst->obs_digit_sep_m = value;
  } else if (k == "fork_digit_overshoot_m") {
    inst->fork_digit_overshoot_m = value;
  } else if (k == "fork_digit_max_dist_m") {
    inst->fork_digit_max_dist_m = value;
  } else if (k == "fork_digit_max_shift_m") {
    inst->fork_digit_max_shift_m = value;
  } else if (k == "yellow_digit_gate_dist_m") {
    inst->yellow_digit_gate_dist_m = value;
  } else if (k == "t_turn_min_right_kappa") {
    inst->t_turn_min_right_kappa = value;
  } else if (k == "escape_reverse_kappa") {
    inst->escape_reverse_kappa = value;
  } else if (k == "escape_reverse_speed_mps") {
    inst->escape_reverse_speed_mps = value;
  } else if (k == "escape_reverse_dur_sec") {
    inst->escape_reverse_dur_sec = value;
  } else if (k == "escape_min_dur_sec") {
    inst->escape_min_dur_sec = value;
  } else if (k == "stall_detect_sec") {
    inst->stall_detect_sec = value;
  } else if (k == "lost_escape_sec") {
    inst->lost_escape_sec = value;
  } else if (k == "escape_reset_arc_m") {
    inst->escape_reset_arc_m = value;
  } else if (k == "clear_straight_speed") {
    inst->clear_straight_speed = value;
  } else if (k == "clear_preview_dist_m") {
    inst->clear_preview_dist_m = value;
  } else if (k == "max_accel_mps2") {
    inst->max_accel_mps2 = value;
  } else if (k == "max_decel_mps2") {
    inst->max_decel_mps2 = value;
  } else if (k == "active_decel_kp") {
    inst->active_decel_kp = value;
  } else {
    return 0;
  }

  inst->params_dirty = true;
  return 1;
}

BRAIN_API int32_t brain_set_param_int(void * handle, const char * name, int32_t value)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || name == nullptr) {
    return -1;
  }
  const std::string k(name);

  if (k == "yellow_clear_frames") {
    inst->yellow_clear_frames_required = value;
  } else if (k == "fork_outer_branch") {
    inst->fork_outer_branch = value;
  } else if (k == "fork_manual_branch") {
    inst->fork_manual_branch = value;
  } else if (k == "fork_min_votes") {
    inst->fork_min_votes = value;
  } else if (k == "digit_min_frames") {
    inst->digit_min_frames = value;
  } else if (k == "cbf_horizon_steps") {
    inst->cbf_horizon_steps = value;
  } else if (k == "reverse_curve_confirm_frames") {
    inst->reverse_curve_confirm_frames = std::max(1, value);
  } else if (k == "reverse_curve_clear_frames") {
    inst->reverse_curve_clear_frames = std::max(1, value);
  } else if (k == "image_width") {
    inst->image_width = std::max(1, value);
  } else if (k == "image_height") {
    inst->image_height = std::max(1, value);
  } else if (k == "edge_grad_thresh") {
    inst->edge_grad_thresh = value;
  } else if (k == "blue_margin") {
    inst->blue_margin = value;
  } else if (k == "red_wall_margin") {
    inst->red_wall_margin = value;
  } else if (k == "edge_glare_blue_b_minus_r") {
    inst->edge_glare_blue_b_minus_r = value;
  } else if (k == "edge_glare_blue_b_minus_g") {
    inst->edge_glare_blue_b_minus_g = value;
  } else if (k == "edge_glare_row_jump_px") {
    inst->edge_glare_row_jump_px = value;
  } else if (k == "cone_road_gate_pad_px") {
    inst->cone_road_gate_pad_px = value;
  } else if (k == "yellow_h_low") {
    inst->yellow_h_low = std::clamp(value, 0, 180);
  } else if (k == "yellow_h_high") {
    inst->yellow_h_high = std::clamp(value, 0, 180);
  } else if (k == "yellow_s_min") {
    inst->yellow_s_min = std::clamp(value, 0, 255);
  } else if (k == "yellow_v_min") {
    inst->yellow_v_min = std::clamp(value, 0, 255);
  } else if (k == "digit_min_confirm_obs") {
    inst->digit_min_confirm_obs = std::max(1, value);
  } else if (k == "max_escape_retries") {
    inst->max_escape_retries = std::max(0, value);
  } else {
    // Allow integer YAML values for double parameters (e.g. focal_px: 325)
    return brain_set_param_double(handle, name, static_cast<double>(value));
  }

  inst->params_dirty = true;
  return 1;
}

BRAIN_API int32_t brain_set_param_bool(void * handle, const char * name, int32_t value)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || name == nullptr) {
    return -1;
  }
  const bool b = (value != 0);
  const std::string k(name);

  if (k == "enable_obstacle_memory") {
    inst->enable_obstacle_memory = b;
  } else if (k == "enable_cv_red_fallback") {
    inst->enable_cv_red_fallback = b;
  } else if (k == "allow_dual_digit_cover") {
    inst->allow_dual_digit_cover = b;
  } else if (k == "enable_cbf_shield") {
    inst->enable_cbf_shield = b;
  } else if (k == "enable_risk_aware_decision") {
    inst->enable_risk_aware_decision = b;
  } else if (k == "enable_brake_adaptation") {
    inst->enable_brake_adaptation = b;
  } else if (k == "yellow_require_odom_still") {
    inst->yellow_require_odom_still = b;
  } else if (k == "use_homography") {
    inst->use_homography = b;
  } else if (k == "lost_line_safe_mode") {
    inst->lost_line_safe_mode = b;
  } else if (k == "enable_continuous_curve_assist") {
    inst->enable_continuous_curve_assist = b;
  } else if (k == "enable_width_adaptive_fusion") {
    inst->enable_width_adaptive_fusion = b;
  } else if (k == "enable_sqrt_brake_envelope") {
    inst->enable_sqrt_brake_envelope = b;
  } else if (k == "enable_closed_loop_brake") {
    inst->enable_closed_loop_brake = b;
  } else if (k == "enable_clear_path_speed") {
    inst->enable_clear_path_speed = b;
  } else if (k == "enable_anti_stall_escape") {
    inst->enable_anti_stall_escape = b;
  } else if (k == "enable_obs_realign_reverse") {
    inst->enable_obs_realign_reverse = b;
  } else if (k == "enable_curve_cone_tactical_reverse") {
    inst->enable_curve_cone_tactical_reverse = b;
  } else if (k == "enable_curve_cone_inner_guard") {
    inst->enable_curve_cone_inner_guard = b;
  } else if (k == "enable_sharp_curve_agile_steer") {
    inst->enable_sharp_curve_agile_steer = b;
  } else if (k == "enable_shadow_edge_guard") {
    inst->enable_shadow_edge_guard = b;
  } else if (k == "enable_edge_geo_straightener") {
    inst->enable_edge_geo_straightener = b;
  } else if (k == "enable_odom_freeze_fallback") {
    inst->enable_odom_freeze_fallback = b;
  } else if (k == "enable_concentric_curve_mode") {
    inst->enable_concentric_curve_mode = b;
  } else if (k == "enable_fork_digit_capture") {
    inst->enable_fork_digit_capture = b;
  } else {
    return 0;
  }

  inst->params_dirty = true;
  return 1;
}

BRAIN_API int32_t brain_set_param_string(void * handle, const char * name, const char * value)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || name == nullptr || value == nullptr) {
    return -1;
  }
  const std::string k(name);
  const std::string v(value);

  if (k == "bev_planner_mode") {
    inst->bev_planner_mode = v;
  } else if (k == "steering_controller_mode") {
    inst->steering_controller_mode = v;
  } else if (k == "track_mode") {
    inst->track_mode = v;
  } else if (k == "lane_seg_mode") {
    inst->lane_seg_mode = v;
  } else if (k == "yellow_detect_mode") {
    inst->yellow_detect_mode = v;
  } else {
    return 0;
  }

  inst->params_dirty = true;
  return 1;
}

BRAIN_API int32_t brain_set_homography(void * handle, const double * h9, int32_t enable)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || h9 == nullptr) {
    return -1;
  }
  inst->homography_matrix.assign(h9, h9 + 9);
  inst->use_homography = (enable != 0);
  inst->params_dirty = true;
  inst->sync_configs();
  return inst->ground_projector.using_homography() ? 1 : 0;
}

BRAIN_API int32_t brain_step(
  void * handle,
  const BrainStepInput * in,
  BrainStepOutput * out)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || in == nullptr || out == nullptr) {
    return -1;
  }
  inst->step(*in, *out);
  return 0;
}

BRAIN_API int32_t brain_step_edge_arc(
  void * handle,
  const uint8_t * bgr_data,
  int32_t img_w,
  int32_t img_h,
  int32_t stride_bytes,
  const BrainStepInput * in,
  int32_t yel_x,
  int32_t yel_y,
  int32_t yel_w,
  int32_t yel_h,
  int32_t has_new_det_packet,
  BrainStepOutput * out,
  int32_t * out_left_uv,
  int32_t * out_left_n,
  int32_t * out_right_uv,
  int32_t * out_right_n,
  int32_t * out_center_uv,
  int32_t * out_center_n,
  int32_t max_pts,
  double * out_kappa_cmd,
  int32_t * out_phase)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || in == nullptr || out == nullptr) {
    return -1;
  }
  inst->step_edge_arc_frame(
    bgr_data, img_w, img_h, stride_bytes, *in,
    yel_x, yel_y, yel_w, yel_h, has_new_det_packet != 0,
    *out, out_left_uv, out_left_n, out_right_uv, out_right_n,
    out_center_uv, out_center_n, max_pts, out_kappa_cmd, out_phase);
  return 0;
}

BRAIN_API int32_t brain_get_preferred_branch(void * handle)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return 0;
  }
  if (inst->params_dirty) {
    inst->sync_configs();
  }
  return inst->bev_dwa_planner.committed_branch();
}

BRAIN_API int32_t brain_pixel_to_ground(
  void * handle,
  double u,
  double v,
  double * d_bumper_m_out,
  double * y_lat_m_out)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr || d_bumper_m_out == nullptr || y_lat_m_out == nullptr) {
    return 0;
  }
  if (inst->params_dirty) {
    inst->sync_configs();
  }
  double d = 0.0;
  double y = 0.0;
  if (!inst->ground_projector.pixel_to_ground(u, v, d, y)) {
    return 0;
  }
  *d_bumper_m_out = d;
  *y_lat_m_out = y;
  return 1;
}

struct BevDwaStepOutC
{
  double linear_speed_mps;
  double yaw_rate_rps;
  double chosen_kappa;
  double chosen_safe_len_m;
  double min_wall_clearance_m;
  double min_obs_clearance_m;
  double rel_yaw_rad;
  double goal_yaw_rad;
  double measured_lane_width_m;
  int32_t phase;
  int32_t committed_branch;
  int32_t has_feasible_arc;
  int32_t has_near_obstacle;
  int32_t is_finish_line;
  int32_t yellow_rearmed;
  int32_t goal_yaw_active;
  char mode_tag[32];
  double chosen_kappa2;
  double chosen_s_split_m;
  int32_t feasible_arc_count;
  int32_t _pad_k2;
};

BRAIN_API int32_t bev_dwa_reset_c(
  void * handle,
  double now_sec,
  double x,
  double y,
  double yaw)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return -1;
  }
  if (inst->params_dirty) {
    inst->sync_configs();
  }
  line_follower::VehiclePose2D p{true, x, y, yaw, 0.0, 0.0, now_sec};
  inst->bev_dwa_planner.reset(now_sec, p);
  return 0;
}

BRAIN_API int32_t bev_dwa_finalize_fork_c(void * handle)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return 0;
  }
  return inst->bev_dwa_planner.finalize_fork_decision();
}

BRAIN_API int32_t bev_dwa_notify_yellow_stop_c(void * handle)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return -1;
  }
  inst->bev_dwa_planner.notify_yellow_stop_triggered();
  inst->bev_dwa_planner.clear_fork_votes();
  return 0;
}

BRAIN_API int32_t bev_dwa_notify_yellow_stop_at_c(void * handle, double now_sec)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return -1;
  }
  inst->bev_dwa_planner.notify_yellow_stop_triggered(now_sec);
  inst->bev_dwa_planner.clear_fork_votes();
  return 0;
}

BRAIN_API int32_t bev_dwa_update_fork_votes_c(
  void * handle,
  const double * digits_5,
  int32_t num_digits,
  int32_t is_stationary)
{
  auto * inst = static_cast<BrainInstance *>(handle);
  if (inst == nullptr) {
    return -1;
  }
  std::vector<line_follower::GroundDetection> dets;
  if (digits_5 != nullptr && num_digits > 0) {
    dets.reserve(static_cast<size_t>(num_digits));
    for (int32_t i = 0; i < num_digits; ++i) {
      line_follower::GroundDetection gd{};
      gd.type = line_follower::SemanticObjectType::BONUS_DIGIT;
      gd.d_bumper_m = digits_5[i * 5 + 0];
      gd.y_lat_m = digits_5[i * 5 + 1];
      gd.digit = static_cast<int>(std::lround(digits_5[i * 5 + 2]));
      gd.confidence = digits_5[i * 5 + 3];
      gd.stamp_sec = digits_5[i * 5 + 4];
      dets.push_back(gd);
    }
  }
  inst->bev_dwa_planner.update_fork_votes(dets, is_stationary != 0);
  return 0;
}

struct EdgeEvalOutputC
{
  int32_t valid;
  int32_t y_road_ref;
  int32_t dark_luma_thresh;
  int32_t road_top_v;
  double road_max_d_m;
  double measured_lane_width_m;
  double kappa_road;
  double radius_m;
  double lat_err_m;
  double heading_err_rad;
  double straight_free_len_m;
  int32_t clean_straight;
  int32_t t_junction_right_open;
  int32_t edge_dead_end_ahead;
  double black_yellow_ratio;
  double lookahead_x_m;
  double lookahead_y_m;
  double kappa_cmd;
  double v_cmd;
  double w_cmd;
  int32_t left_px_count;
  int32_t right_px_count;
  int32_t center_count;
  int32_t elapsed_us;
};

BRAIN_API int32_t eval_edge_lane_frame(
  const uint8_t * bgr_data,
  int32_t img_w,
  int32_t img_h,
  int32_t stride_bytes,
  const double * homography_9,
  double roi_top_ratio,
  int32_t blue_margin,
  int32_t edge_grad_thresh,
  double edge_dark_ratio,
  int32_t yellow_detected,
  int32_t yel_x,
  int32_t yel_y,
  int32_t yel_w,
  int32_t yel_h,
  double yellow_d_bumper_m,
  const double * obs_5,
  int32_t num_obs,
  int32_t branch_bias,
  int32_t force_right_t_turn,
  int32_t reset_tracker,
  double pp_lookahead_base_m,
  double pp_lookahead_speed_gain,
  double pp_curv_ff_gain,
  double target_speed,
  double max_lat_accel_mps2,
  EdgeEvalOutputC * out,
  int32_t * out_left_uv,
  int32_t max_left_pts,
  int32_t * out_right_uv,
  int32_t max_right_pts,
  double * out_center_dy,
  int32_t * out_center_uv,
  int32_t max_center_pts,
  int32_t * out_row_spans)
{
  if (bgr_data == nullptr || homography_9 == nullptr || out == nullptr) {
    return -1;
  }
  const auto t0 = std::chrono::steady_clock::now();

  static line_follower::EdgeLaneTracker tracker;
  static line_follower::BevDwaPlanner planner;
  if (reset_tracker != 0) {
    tracker.reset();
    planner.reset(0.0);
  }

  line_follower::GroundProjector projector;
  std::vector<double> hvec(homography_9, homography_9 + 9);
  projector.set_homography_from_vector(hvec, true);

  line_follower::EdgeLaneConfig ecfg{};
  ecfg.roi_top_ratio = roi_top_ratio;
  ecfg.blue_margin = blue_margin;
  ecfg.edge_grad_thresh = edge_grad_thresh;
  ecfg.edge_dark_ratio = edge_dark_ratio;
  tracker.set_config(ecfg);

  line_follower::BevDwaConfig bcfg{};
  bcfg.steering_controller_mode = "edge_arc";
  bcfg.pp_lookahead_base_m = pp_lookahead_base_m;
  bcfg.pp_lookahead_speed_gain = pp_lookahead_speed_gain;
  bcfg.pp_curv_ff_gain = pp_curv_ff_gain;
  bcfg.cruise_speed_mps = target_speed;
  bcfg.max_lat_accel_mps2 = max_lat_accel_mps2;
  planner.set_config(bcfg);

  line_follower::EdgeYellowCue ycue{};
  ycue.detected = (yellow_detected != 0);
  ycue.bbox = line_follower::EdgeImgBox{yel_x, yel_y, yel_w, yel_h};
  ycue.d_bumper_m = yellow_d_bumper_m;

  std::vector<line_follower::EdgeObstacleBox> obstacles;
  if (obs_5 != nullptr && num_obs > 0) {
    obstacles.reserve(static_cast<size_t>(num_obs));
    for (int32_t i = 0; i < num_obs; ++i) {
      line_follower::EdgeObstacleBox ob{};
      ob.d_min = obs_5[i * 5 + 0];
      ob.d_max = obs_5[i * 5 + 1];
      ob.y_min = obs_5[i * 5 + 2];
      ob.y_max = obs_5[i * 5 + 3];
      ob.is_no_entry = (obs_5[i * 5 + 4] > 0.5);
      obstacles.push_back(ob);
    }
  }

  std::vector<line_follower::EdgeImgBox> no_exempt;
  auto res = tracker.track(
    bgr_data, img_w, img_h, stride_bytes, projector, no_exempt,
    ycue, obstacles, branch_bias, force_right_t_turn != 0, 0.033);

  static double sim_now = 0.0;
  sim_now += 0.033;
  line_follower::VehiclePose2D pose{};
  std::vector<line_follower::GroundDetection> no_digits;
  const bool has_cone = res.has_active_cone;
  const bool has_ne = res.has_active_no_entry;
  const auto plan = planner.step_edge_arc(
    res, has_cone, has_ne, pose, no_digits,
    ycue.detected, ycue.detected && yellow_d_bumper_m > 0.01, yellow_d_bumper_m,
    1e9, false, sim_now);

  const auto t1 = std::chrono::steady_clock::now();
  const int32_t us = static_cast<int32_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());

  out->valid = res.valid ? 1 : 0;
  out->y_road_ref = res.y_road_ref;
  out->dark_luma_thresh = res.dark_luma_thresh;
  out->road_top_v = res.road_top_v;
  out->road_max_d_m = res.road_max_d_m;
  out->measured_lane_width_m = res.measured_lane_width_m;
  out->kappa_road = res.kappa_road;
  out->radius_m = res.radius_m;
  out->lat_err_m = res.lat_err_m;
  out->heading_err_rad = res.heading_err_rad;
  out->straight_free_len_m = res.straight_free_len_m;
  out->clean_straight = res.clean_straight ? 1 : 0;
  out->t_junction_right_open = res.t_junction_right_open ? 1 : 0;
  out->edge_dead_end_ahead = res.edge_dead_end_ahead ? 1 : 0;
  out->black_yellow_ratio = res.black_yellow_ratio;
  out->lookahead_x_m = plan.lookahead_x_m;
  out->lookahead_y_m = plan.lookahead_y_m;
  out->kappa_cmd = plan.chosen_kappa;
  out->v_cmd = plan.linear_speed_mps;
  out->w_cmd = plan.yaw_rate_rps;
  out->elapsed_us = us;

  const int32_t nl = std::min(max_left_pts, static_cast<int32_t>(res.left_edge_px.size()));
  out->left_px_count = nl;
  if (out_left_uv != nullptr) {
    for (int32_t i = 0; i < nl; ++i) {
      out_left_uv[i * 2 + 0] = res.left_edge_px[static_cast<size_t>(i)].u;
      out_left_uv[i * 2 + 1] = res.left_edge_px[static_cast<size_t>(i)].v;
    }
  }

  const int32_t nr = std::min(max_right_pts, static_cast<int32_t>(res.right_edge_px.size()));
  out->right_px_count = nr;
  if (out_right_uv != nullptr) {
    for (int32_t i = 0; i < nr; ++i) {
      out_right_uv[i * 2 + 0] = res.right_edge_px[static_cast<size_t>(i)].u;
      out_right_uv[i * 2 + 1] = res.right_edge_px[static_cast<size_t>(i)].v;
    }
  }

  const int32_t nc = std::min(max_center_pts, static_cast<int32_t>(res.centerline.size()));
  out->center_count = nc;
  if (out_center_dy != nullptr) {
    for (int32_t i = 0; i < nc; ++i) {
      out_center_dy[i * 2 + 0] = res.centerline[static_cast<size_t>(i)].d_m;
      out_center_dy[i * 2 + 1] = res.centerline[static_cast<size_t>(i)].y_m;
    }
  }
  const int32_t ncp = std::min(max_center_pts, static_cast<int32_t>(res.center_px.size()));
  if (out_center_uv != nullptr) {
    for (int32_t i = 0; i < ncp; ++i) {
      out_center_uv[i * 2 + 0] = res.center_px[static_cast<size_t>(i)].u;
      out_center_uv[i * 2 + 1] = res.center_px[static_cast<size_t>(i)].v;
    }
  }
  if (out_row_spans != nullptr &&
    static_cast<int>(res.row_u_min.size()) == img_h &&
    static_cast<int>(res.row_u_max.size()) == img_h)
  {
    for (int32_t v = 0; v < img_h; ++v) {
      out_row_spans[v * 2 + 0] = res.row_u_min[static_cast<size_t>(v)];
      out_row_spans[v * 2 + 1] = res.row_u_max[static_cast<size_t>(v)];
    }
  }
  return ncp;
}

}  // extern "C"
