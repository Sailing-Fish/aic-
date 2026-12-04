#include "line_follower/bev_dwa_planner.hpp"
#include "line_follower/edge_lane_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
namespace line_follower
{

namespace
{

constexpr double kPi = 3.14159265358979323846;
double clamp_d(double v, double lo, double hi)
{
  return std::max(lo, std::min(v, hi));
}

inline void propagate_rear_axle_pt(
  double & d_bumper,
  double & y_lat,
  double L_r,
  double ds,
  double dlat,
  double dyaw)
{
  const double x_old = (d_bumper + L_r) - ds;
  const double y_old = y_lat - dlat;
  const double cd = std::cos(dyaw);
  const double sd = std::sin(dyaw);
  d_bumper = (x_old * cd + y_old * sd) - L_r;
  y_lat = -x_old * sd + y_old * cd;
}

// Task7: distance-dependent vote weight. Far blurry discs must never out-vote the clear
// near-range frames once the car closes in (so a distant mis-read of "8" can be flipped).
double digit_dist_weight(double d_m)
{
  if (d_m > 0.55) {
    return 0.20;
  }
  if (d_m >= 0.44) {
    return 0.20 + (0.55 - d_m) / (0.55 - 0.44) * 0.80;  // 0.20 -> 1.0
  }
  if (d_m >= 0.16) {
    return 1.50;  // golden high-definition zone
  }
  return 0.60;  // very close / partly cropped: still usable but no longer decisive
}

// Task7 (fork hardening): from a weighted digit histogram, return the effective value. If the
// dominant mode holds >=55% of the vote, trust it; otherwise fall back to the posterior
// expectation E[D] so a near-tie cannot be decided by a couple of stray far-range detections.
double fork_effective_value(
  const std::array<double, 9> & votes,
  int & out_mode,
  double & out_mode_share)
{
  double sum = 0.0;
  double exp_d = 0.0;
  int mode = 0;
  double mode_v = 0.0;
  for (int c = 1; c <= 8; ++c) {
    const double v = votes[static_cast<size_t>(c)];
    sum += v;
    exp_d += static_cast<double>(c) * v;
    if (v > mode_v) {
      mode_v = v;
      mode = c;
    }
  }
  out_mode = mode;
  if (sum <= 1e-9) {
    out_mode_share = 0.0;
    return 0.0;
  }
  exp_d /= sum;
  out_mode_share = mode_v / sum;
  return (out_mode_share >= 0.55) ? static_cast<double>(mode) : exp_d;
}

}  // namespace

BevDwaPlanner::BevDwaPlanner()
{
  set_config(BevDwaConfig{});
  reset(0.0);
}

BevDwaPlanner::BevDwaPlanner(const BevDwaConfig & config)
{
  set_config(config);
  reset(0.0);
}

void BevDwaPlanner::set_config(const BevDwaConfig & config)
{
  config_ = config;
  if (config_.steering_controller_mode != "dwa" &&
    config_.steering_controller_mode != "pure_pursuit")
  {
    config_.steering_controller_mode = "edge_arc";
  }
  config_.pp_lookahead_base_m = std::clamp(config_.pp_lookahead_base_m, 0.08, 0.60);
  config_.pp_lookahead_speed_gain = std::clamp(config_.pp_lookahead_speed_gain, 0.0, 1.2);
  config_.pp_lookahead_min_m = std::clamp(config_.pp_lookahead_min_m, 0.08, 0.45);
  config_.pp_lookahead_max_m = std::clamp(
    config_.pp_lookahead_max_m, config_.pp_lookahead_min_m, 0.70);
  config_.pp_curv_ff_gain = std::clamp(config_.pp_curv_ff_gain, 0.0, 0.90);
  config_.edge_max_dk_rate = std::clamp(config_.edge_max_dk_rate, 4.0, 40.0);
  config_.obs_realign_trigger_dist_m = std::clamp(config_.obs_realign_trigger_dist_m, 0.04, 0.30);
  config_.obs_realign_lat_margin_m = std::clamp(config_.obs_realign_lat_margin_m, 0.0, 0.06);
  config_.curve_cone_tactical_rev_dist_m = std::clamp(config_.curve_cone_tactical_rev_dist_m, 0.03, 0.14);
  config_.fork_manual_branch =
    (config_.fork_manual_branch < 0) ? -1 : ((config_.fork_manual_branch > 0) ? +1 : 0);
  config_.fork_digit_overshoot_m = std::clamp(config_.fork_digit_overshoot_m, 0.0, 0.25);
  config_.fork_digit_max_dist_m = std::clamp(config_.fork_digit_max_dist_m, 0.20, 0.90);
  config_.fork_digit_max_shift_m = std::clamp(config_.fork_digit_max_shift_m, 0.05, 0.35);
  config_.digit_max_kappa = std::clamp(config_.digit_max_kappa, 0.4, 2.8);
  config_.yellow_digit_gate_dist_m = std::clamp(config_.yellow_digit_gate_dist_m, 0.15, 1.50);
  config_.wheelbase_m = std::max(0.05, config_.wheelbase_m);
  config_.car_width_m = std::max(0.08, config_.car_width_m);
  config_.car_length_m = std::max(0.10, config_.car_length_m);
  config_.kappa_max_left = std::max(0.5, config_.kappa_max_left);
  config_.kappa_max_right = std::max(0.5, config_.kappa_max_right);
  config_.max_yaw_rate = std::max(0.3, config_.max_yaw_rate);
  config_.num_arc_samples = std::clamp(config_.num_arc_samples, 9, 61);
  if (config_.num_arc_samples % 2 == 0) {
    config_.num_arc_samples += 1;
  }
  config_.rollout_horizon_m = std::clamp(config_.rollout_horizon_m, 0.40, 1.20);
  config_.rollout_step_m = std::clamp(config_.rollout_step_m, 0.015, 0.05);
  config_.bev_memory_ttl_sec = std::clamp(config_.bev_memory_ttl_sec, 0.10, 3.50);
  config_.cruise_speed_mps = std::clamp(config_.cruise_speed_mps, 0.10, config_.max_speed_mps);
  config_.clear_straight_speed_mps = std::clamp(
    config_.clear_straight_speed_mps, config_.cruise_speed_mps, config_.max_speed_mps);
  config_.max_lat_accel_mps2 = std::max(0.15, config_.max_lat_accel_mps2);
  config_.max_accel_mps2 = std::max(0.15, config_.max_accel_mps2);
  config_.max_decel_mps2 = std::max(0.30, config_.max_decel_mps2);
  config_.finish_min_cum_yaw_rad = std::max(0.0, config_.finish_min_cum_yaw_rad);
  config_.yellow_rearm_dist_m = std::max(0.10, config_.yellow_rearm_dist_m);
  config_.lookahead_min_m = std::clamp(config_.lookahead_min_m, 0.16, 0.55);
  config_.lookahead_time_s = std::clamp(config_.lookahead_time_s, 0.0, 1.50);
  config_.curv_ff_gain = std::clamp(config_.curv_ff_gain, 0.0, 1.50);
  config_.stanley_k_y = std::clamp(config_.stanley_k_y, 0.0, 4.0);
  config_.border_margin_m = std::clamp(config_.border_margin_m, 0.0, 0.08);
  config_.cone_margin_m = std::clamp(config_.cone_margin_m, 0.0, 0.10);
  config_.no_entry_margin_m = std::clamp(config_.no_entry_margin_m, 0.0, 0.12);
}

void BevDwaPlanner::reset(double now_sec, const VehiclePose2D & start_pose)
{
  locked_digit_val_ = 0;
  locked_digit_y_ = 0.0;
  locked_digit_d_ = 0.0;
  locked_digit_hits_ = 0;
  locked_digit_misses_ = 0;
  cand_digit_val_ = 0;
  cand_digit_streak_ = 0;
  digit_slots_.clear();
  ego_obstacles_.clear();
  cmd_speed_arc_m_ = 0.0;
  edge_frame_begun_ = false;
  edge_frame_dt_ = 0.033;
  frame_ds_ = 0.0;
  frame_dlat_ = 0.0;
  frame_dyaw_ = 0.0;
  digit_slowdown_cap_mps_ = 1e9;
  split_dual_branch_frames_ = 0;

  has_prev_pose_ = start_pose.valid;
  prev_pose_ = start_pose;
  last_step_sec_ = now_sec;

  rel_yaw_rad_ = 0.0;
  cum_abs_yaw_rad_ = 0.0;
  total_arc_m_ = 0.0;
  rel_x_west_m_ = 0.0;
  rel_y_north_m_ = 0.0;

  dist_since_yellow_m_ = 1e6;
  yellow_absent_frames_ = 10;
  yellow_visual_exited_ = true;
  yellow_stop_begin_sec_ = -1e9;

  phase_ = (config_.track_mode == "roundabout") ?
    TopologyPhase::RB1_APPROACH : TopologyPhase::CRUISE_START;
  committed_branch_ = 0;
  phase_arc_m_ = 0.0;
  phase_abs_yaw_rad_ = 0.0;
  phase_seen_wide_split_ = false;
  north_stem_arc_m_ = 0.0;

  clear_fork_votes();

  prev_kappa_ = 0.0;
  has_edge_kappa_ = false;
  last_speed_cmd_ = 0.0;
  stall_accum_sec_ = 0.0;
  lost_accum_sec_ = 0.0;
  last_frame_open_road_ = false;
  odom_freeze_accum_sec_ = 0.0;
  escape_active_ = false;
  escape_elapsed_sec_ = 0.0;
  escape_clear_frames_ = 0;
  escape_recovery_arc_m_ = 0.0;
  escape_retries_used_ = 0;
  escape_locked_rev_kappa_ = 0.0;

  obs_realign_active_ = false;
  obs_realign_is_tactical_ = false;
  obs_realign_elapsed_sec_ = 0.0;
  obs_realign_rev_dist_m_ = 0.0;
  obs_realign_cooldown_rem_ = 0.0;
  obs_realign_clear_arc_m_ = 0.0;
  obs_realign_retries_used_ = 0;
  obs_realign_pass_side_ = 0;
  obs_realign_rev_kappa_ = 0.0;

  curve_mem_k_ = 0.0;
  curve_mem_age_sec_ = 99.0;
  curve_straight_sec_ = 0.0;

  prev_obs_pass_side_ = 0;
  prev_obs_d_ = 0.0;
  prev_obs_y_ = 0.0;
  prev_obs_miss_frames_ = 10;
}

void BevDwaPlanner::reset_preflight()
{
  preflight_ = PreFlightStatus{};
  gyro_bias_sum_ = 0.0;
  gyro_bias_count_ = 0;
}

double BevDwaPlanner::wrap_angle_rad(double a)
{
  while (a > kPi) {
    a -= 2.0 * kPi;
  }
  while (a < -kPi) {
    a += 2.0 * kPi;
  }
  return a;
}

void BevDwaPlanner::clear_fork_votes()
{
  left_digit_votes_.fill(0.0);
  right_digit_votes_.fill(0.0);
  left_digit_hits_.fill(0);
  right_digit_hits_.fill(0);
  best_left_digit_ = 0;
  best_left_votes_ = 0;
  best_right_digit_ = 0;
  best_right_votes_ = 0;
  left_digit_d_m_ = 0.0;
  left_digit_y_m_ = 0.0;
  has_left_digit_pos_ = false;
  right_digit_d_m_ = 0.0;
  right_digit_y_m_ = 0.0;
  has_right_digit_pos_ = false;
  fork_digit_capture_active_ = false;
  fork_digit_id_ = 0;
  fork_digit_d_m_ = 0.0;
  fork_digit_y_m_ = 0.0;
  fork_digit_arc_start_ = 0.0;
  fork_digit_init_d_m_ = 0.0;
  fork_digit_cmd_dist_m_ = 0.0;
  fork_digit_elapsed_sec_ = 0.0;
  last_fork_vote_arc_m_ = -1e9;
}

void BevDwaPlanner::decay_fork_votes(double factor)
{
  if ((total_arc_m_ - last_fork_vote_arc_m_) > 0.80) {
    clear_fork_votes();
    return;
  }
  const double f = clamp_d(factor, 0.0, 1.0);
  if (f <= 1e-6) {
    clear_fork_votes();
    return;
  }
  for (size_t d = 0; d < left_digit_votes_.size(); ++d) {
    left_digit_votes_[d] *= f;
    right_digit_votes_[d] *= f;
    if (left_digit_hits_[d] > 0) {
      const int min_keep = (left_digit_hits_[d] >= 2) ? 2 : 1;
      left_digit_hits_[d] = std::max(
        min_keep, static_cast<int>(std::lround(left_digit_hits_[d] * f)));
    }
    if (right_digit_hits_[d] > 0) {
      const int min_keep = (right_digit_hits_[d] >= 2) ? 2 : 1;
      right_digit_hits_[d] = std::max(
        min_keep, static_cast<int>(std::lround(right_digit_hits_[d] * f)));
    }
  }
  best_left_digit_ = 0;
  best_left_votes_ = 0;
  best_right_digit_ = 0;
  best_right_votes_ = 0;
  double best_lw = 0.0;
  double best_rw = 0.0;
  for (int d = 8; d >= 1; --d) {
    const double lw = left_digit_votes_[static_cast<size_t>(d)];
    if (lw > best_lw + 1e-6) {
      best_lw = lw;
      best_left_digit_ = d;
      best_left_votes_ = left_digit_hits_[static_cast<size_t>(d)];
    }
    const double rw = right_digit_votes_[static_cast<size_t>(d)];
    if (rw > best_rw + 1e-6) {
      best_rw = rw;
      best_right_digit_ = d;
      best_right_votes_ = right_digit_hits_[static_cast<size_t>(d)];
    }
  }
}

void BevDwaPlanner::update_standstill_check_from_edge(
  const EdgeLaneResult & edge_res,
  const VehiclePose2D & pose)
{
  const bool use_raw_imu = pose.has_raw_imu_gyro && std::isfinite(pose.raw_imu_gyro_z);
  const double gyro_sample = use_raw_imu ? pose.raw_imu_gyro_z : pose.angular_w;
  const bool motion_still = (!pose.valid) || (std::abs(pose.linear_v) < 0.015);
  if ((pose.valid || use_raw_imu) && motion_still && std::isfinite(gyro_sample)) {
    if (std::abs(gyro_sample) < 0.25 && gyro_bias_count_ < 120) {
      gyro_bias_sum_ += gyro_sample;
      gyro_bias_count_++;
      preflight_.standstill_samples = gyro_bias_count_;
      preflight_.gyro_bias_rps = clamp_d(
        gyro_bias_sum_ / static_cast<double>(gyro_bias_count_), -0.12, 0.12);
      preflight_.gyro_calibrated = (gyro_bias_count_ >= 15);
    }
  }

  if (edge_res.valid && edge_res.centerline.size() >= 4U) {
    preflight_.checked = true;
    preflight_.measured_lane_width_m = edge_res.measured_lane_width_m;
    preflight_.measured_center_y_m = edge_res.lat_err_m;
    const double angle_deg = edge_res.heading_err_rad * (180.0 / kPi);
    preflight_.measured_edge_angle_deg = angle_deg;

    const double w_err = std::abs(preflight_.measured_lane_width_m - config_.nominal_lane_width_m);
    const bool w_ok = (w_err <= config_.preflight_width_tol_m);
    const bool c_ok = (std::abs(preflight_.measured_center_y_m) <= config_.preflight_center_tol_m);
    const bool a_ok = (std::abs(angle_deg) <= 10.0);
    preflight_.homography_ok = w_ok && a_ok;

    if (!w_ok) {
      char buf[128];
      std::snprintf(
        buf, sizeof(buf), "EDGE width=%.3fm (expect %.3f+/-%.3fm): check cam pitch/H",
        preflight_.measured_lane_width_m, config_.nominal_lane_width_m, config_.preflight_width_tol_m);
      preflight_.warning_msg = buf;
    } else if (!a_ok) {
      char buf[128];
      std::snprintf(
        buf, sizeof(buf), "EDGE road yaw=%.1fdeg: car/cam misaligned", angle_deg);
      preflight_.warning_msg = buf;
    } else if (!c_ok) {
      char buf[128];
      std::snprintf(
        buf, sizeof(buf), "EDGE center=%+.3fm (off-center start)", preflight_.measured_center_y_m);
      preflight_.warning_msg = buf;
    } else {
      preflight_.warning_msg.clear();
    }
  }
}

int BevDwaPlanner::active_branch_bias() const
{
  if (fork_digit_capture_active_) {
    return 0;
  }
  switch (phase_) {
    case TopologyPhase::FORK_RIGHT_ENTER:
    case TopologyPhase::FORK_T_RIGHT_TURN:
      return +1;
    case TopologyPhase::FORK_LEFT_UTURN:
      return (committed_branch_ < 0) ? -1 : 0;
    case TopologyPhase::RB1_ACTIVE:
    case TopologyPhase::RB2_ACTIVE:
      return committed_branch_;
    default:
      return 0;
  }
}

void BevDwaPlanner::get_edge_compass_hints(
  bool & out_goal_active,
  double & out_goal_local_rad,
  bool & out_forbid_reverse,
  double & out_reverse_local_rad) const
{
  double goal_yaw = 0.0;
  bool goal_active = false;
  bool forbid_rev = false;
  double rev_yaw = kPi;
  int dummy_branch = 0;
  compute_topology_compass(goal_yaw, goal_active, forbid_rev, rev_yaw, dummy_branch);
  out_goal_active = goal_active;
  out_goal_local_rad = wrap_angle_rad(goal_yaw - rel_yaw_rad_);
  out_forbid_reverse = forbid_rev;
  out_reverse_local_rad = wrap_angle_rad(rev_yaw - rel_yaw_rad_);
}

void BevDwaPlanner::update_fork_votes(
  const std::vector<GroundDetection> & detections,
  bool is_stationary_at_yellow)
{
  std::vector<const GroundDetection *> valid;
  valid.reserve(detections.size());
  double y_min = 1e9;
  double y_max = -1e9;

  for (const auto & gd : detections) {
    if (gd.type != SemanticObjectType::BONUS_DIGIT) {
      continue;
    }
    if (gd.digit < 1 || gd.digit > 8 || gd.confidence < config_.digit_min_conf) {
      continue;
    }
    if (gd.d_bumper_m < 0.12 || gd.d_bumper_m > 1.25) {
      continue;
    }
    // Stationary stop bonus weights must come strictly from post-stop frames!
    if (is_stationary_at_yellow && yellow_stop_begin_sec_ > 0.0 &&
      gd.stamp_sec > 0.0 && gd.stamp_sec < yellow_stop_begin_sec_)
    {
      continue;
    }
    valid.push_back(&gd);
    y_min = std::min(y_min, gd.y_lat_m);
    y_max = std::max(y_max, gd.y_lat_m);
  }

  const bool use_midpoint_split = (valid.size() >= 2U) && ((y_max - y_min) >= 0.08);
  const double y_split = 0.5 * (y_min + y_max);
  const int hit_inc = is_stationary_at_yellow ? 2 : 1;

  for (const GroundDetection * gd : valid) {
    const double w = static_cast<double>(hit_inc) * clamp_d(gd->confidence, 0.20, 1.0);
    bool is_left_side = false;
    bool side_known = false;
    if (use_midpoint_split) {
      is_left_side = (gd->y_lat_m >= y_split);
      side_known = true;
    } else if (gd->y_lat_m > 0.025) {
      is_left_side = true;
      side_known = true;
    } else if (gd->y_lat_m < -0.025) {
      is_left_side = false;
      side_known = true;
    }
    if (!side_known) {
      continue;
    }
    if (is_left_side) {
      last_fork_vote_arc_m_ = total_arc_m_;
      left_digit_votes_[static_cast<size_t>(gd->digit)] += w;
      left_digit_hits_[static_cast<size_t>(gd->digit)] += hit_inc;
      if (!has_left_digit_pos_) {
        left_digit_d_m_ = gd->d_bumper_m;
        left_digit_y_m_ = gd->y_lat_m;
        has_left_digit_pos_ = true;
      } else {
        left_digit_d_m_ = 0.55 * left_digit_d_m_ + 0.45 * gd->d_bumper_m;
        left_digit_y_m_ = 0.55 * left_digit_y_m_ + 0.45 * gd->y_lat_m;
      }
    } else {
      last_fork_vote_arc_m_ = total_arc_m_;
      right_digit_votes_[static_cast<size_t>(gd->digit)] += w;
      right_digit_hits_[static_cast<size_t>(gd->digit)] += hit_inc;
      if (!has_right_digit_pos_) {
        right_digit_d_m_ = gd->d_bumper_m;
        right_digit_y_m_ = gd->y_lat_m;
        has_right_digit_pos_ = true;
      } else {
        right_digit_d_m_ = 0.55 * right_digit_d_m_ + 0.45 * gd->d_bumper_m;
        right_digit_y_m_ = 0.55 * right_digit_y_m_ + 0.45 * gd->y_lat_m;
      }
    }
  }

  best_left_digit_ = 0;
  best_left_votes_ = 0;
  best_right_digit_ = 0;
  best_right_votes_ = 0;
  double best_lw = 0.0;
  double best_rw = 0.0;
  // Scan descending 8..1 so ties strictly favor the LARGER bonus digit!
  for (int d = 8; d >= 1; --d) {
    const double lw = left_digit_votes_[static_cast<size_t>(d)];
    if (lw > best_lw + 1e-6) {
      best_lw = lw;
      best_left_digit_ = d;
      best_left_votes_ = left_digit_hits_[static_cast<size_t>(d)];
    }
    const double rw = right_digit_votes_[static_cast<size_t>(d)];
    if (rw > best_rw + 1e-6) {
      best_rw = rw;
      best_right_digit_ = d;
      best_right_votes_ = right_digit_hits_[static_cast<size_t>(d)];
    }
  }
}

bool BevDwaPlanner::is_in_fork_decision_phase() const
{
  if (config_.track_mode == "fork") {
    return phase_ == TopologyPhase::CRUISE_START;
  }
  return (phase_ == TopologyPhase::RB1_APPROACH) ||
    (phase_ == TopologyPhase::RB2_APPROACH) ||
    (phase_ == TopologyPhase::RB_UTURN && phase_abs_yaw_rad_ > 1.80 && total_arc_m_ > 4.0);
}

int BevDwaPlanner::finalize_fork_decision()
{
  if (!is_in_fork_decision_phase()) {
    return 0;
  }
  const bool left_ok = (best_left_digit_ >= 1 && best_left_votes_ >= config_.fork_min_votes);
  const bool right_ok = (best_right_digit_ >= 1 && best_right_votes_ >= config_.fork_min_votes);

  if (!left_ok && !right_ok) {
    // Allow manual branch override to commit at actual fork/RB entrance yellow stops
    // even when zero digits are placed/detected (still skipping early straight yellow at s~0.77m).
    const bool allow_manual_no_digit =
      (config_.fork_manual_branch != 0) &&
      ((config_.track_mode == "fork" && phase_ == TopologyPhase::CRUISE_START && total_arc_m_ >= 1.50) ||
       (config_.track_mode == "roundabout" &&
         (phase_ == TopologyPhase::RB1_APPROACH || phase_ == TopologyPhase::RB2_APPROACH ||
          (phase_ == TopologyPhase::RB_UTURN && phase_abs_yaw_rad_ > 1.80 && total_arc_m_ > 4.0))));
    if (!allow_manual_no_digit) {
      return 0;
    }
  }

  // Task7: ambiguous /胶着 fork votes decide by posterior expectation E[D] instead of a bare
  // argmax that a couple of stray far-range detections could swing. Single-side missing still
  // uses the documented E[missing] = 4.5 fallback.
  int left_mode = 0;
  int right_mode = 0;
  double left_share = 0.0;
  double right_share = 0.0;
  const double left_ev = fork_effective_value(left_digit_votes_, left_mode, left_share);
  const double right_ev = fork_effective_value(right_digit_votes_, right_mode, right_share);
  const double eff_left = left_ok ? left_ev : 4.5;
  const double eff_right = right_ok ? right_ev : 4.5;

  const double left_pen = (config_.fork_outer_branch < 0) ? config_.fork_outer_time_penalty_s : 0.0;
  const double right_pen = (config_.fork_outer_branch > 0) ? config_.fork_outer_time_penalty_s : 0.0;

  const double left_risk = has_left_digit_pos_ ?
    digit_obstacle_risk_s(left_digit_d_m_, left_digit_y_m_) : 0.0;
  const double right_risk = has_right_digit_pos_ ?
    digit_obstacle_risk_s(right_digit_d_m_, right_digit_y_m_) : 0.0;

  const double net_left = 5.0 * eff_left - left_pen - left_risk;
  const double net_right = 5.0 * eff_right - right_pen - right_risk;

  const int chosen = (config_.fork_manual_branch != 0) ?
    config_.fork_manual_branch : ((net_left > net_right + 1e-6) ? -1 : +1);
  committed_branch_ = chosen;

  // Transition topology phase on fork commitment (zero yellow-count dependence!)
  if (config_.track_mode == "fork") {
    if (phase_ == TopologyPhase::CRUISE_START) {
      phase_ = (chosen > 0) ? TopologyPhase::FORK_RIGHT_ENTER : TopologyPhase::FORK_LEFT_UTURN;
      phase_arc_m_ = 0.0;
      phase_abs_yaw_rad_ = 0.0;
      phase_seen_wide_split_ = false;
      north_stem_arc_m_ = 0.0;
    }
  } else {
    // Roundabout mode: distinguish RB1 vs RB2 cleanly (with fallback if RB2 yellow arrives near RB_UTURN exit)
    if (phase_ == TopologyPhase::RB1_APPROACH) {
      phase_ = TopologyPhase::RB1_ACTIVE;
      phase_arc_m_ = 0.0;
      phase_abs_yaw_rad_ = 0.0;
      phase_seen_wide_split_ = false;
      north_stem_arc_m_ = 0.0;
    } else if (phase_ == TopologyPhase::RB2_APPROACH ||
      (phase_ == TopologyPhase::RB_UTURN && phase_abs_yaw_rad_ > 1.80 && total_arc_m_ > 4.0))
    {
      phase_ = TopologyPhase::RB2_ACTIVE;
      phase_arc_m_ = 0.0;
      phase_abs_yaw_rad_ = 0.0;
      phase_seen_wide_split_ = false;
      north_stem_arc_m_ = 0.0;
    }
  }

  // Stage-1 Fork/RB Digit Capture: keep heading aligned to win-side digit until the car
  // actually centers & rolls over it before releasing branch_bias for Stage-2 cornering.
  fork_digit_capture_active_ = false;
  if (config_.enable_fork_digit_capture) {
    const bool use_left = (chosen < 0);
    const bool has_pos = use_left ? has_left_digit_pos_ : has_right_digit_pos_;
    const double dig_d = use_left ? left_digit_d_m_ : right_digit_d_m_;
    const double dig_y = use_left ? left_digit_y_m_ : right_digit_y_m_;
    const int dig_id = use_left ? best_left_digit_ : best_right_digit_;
    if (has_pos && dig_d >= 0.08 && dig_d <= 0.75) {
      fork_digit_capture_active_ = true;
      fork_digit_id_ = (dig_id > 0) ? dig_id : 5;
      fork_digit_d_m_ = dig_d;
      fork_digit_y_m_ = dig_y;
      fork_digit_arc_start_ = phase_arc_m_;
      fork_digit_init_d_m_ = dig_d;
      fork_digit_cmd_dist_m_ = 0.0;
      fork_digit_elapsed_sec_ = 0.0;
    }
  }

  return chosen;
}

void BevDwaPlanner::notify_yellow_stop_triggered(double now_sec)
{
  dist_since_yellow_m_ = 0.0;
  yellow_absent_frames_ = 0;
  yellow_visual_exited_ = false;
  yellow_stop_begin_sec_ = now_sec;
  last_speed_cmd_ = 0.0;
  stall_accum_sec_ = 0.0;
  lost_accum_sec_ = 0.0;
  last_frame_open_road_ = false;
  odom_freeze_accum_sec_ = 0.0;
  escape_active_ = false;
  escape_clear_frames_ = 0;
  escape_locked_rev_kappa_ = 0.0;
  obs_realign_active_ = false;
  obs_realign_is_tactical_ = false;
  obs_realign_elapsed_sec_ = 0.0;
  obs_realign_rev_dist_m_ = 0.0;
}

void BevDwaPlanner::update_yellow_visual_state(
  bool yellow_visible,
  bool yellow_dist_valid,
  double d_yellow_m)
{
  if (!yellow_visible) {
    yellow_absent_frames_++;
    if (yellow_absent_frames_ >= 3) {
      yellow_visual_exited_ = true;
    }
  } else {
    yellow_absent_frames_ = 0;
    // A brand-new yellow line appearing far ahead (> 0.35m) after moving >= 0.25m also counts as exited
    if (yellow_dist_valid && d_yellow_m > 0.35 && dist_since_yellow_m_ >= config_.yellow_rearm_dist_m) {
      yellow_visual_exited_ = true;
    }
  }
}

bool BevDwaPlanner::is_yellow_rearmed() const
{
  return (dist_since_yellow_m_ >= config_.yellow_rearm_dist_m) && yellow_visual_exited_;
}

void BevDwaPlanner::update_heading_and_topology(
  const VehiclePose2D & pose,
  double dt,
  double width_m,
  double visual_yaw_rad,
  bool clean_straight,
  double straight_free_len_m,
  bool t_junction_right_open,
  bool is_holding_yellow_stop)
{
  // 1) Update relative heading & arc length (prefer clean raw IMU gyro-Z when available;
  //    fall back to EKF/odom yaw diff when raw gyro is absent)
  double dyaw = 0.0;
  double ds_fwd = 0.0;
  const bool use_raw_imu = pose.has_raw_imu_gyro && std::isfinite(pose.raw_imu_gyro_z);
  const double bias_corr = preflight_.gyro_calibrated ? (preflight_.gyro_bias_rps * dt) : 0.0;
  if (dt > 0.0 && dt < 0.35 && use_raw_imu && (has_prev_pose_ || pose.valid)) {
    const double raw_dyaw_imu = clamp_d(pose.raw_imu_gyro_z * dt - bias_corr, -0.35, 0.35);
    dyaw = raw_dyaw_imu;
    if ((pose.valid && std::abs(pose.linear_v) >= 0.015) || std::abs(dyaw) >= 0.002) {
      rel_yaw_rad_ = wrap_angle_rad(rel_yaw_rad_ + dyaw);
      cum_abs_yaw_rad_ += std::abs(dyaw);
      phase_abs_yaw_rad_ += std::abs(dyaw);
    }
  }
  if (has_prev_pose_ && pose.valid && dt > 0.0 && dt < 0.35) {
    const double raw_dyaw = wrap_angle_rad(pose.yaw - prev_pose_.yaw);
    const bool cross_source = (pose.source_id != 0 && prev_pose_.source_id != 0 &&
                               pose.source_id != prev_pose_.source_id);
    const bool yaw_spike = (dt < 0.25 && std::abs(raw_dyaw) > 0.55);
    const bool use_odom_fallback = (cross_source || yaw_spike);
    if (!use_raw_imu) {
      const double eff_raw_dyaw = use_odom_fallback ? pose.angular_w * dt : raw_dyaw;
      dyaw = eff_raw_dyaw - bias_corr;
      if (std::abs(pose.linear_v) >= 0.015 || std::abs(eff_raw_dyaw) >= 0.004) {
        rel_yaw_rad_ = wrap_angle_rad(rel_yaw_rad_ + dyaw);
        cum_abs_yaw_rad_ += std::abs(dyaw);
        phase_abs_yaw_rad_ += std::abs(dyaw);
      }
    }

    const double dx = pose.x - prev_pose_.x;
    const double dy = pose.y - prev_pose_.y;
    const double ds_pos = std::hypot(dx, dy);
    if (!use_odom_fallback && ds_pos > 1e-4 && ds_pos < 0.5) {
      ds_fwd = std::max(0.0, dx * std::cos(pose.yaw) + dy * std::sin(pose.yaw));
    } else if (pose.linear_v > 0.015) {
      ds_fwd = pose.linear_v * dt;
    }
    total_arc_m_ += ds_fwd;
    phase_arc_m_ += ds_fwd;
    dist_since_yellow_m_ += ds_fwd;
    rel_x_west_m_ += ds_fwd * std::cos(rel_yaw_rad_);
    rel_y_north_m_ += -ds_fwd * std::sin(rel_yaw_rad_);
  }

  // 2) Self-zeroing visual heading re-alignment on clean straights or while stopped at yellow
  if ((clean_straight && std::abs(prev_kappa_) < 0.45) ||
    (is_holding_yellow_stop && clean_straight))
  {
    const double road_world_yaw = wrap_angle_rad(rel_yaw_rad_ + visual_yaw_rad);
    constexpr double kAxes[4] = {0.0, 0.5 * kPi, -0.5 * kPi, kPi};
    double best_axis = 0.0;
    double best_err = 1e9;
    for (double ax : kAxes) {
      const double e = wrap_angle_rad(ax - road_world_yaw);
      if (std::abs(e) < std::abs(best_err)) {
        best_err = e;
        best_axis = ax;
      }
    }
    if (std::abs(best_err) < 0.30) {
      // Gently pull rel_yaw toward the true physical track axis (bounds gyro drift < 2 deg!)
      const double target_rel = wrap_angle_rad(best_axis - visual_yaw_rad);
      const double corr = wrap_angle_rad(target_rel - rel_yaw_rad_);
      rel_yaw_rad_ = wrap_angle_rad(rel_yaw_rad_ + 0.08 * corr);
    }
  }

  // 3) Zero-yellow-count topology phase transitions (pure BEV geometry + self-zeroed heading!)
  const double err_east = std::abs(wrap_angle_rad(rel_yaw_rad_ - kPi));
  const double err_west = std::abs(wrap_angle_rad(rel_yaw_rad_));
  const double err_north = std::abs(wrap_angle_rad(rel_yaw_rad_ + 0.5 * kPi));

  if (config_.track_mode == "fork") {
    switch (phase_) {
      case TopologyPhase::CRUISE_START:
        // If car already turned strongly north without yellow stop decision (edge safety)
        if (err_north < 0.45 && cum_abs_yaw_rad_ > 0.9) {
          phase_ = TopologyPhase::FORK_RIGHT_STEM;
          phase_arc_m_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::FORK_RIGHT_ENTER:
        // Keep committed_branch_=+1 until physically turned North AND entered narrow stem!
        if ((err_north < 0.48 && width_m < 0.56 && phase_arc_m_ >= 0.40) || phase_arc_m_ > 2.20) {
          phase_ = TopologyPhase::FORK_RIGHT_STEM;
          committed_branch_ = 0;
          phase_arc_m_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        } else if (phase_arc_m_ > 1.05 && err_north > 0.85 && width_m < 0.54) {
          // If an obstacle/delay pushed the car onto the left outer loop, hand off cleanly!
          phase_ = TopologyPhase::FORK_LEFT_UTURN;
          committed_branch_ = 0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::FORK_RIGHT_STEM:
        // T-JUNCTION DETECTION: must have driven >= 0.20m up vertical stem facing North
        // AND genuinely see top horizontal bar (never false-trigger on L=0 wall-graze!)
        if (err_north < 0.55 && phase_arc_m_ >= 0.20 &&
          ((t_junction_right_open && straight_free_len_m < 0.72) ||
          (straight_free_len_m >= 0.06 && straight_free_len_m < 0.58)))
        {
          phase_ = TopologyPhase::FORK_T_RIGHT_TURN;
          phase_arc_m_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::FORK_T_RIGHT_TURN:
        // Completed 90 deg right turn into East-bound S-curve
        if (err_east < 0.68 || (phase_abs_yaw_rad_ > 1.05 && phase_arc_m_ > 0.60)) {
          phase_ = TopologyPhase::FORK_S_CURVE;
          phase_arc_m_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::FORK_LEFT_UTURN:
        if (width_m > 0.54) {
          phase_seen_wide_split_ = true;
        }
        if (!fork_digit_capture_active_ &&
          ((phase_seen_wide_split_ && width_m < 0.50 && phase_arc_m_ > 0.80) ||
           (std::abs(rel_yaw_rad_) > 0.70 && phase_arc_m_ > 0.90)))
        {
          committed_branch_ = 0;  // Release branch bias only after clearing fork throat
        }
        if (rel_y_north_m_ > 0.30 && err_north < 0.32 && width_m < 0.56 && phase_arc_m_ < 2.60) {
          north_stem_arc_m_ += ds_fwd;
        } else {
          north_stem_arc_m_ = std::max(0.0, north_stem_arc_m_ - 0.5 * ds_fwd);
        }
        if (north_stem_arc_m_ >= 0.40) {
          phase_ = TopologyPhase::FORK_RIGHT_STEM;
          committed_branch_ = 0;
          phase_arc_m_ = north_stem_arc_m_;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
          break;
        }
        // After sweeping through outer U-turn AND clearing top T-junction past narrow S-curve mouth
        if (phase_arc_m_ > 2.40 && err_east < 0.45 && width_m < 0.54 && cum_abs_yaw_rad_ > 2.0 &&
          (rel_y_north_m_ > 0.75 || total_arc_m_ < 0.01))
        {
          phase_ = TopologyPhase::FORK_S_CURVE;
          committed_branch_ = 0;
          phase_arc_m_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::FORK_S_CURVE:
      default:
        committed_branch_ = 0;
        break;
    }
  } else {
    // Roundabout mode
    switch (phase_) {
      case TopologyPhase::RB1_APPROACH:
        // Self-healing progression if RB1 entrance split/digits were missed under real-car calibration
        if (total_arc_m_ > 3.5 && err_west > 0.80) {
          phase_ = TopologyPhase::RB_UTURN;
          committed_branch_ = 0;
          phase_arc_m_ = 0.0;
          phase_abs_yaw_rad_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        } else if (cum_abs_yaw_rad_ > 1.80 && err_west < 0.45 && total_arc_m_ > 2.5) {
          phase_ = TopologyPhase::RB_UTURN;
          committed_branch_ = 0;
          phase_arc_m_ = 0.0;
          phase_abs_yaw_rad_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        } else if ((phase_abs_yaw_rad_ > 0.90 && phase_arc_m_ > 0.90) ||
          (std::abs(rel_yaw_rad_) > 0.65 && total_arc_m_ > 1.20))
        {
          phase_ = TopologyPhase::RB1_ACTIVE;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::RB1_ACTIVE:
        // Release branch mask only after turning onto the chosen side of the island
        if (!fork_digit_capture_active_ &&
          (phase_abs_yaw_rad_ > 0.65 || (phase_arc_m_ > 0.90 && width_m < 0.52)))
        {
          committed_branch_ = 0;
        }
        // Exited RB1 once swept > 103 deg around island and returned to West (0 deg) narrow straight
        if (phase_abs_yaw_rad_ > 1.80 && err_west < 0.45 && width_m < 0.54 && phase_arc_m_ > 1.35) {
          phase_ = TopologyPhase::RB_UTURN;
          committed_branch_ = 0;
          phase_arc_m_ = 0.0;
          phase_abs_yaw_rad_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::RB_UTURN:
        // Completed big 180 deg U-turn onto East-bound straight approaching RB2
        if (err_east < 0.62 && phase_abs_yaw_rad_ > 1.90 && phase_arc_m_ > 1.25) {
          phase_ = TopologyPhase::RB2_APPROACH;
          phase_arc_m_ = 0.0;
          phase_abs_yaw_rad_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::RB2_APPROACH:
        if (phase_abs_yaw_rad_ > 0.90 && phase_arc_m_ > 0.90) {
          phase_ = TopologyPhase::RB2_ACTIVE;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::RB2_ACTIVE:
        if (!fork_digit_capture_active_ &&
          (phase_abs_yaw_rad_ > 0.65 || (phase_arc_m_ > 0.90 && width_m < 0.52)))
        {
          committed_branch_ = 0;
        }
        if (phase_abs_yaw_rad_ > 1.80 && err_east < 0.45 && width_m < 0.54 && phase_arc_m_ > 1.35) {
          phase_ = TopologyPhase::RB2_EXIT;
          committed_branch_ = 0;
          phase_arc_m_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
        break;
      case TopologyPhase::RB2_EXIT:
      default:
        committed_branch_ = 0;
        break;
    }
  }
}

double BevDwaPlanner::digit_obstacle_risk_s(double d_dig, double y_dig) const
{
  const double r_car = 0.5 * config_.car_width_m;
  double risk_s = 0.0;
  for (const auto & o : ego_obstacles_) {
    const int max_miss = (o.d_center_m < 0.28) ? 14 : 3;
    if (!o.confirmed || o.miss_frames > max_miss) {
      continue;
    }
    const double d_min = o.d_center_m - o.half_len_m;
    const double d_max = o.d_center_m + o.half_len_m;
    // Covers obstacles closely IN FRONT OF (up to 0.45m ahead) or BEHIND (up to 0.55m behind) the digit
    if (d_max < d_dig - 0.45 || d_min > d_dig + 0.55) {
      continue;
    }
    const double lat_clear = std::abs(o.y_lat_m - y_dig) - (o.half_w_m + r_car);
    if (lat_clear < 0.025) {
      risk_s += o.is_no_entry ? 30.0 : 12.0;
    }
  }
  return risk_s;
}

std::vector<GroundDetection> BevDwaPlanner::filter_and_lock_straight_digits(
  const std::vector<GroundDetection> & valid_digits,
  bool allow_digit_bonus,
  bool has_new_det_packet)
{
  std::vector<GroundDetection> out;
  // Task7: no approach slowdown unless a disc is actually in the decision window this frame.
  digit_slowdown_cap_mps_ = 1e9;

  // --- 1) Dead-reckon each tracked disc around the REAR AXLE into current bumper frame ---
  // Increment miss_frames ONLY on new YOLO packets so camera frame rate never shrinks slot lifetime!
  const double L_r = std::max(0.05, config_.rear_axle_to_bumper_m);
  constexpr size_t kMaxSlots = 3;
  for (auto & slot : digit_slots_) {
    propagate_rear_axle_pt(slot.d_m, slot.y_m, L_r, frame_ds_, frame_dlat_, frame_dyaw_);
    if (has_new_det_packet) {
      slot.miss_frames++;
    }
  }

  auto prune_expired_slots = [&]() {
    std::vector<DigitTrackSlot> alive;
    const double hold_floor = -std::max(0.02, config_.digit_pass_hold_m);
    for (const auto & slot : digit_slots_) {
      const int max_miss = (slot.locked_digit > 0 && slot.d_m < 0.16) ? 24 : 8;
      const double min_d_keep = (slot.locked_digit > 0) ? hold_floor : 0.04;
      if (slot.d_m < min_d_keep || slot.miss_frames >= max_miss) {
        continue;
      }
      alive.push_back(slot);
    }
    digit_slots_.swap(alive);
  };

  if (!allow_digit_bonus) {
    // Pause digit bias output on brief glare/far-curve flickers without wiping accumulated votes!
    prune_expired_slots();
    return out;
  }

  // --- 2) Greedy 1-to-1 nearest matching (0.075m radius & |dy| < 0.065m keeps 10cm twin
  //        handwritten digits strictly separated!) -----------------------------------------
  struct Obs
  {
    GroundDetection gd;
    double w;
  };
  std::vector<Obs> obs;
  for (const auto & gd : valid_digits) {
    if (gd.type != SemanticObjectType::BONUS_DIGIT || gd.digit < 1 || gd.digit > 8) {
      continue;
    }
    if (gd.confidence < config_.digit_min_conf) {
      continue;
    }
    // Wider than the old [0.18,0.90]: far frames are low-weight "early warning" observations,
    // and very close / partly cropped frames are still usable at reduced weight.
    if (gd.d_bumper_m < 0.06 || gd.d_bumper_m > 1.25) {
      continue;
    }
    if (std::abs(gd.y_lat_m) > config_.max_digit_lateral_shift_m + 0.06) {
      continue;
    }
    const double w = clamp_d(gd.confidence, 0.20, 1.0) * digit_dist_weight(gd.d_bumper_m);
    obs.push_back({gd, w});
  }

  std::vector<bool> slot_taken(digit_slots_.size(), false);
  for (size_t i = 0; i < obs.size(); ++i) {
    size_t best_slot = digit_slots_.size();
    double best_dist2 = 0.075 * 0.075;
    for (size_t s = 0; s < digit_slots_.size(); ++s) {
      if (slot_taken[s]) {
        continue;
      }
      const double dd = obs[i].gd.d_bumper_m - digit_slots_[s].d_m;
      const double dy = obs[i].gd.y_lat_m - digit_slots_[s].y_m;
      if (std::abs(dy) >= 0.065) {
        continue;
      }
      const double dist2 = dd * dd + dy * dy;
      if (dist2 < best_dist2) {
        best_dist2 = dist2;
        best_slot = s;
      }
    }
    if (best_slot == digit_slots_.size()) {
      if (digit_slots_.size() >= kMaxSlots) {
        continue;  // no free slot for a brand-new disc
      }
      DigitTrackSlot ns;
      ns.d_m = obs[i].gd.d_bumper_m;
      ns.y_m = obs[i].gd.y_lat_m;
      digit_slots_.push_back(ns);
      slot_taken.push_back(true);
      best_slot = digit_slots_.size() - 1;
    } else {
      slot_taken[best_slot] = true;
    }
    DigitTrackSlot & slot = digit_slots_[best_slot];
    slot.d_m = 0.55 * slot.d_m + 0.45 * obs[i].gd.d_bumper_m;
    slot.y_m = 0.55 * slot.y_m + 0.45 * obs[i].gd.y_lat_m;
    slot.votes[static_cast<size_t>(obs[i].gd.digit)] += obs[i].w;
    slot.obs_count++;
    slot.peak_w = std::max(slot.peak_w, obs[i].w);
    slot.miss_frames = 0;
  }

  // --- 3) Expire stale slots (keep locked discs alive across front blind zone!) ---------------
  prune_expired_slots();

  // --- 4) Per-slot estimate: dominant mode vs. posterior expectation + obstacle net EV ---
  struct Cand
  {
    size_t slot;
    double value;
    double conf;
    double net_score;
  };
  std::vector<Cand> cands;
  for (size_t s = 0; s < digit_slots_.size(); ++s) {
    DigitTrackSlot & slot = digit_slots_[s];
    double sum = 0.0;
    int mode = 0;
    double mode_v = 0.0;
    double exp_d = 0.0;
    for (int c = 1; c <= 8; ++c) {
      const double v = slot.votes[static_cast<size_t>(c)];
      sum += v;
      if (v > mode_v) {
        mode_v = v;
        mode = c;
      }
      exp_d += static_cast<double>(c) * v;
    }
    if (sum <= 1e-9 || slot.d_m > 0.90) {
      continue;  // no votes yet, or too far to steer toward
    }
    exp_d /= sum;
    const double p_mode = mode_v / sum;

    // Freeze identity once we are in decision range so last-10cm crop / label flicker cannot
    // flip the choice. A once-only distant "8" never freezes (peak_w stays tiny).
    if (slot.d_m <= 0.32 && slot.locked_digit == 0 && slot.obs_count >= 2 && slot.peak_w >= 0.25) {
      slot.locked_digit = mode;
    }

    double value;
    double conf;
    if (slot.locked_digit > 0) {
      value = static_cast<double>(slot.locked_digit);
      conf = 0.90;
    } else if (p_mode >= 0.55) {
      value = static_cast<double>(mode);
      conf = clamp_d(p_mode, 0.0, 1.0);
    } else {
      value = exp_d;  // ambiguous: choose by mathematical expectation
      conf = 0.55;
    }
    const bool eligible = (slot.obs_count >= 2) || (slot.peak_w >= 0.30);
    if (!eligible) {
      continue;
    }
    const double net_score = 5.0 * value - digit_obstacle_risk_s(slot.d_m, slot.y_m);
    if (net_score <= 0.0) {
      continue;
    }
    cands.push_back({s, value, conf, net_score});
  }

  // --- 5) Approach-window smooth slowdown (consumed by step's speed envelope) ---------------
  for (const auto & slot : digit_slots_) {
    if (slot.d_m >= -0.05 && slot.d_m <= 0.60 &&
      (slot.locked_digit > 0 || slot.obs_count >= 1))
    {
      digit_slowdown_cap_mps_ = config_.digit_approach_speed_mps;
    }
  }

  // --- 6) Anti-hesitation choice: commit to locked slot once inside 0.36m, allowing higher net EV ---
  if (cands.empty()) {
    return out;
  }
  const int min_obs = std::max(1, config_.digit_min_confirm_obs);
  for (const auto & c : cands) {
    DigitTrackSlot & s_ref = digit_slots_[c.slot];
    if (s_ref.d_m <= std::min(config_.digit_commit_dist_m, 0.36) &&
      (s_ref.locked_digit > 0 || s_ref.obs_count >= min_obs))
    {
      s_ref.steering_locked = true;
    }
  }
  bool any_close_locked = false;
  double best_locked_net = -1e9;
  for (const auto & c : cands) {
    const DigitTrackSlot & s_ref = digit_slots_[c.slot];
    if (s_ref.steering_locked && s_ref.d_m < 0.36) {
      any_close_locked = true;
      best_locked_net = std::max(best_locked_net, c.net_score);
    }
  }
  size_t best = cands.size();
  for (size_t i = 0; i < cands.size(); ++i) {
    const DigitTrackSlot & s_ref = digit_slots_[cands[i].slot];
    if (any_close_locked) {
      const bool keep_locked = (s_ref.steering_locked && s_ref.d_m < 0.38);
      const bool upgrade_larger =
        (cands[i].net_score >= best_locked_net + 7.5) &&
        (s_ref.obs_count >= 2) && (s_ref.d_m >= 0.22);
      if (!keep_locked && !upgrade_larger) {
        continue;
      }
    }
    if (best >= cands.size() || cands[i].net_score > cands[best].net_score) {
      best = i;
    }
  }
  if (best >= cands.size()) {
    best = 0;
  }
  const DigitTrackSlot & tgt = digit_slots_[cands[best].slot];
  const bool confirmed =
    (tgt.locked_digit > 0) ||
    (tgt.d_m <= config_.digit_commit_dist_m && tgt.obs_count >= min_obs);
  if (!confirmed) {
    return out;
  }
  GroundDetection main{};
  main.type = SemanticObjectType::BONUS_DIGIT;
  main.digit = static_cast<int>(std::lround(cands[best].value));
  main.digit = std::max(1, std::min(8, main.digit));
  main.confidence = cands[best].conf;
  main.d_bumper_m = tgt.d_m;
  main.y_lat_m = tgt.y_m;
  out.push_back(main);

  // Same-row neighbours -> anti-dual-cover push-away (downstream only reads y_lat_m).
  for (size_t i = 0; i < cands.size(); ++i) {
    if (i == best) {
      continue;
    }
    const DigitTrackSlot & other = digit_slots_[cands[i].slot];
    if (std::abs(other.d_m - tgt.d_m) <= 0.22) {
      GroundDetection nb{};
      nb.type = SemanticObjectType::BONUS_DIGIT;
      nb.digit = std::max(1, std::min(8, static_cast<int>(std::lround(cands[i].value))));
      nb.confidence = cands[i].conf;
      nb.d_bumper_m = other.d_m;
      nb.y_lat_m = other.y_m;
      out.push_back(nb);
    }
  }
  return out;
}

void BevDwaPlanner::apply_digit_bias_to_corridor(
  const std::vector<GroundDetection> & locked_digits,
  bool allow_digit_bonus,
  std::vector<BevCorridorSlice> & slices,
  int & out_hit_digit,
  double & out_digit_shift_m,
  double active_lookahead_m,
  bool is_fork_capture) const
{
  out_hit_digit = 0;
  out_digit_shift_m = 0.0;
  if (!allow_digit_bonus || locked_digits.empty() || slices.empty()) {
    return;
  }

  const GroundDetection & target = locked_digits[0];
  const double r_car = 0.5 * config_.car_width_m;
  const double max_lat = is_fork_capture ?
    std::max(config_.max_digit_lateral_shift_m, config_.fork_digit_max_shift_m) :
    config_.max_digit_lateral_shift_m;
  double y_des = clamp_d(target.y_lat_m, -max_lat, max_lat);

  // Anti-dual-cover: push slightly away from smaller neighbor within +/-2cm without shoving onto borders
  if (!is_fork_capture && !config_.allow_dual_digit_cover && locked_digits.size() > 1U) {
    const double min_sep = r_car + 0.045;
    for (size_t k = 1; k < locked_digits.size(); ++k) {
      const double y_small = locked_digits[k].y_lat_m;
      const double diff = y_des - y_small;
      if (std::abs(diff) < min_sep) {
        const double push_dir = (diff >= 0.0) ? 1.0 : -1.0;
        const double pushed = y_small + push_dir * min_sep;
        y_des = clamp_d(pushed, y_des - 0.02, y_des + 0.02);
        y_des = clamp_d(y_des, -max_lat, max_lat);
      }
    }
  }

  const double half_plat = std::max(0.06, config_.digit_plateau_half_len_m);
  // Ackermann-feasible C2 cosine transition matched to empirical 0.44-0.50m YOLO detection range:
  // reach y_des early before bumper arrival and hold flat past full chassis coverage.
  double d_in_start = 0.0;
  double d_plat_start = 0.0;
  double d_plat_end = 0.0;
  double d_out_end = 0.0;
  if (is_fork_capture) {
    // Ramp smoothly out of the narrow straight throat onto the winning digit without snapping at yellow line
    d_in_start = clamp_d(target.d_bumper_m - 0.20, 0.04, 0.14);
    d_plat_start = std::max(d_in_start + 0.10, target.d_bumper_m - 0.02);
    d_plat_end = 10.0;
    d_out_end = 10.0;
  } else {
    const double ramp_in = clamp_d(
      std::max(0.16, std::sqrt(std::abs(y_des) * kPi * kPi / (2.0 * 3.0))),
      0.16, 0.24);
    const double ramp_out = 0.14;
    d_plat_start = std::max(0.0, target.d_bumper_m - 0.08);
    d_in_start = d_plat_start - ramp_in;
    // While the digit is in front of / rolling beneath the chassis, keep the flat
    // plateau extended briefly past active_lookahead_m then release quickly to recenter.
    const double blind_hold_end = (target.d_bumper_m <= active_lookahead_m + 0.04) ?
      std::min(target.d_bumper_m + 0.36, active_lookahead_m + 0.04) : 0.0;
    d_plat_end = std::max(target.d_bumper_m + half_plat, blind_hold_end);
    d_out_end = d_plat_end + ramp_out;
  }
  const double ramp_in_eff = std::max(0.10, d_plat_start - d_in_start);
  const double ramp_out_eff = std::max(0.10, d_out_end - d_plat_end);

  double max_applied_shift = 0.0;
  bool clamped_hit = false;
  for (auto & sl : slices) {
    if (!sl.valid) {
      continue;
    }
    if (sl.d_m < d_in_start || sl.d_m > d_out_end) {
      continue;
    }
    double g = 1.0;
    if (sl.d_m < d_plat_start) {
      const double t = clamp_d((sl.d_m - d_in_start) / ramp_in_eff, 0.0, 1.0);
      g = 0.5 * (1.0 - std::cos(kPi * t));
    } else if (sl.d_m > d_plat_end) {
      const double t = clamp_d((d_out_end - sl.d_m) / ramp_out_eff, 0.0, 1.0);
      g = 0.5 * (1.0 - std::cos(kPi * t));
    }
    const double y_prev = sl.y_target;
    const double y_cand = y_prev + g * (y_des - y_prev);
    // HARD CLAMP inside safe corridor without relaxing border_margin_m:
    // patrol safety ALWAYS takes strict precedence over digit bonus!
    sl.y_target = clamp_d(y_cand, sl.y_safe_right, sl.y_safe_left);
    const double applied = sl.y_target - y_prev;
    if (std::abs(applied) > std::abs(max_applied_shift)) {
      max_applied_shift = applied;
    }
    const double dd = sl.d_m - target.d_bumper_m;
    if ((std::abs(dd) <= half_plat || (sl.d_m >= d_plat_start && sl.d_m <= d_plat_end)) &&
      std::abs(sl.y_target - target.y_lat_m) < 0.11)
    {
      clamped_hit = true;
    }
  }

  if (clamped_hit || std::abs(max_applied_shift) > 0.005) {
    out_hit_digit = target.digit;
    out_digit_shift_m = max_applied_shift;
  }
}

void BevDwaPlanner::smooth_corridor_centerline(std::vector<BevCorridorSlice> & slices) const
{
  if (slices.size() < 3U) {
    return;
  }
  std::vector<double> tmp(slices.size(), 0.0);
  for (int pass = 0; pass < 3; ++pass) {
    for (size_t i = 0; i < slices.size(); ++i) {
      tmp[i] = slices[i].y_target;
    }
    for (size_t i = 1; i + 1 < slices.size(); ++i) {
      if (slices[i - 1].valid && slices[i].valid && slices[i + 1].valid) {
        const double sm = 0.25 * tmp[i - 1] + 0.50 * tmp[i] + 0.25 * tmp[i + 1];
        // Re-clamp inside safe bounds after every smoothing pass!
        slices[i].y_target = clamp_d(sm, slices[i].y_safe_right, slices[i].y_safe_left);
      }
    }
  }
}

double BevDwaPlanner::compute_pose_step_dt(const VehiclePose2D & pose, double now_sec)
{
  double dt = 0.033;
  if (std::isfinite(now_sec) && last_step_sec_ > -1e8) {
    const double raw_dt = now_sec - last_step_sec_;
    if (raw_dt > 0.001 && raw_dt < 0.35) {
      dt = raw_dt;
    }
  }

  frame_ds_ = 0.0;
  frame_dlat_ = 0.0;
  frame_dyaw_ = 0.0;
  if (has_prev_pose_ && pose.valid && dt > 0.0 && dt < 0.35) {
    // Switching between /odom_combined and /odom (or a single-frame yaw spike) injects a
    // bogus +/-90deg step because the two topics have different yaw zero points.
    const double raw_dth = wrap_angle_rad(pose.yaw - prev_pose_.yaw);
    const bool cross_source = (pose.source_id != 0 && prev_pose_.source_id != 0 &&
                               pose.source_id != prev_pose_.source_id);
    const bool yaw_spike = (dt < 0.25 && std::abs(raw_dth) > 0.55);
    const bool use_odom_fallback = (cross_source || yaw_spike);
    double dth = use_odom_fallback
      ? clamp_d(pose.angular_w * dt, -0.30, 0.30)
      : raw_dth;
    if (pose.has_raw_imu_gyro && std::isfinite(pose.raw_imu_gyro_z)) {
      const double bias = preflight_.gyro_calibrated ? preflight_.gyro_bias_rps : 0.0;
      dth = clamp_d((pose.raw_imu_gyro_z - bias) * dt, -0.35, 0.35);
    }
    const double dx_w = pose.x - prev_pose_.x;
    const double dy_w = pose.y - prev_pose_.y;
    const double cp = std::cos(prev_pose_.yaw);
    const double sp = std::sin(prev_pose_.yaw);
    double dx_prev = dx_w * cp + dy_w * sp;
    double dy_prev = -dx_w * sp + dy_w * cp;
    if (use_odom_fallback) {
      dx_prev = pose.linear_v * dt;
      dy_prev = 0.0;
    } else if (last_speed_cmd_ > 0.08 && !escape_active_ &&
      ((config_.enable_odom_freeze_fallback && last_frame_open_road_ && odom_freeze_accum_sec_ <= 2.50) ||
       stall_accum_sec_ < 0.25) &&
      dx_prev < 0.20 * last_speed_cmd_ * dt)
    {
      // Safeguard against transient 1-3 frame wheel-encoder freezes while rolling freely
      // (or timed <=2.5s open-road odom freezes when enable_odom_freeze_fallback is true)
      dx_prev = 0.85 * last_speed_cmd_ * dt;
    }
    frame_ds_ = dx_prev;
    frame_dlat_ = dy_prev;
    frame_dyaw_ = dth;
  }
  return dt;
}

void BevDwaPlanner::begin_edge_frame(const VehiclePose2D & pose, double now_sec)
{
  edge_frame_dt_ = compute_pose_step_dt(pose, now_sec);
  edge_frame_begun_ = true;
}

void BevDwaPlanner::update_ego_obstacle_queue(
  const std::vector<EdgeObstacleBox> & live_obs,
  double road_kappa_clean,
  const EdgeLaneResult & edge_res)
{
  const double L_r = std::max(0.05, config_.rear_axle_to_bumper_m);
  const double dt_u = clamp_d(edge_frame_dt_, 0.01, 0.20);

  // Short-term curve curvature memory (survives close cone occlusion inside single-lane bends)
  if (edge_res.valid) {
    double live_k = (std::abs(edge_res.kappa_near) > 0.35) ?
      edge_res.kappa_near : edge_res.kappa_far;
    if (std::abs(live_k) <= 0.35 && edge_res.centerline.size() >= 6U) {
      live_k = edge_res.kappa_road;
    }
    if (std::abs(live_k) >= 0.65 && edge_res.measured_lane_width_m < 0.54) {
      curve_mem_k_ = (curve_mem_age_sec_ < 0.80 && curve_mem_k_ * live_k > 0.0) ?
        (0.5 * curve_mem_k_ + 0.5 * live_k) : live_k;
      curve_mem_age_sec_ = 0.0;
      curve_straight_sec_ = 0.0;
    } else {
      curve_mem_age_sec_ = std::min(99.0, curve_mem_age_sec_ + dt_u);
      if (std::abs(live_k) < 0.35 && edge_res.centerline.size() >= 8U &&
        !edge_res.left_metric.empty() && !edge_res.right_metric.empty())
      {
        curve_straight_sec_ += dt_u;
        if (curve_straight_sec_ >= 0.25) {
          curve_mem_k_ = 0.0;
          curve_mem_age_sec_ = 99.0;
        }
      } else {
        curve_straight_sec_ = 0.0;
      }
      if (curve_mem_age_sec_ > 0.80) {
        curve_mem_k_ = 0.0;
      }
    }
  } else {
    curve_mem_age_sec_ = std::min(99.0, curve_mem_age_sec_ + dt_u);
    if (curve_mem_age_sec_ > 0.80) {
      curve_mem_k_ = 0.0;
    }
  }

  // Step A: Propagate every tracked obstacle around the rear axle using (frame_ds_, frame_dlat_, frame_dyaw_)
  for (auto & s : ego_obstacles_) {
    propagate_rear_axle_pt(s.d_center_m, s.y_lat_m, L_r, frame_ds_, frame_dlat_, frame_dyaw_);
    s.miss_frames++;
  }

  // Step B: Greedy 1-to-1 nearest-neighbor match within 0.22m (rules guarantee >=0.50m spacing)
  std::vector<bool> slot_matched(ego_obstacles_.size(), false);
  for (const auto & obs : live_obs) {
    if (obs.d_max < -0.05 || obs.d_min > 1.05) {
      continue;
    }
    const double d_mid = 0.5 * (obs.d_min + obs.d_max);
    const double y_mid = 0.5 * (obs.y_min + obs.y_max);
    const double hl = clamp_d(0.5 * (obs.d_max - obs.d_min), 0.04, 0.24);
    const double hw = obs.is_no_entry ?
      clamp_d(0.5 * (obs.y_max - obs.y_min), 0.04, 0.20) :
      clamp_d(0.5 * (obs.y_max - obs.y_min), 0.060, 0.085);

    const double match_r = obs.touches_frame_border ? 0.34 : 0.22;
    size_t best_idx = ego_obstacles_.size();
    double best_d2 = match_r * match_r;
    for (size_t i = 0; i < ego_obstacles_.size(); ++i) {
      if (slot_matched[i]) {
        continue;
      }
      const double dd = d_mid - ego_obstacles_[i].d_center_m;
      const double dy = y_mid - ego_obstacles_[i].y_lat_m;
      const double dist2 = dd * dd + dy * dy;
      const bool same_type = (ego_obstacles_[i].is_no_entry == obs.is_no_entry);
      const double max_d2 = same_type ? (match_r * match_r) : (0.16 * 0.16);
      if (dist2 < max_d2 && dist2 < best_d2) {
        best_d2 = dist2;
        best_idx = i;
      }
    }

    if (best_idx < ego_obstacles_.size()) {
      slot_matched[best_idx] = true;
      auto & s = ego_obstacles_[best_idx];
      s.miss_frames = 0;
      s.obs_count++;
      if (s.obs_count >= 2) {
        s.confirmed = true;
      }
      if (!obs.touches_frame_border) {
        s.no_entry_votes = obs.is_no_entry ?
          std::min(s.no_entry_votes + 1, 5) : std::max(s.no_entry_votes - 2, 0);
        s.is_no_entry = (s.no_entry_votes >= 2);
      }
      // Reject clipped/too-close cone ground projections so cropped blobs never warp true pose!
      const bool trust_obs = !obs.touches_frame_border && (obs.is_no_entry || d_mid >= 0.22);
      if (trust_obs) {
        const double alpha = (d_mid <= 0.55) ? ((s.obs_count <= 2) ? 0.65 : 0.40) : 0.25;
        const double step_cap = (s.obs_count <= 2) ? 0.08 : 0.035;
        const double dd_step = clamp_d(alpha * (d_mid - s.d_center_m), -step_cap, step_cap);
        const double dy_step = clamp_d(alpha * (y_mid - s.y_lat_m), -step_cap, step_cap);
        s.d_center_m += dd_step;
        s.y_lat_m += dy_step;
        s.half_len_m = 0.70 * s.half_len_m + 0.30 * hl;
        s.half_w_m = 0.70 * s.half_w_m + 0.30 * hw;
      }
    } else if (ego_obstacles_.size() < 4U && d_mid >= 0.0 && d_mid <= 1.05) {
      bool suppress_clipped = false;
      if (obs.touches_frame_border) {
        for (const auto & ex : ego_obstacles_) {
          if (ex.confirmed && ex.d_center_m < 0.32) {
            suppress_clipped = true;
            break;
          }
        }
      }
      if (!suppress_clipped) {
        EgoObstacleSlot ns{};
        ns.d_center_m = d_mid;
        ns.y_lat_m = y_mid;
        ns.half_len_m = hl;
        ns.half_w_m = hw;
        ns.is_no_entry = obs.is_no_entry;
        ns.no_entry_votes = obs.is_no_entry ? 1 : 0;
        ns.obs_count = 1;
        ns.miss_frames = 0;
        ns.confirmed = false;
        ego_obstacles_.push_back(ns);
        slot_matched.push_back(true);
      }
    }
  }

  // Step C: Mid-range adaptive pass_side (with hysteresis), locking cleanly before commit
  const bool in_split_phase =
    (phase_ == TopologyPhase::FORK_RIGHT_ENTER) ||
    (phase_ == TopologyPhase::FORK_LEFT_UTURN) ||
    (phase_ == TopologyPhase::RB1_ACTIVE) ||
    (phase_ == TopologyPhase::RB2_ACTIVE);
  const bool narrow_single_lane =
    edge_res.valid && !in_split_phase &&
    (edge_res.measured_lane_width_m < 0.54) && (edge_res.far_lane_width_m < 0.56);
  const double cl_len = edge_res.centerline.empty() ? 0.0 : edge_res.centerline.back().s_m;
  const bool view_occluded_short = (cl_len < 0.38);

  for (auto & s : ego_obstacles_) {
    const double mem_k =
      (narrow_single_lane && !s.is_no_entry && view_occluded_short && curve_mem_age_sec_ <= 0.80) ?
      curve_mem_k_ : 0.0;
    double est_k = (s.d_center_m < 0.42) ? edge_res.kappa_near : edge_res.kappa_far;
    if (std::abs(est_k) <= 0.35 && std::abs(edge_res.kappa_far) > 0.55) {
      est_k = edge_res.kappa_far;
    }
    double est_bend_k = (std::abs(est_k) > 0.35) ? est_k : road_kappa_clean;
    if (std::abs(est_bend_k) <= 0.35 && std::abs(mem_k) >= 0.65) {
      est_bend_k = mem_k;
    }

    const bool counter_curve_lock =
      (est_bend_k > 0.65 && s.pass_side < 0) || (est_bend_k < -0.65 && s.pass_side > 0);
    const double lock_dist = (std::abs(est_bend_k) > 0.60) ? 0.24 : 0.38;
    const bool locked_close =
      (s.pass_side != 0 && s.confirmed && s.d_center_m < lock_dist &&
      !(counter_curve_lock && s.d_center_m > 0.14));
    if (locked_close || s.d_center_m > 0.72 || s.d_center_m < 0.02) {
      continue;
    }
    if (!edge_res.valid || edge_res.centerline.empty()) {
      continue;
    }
    if (s.d_center_m > edge_res.centerline.back().d_m + 0.10) {
      continue;  // Obstacle sits beyond centerline curve reach; never lock pass_side against stale slice
    }
    const EdgeCenterPoint * best_cp = &edge_res.centerline.front();
    double best_dd = 1e9;
    for (const auto & cp : edge_res.centerline) {
      const double dd = std::abs(cp.d_m - s.d_center_m);
      if (dd < best_dd) {
        best_dd = dd;
        best_cp = &cp;
      }
    }
    double local_k = (s.d_center_m < 0.42) ? edge_res.kappa_near : edge_res.kappa_far;
    if (std::abs(local_k) <= 0.35 && std::abs(edge_res.kappa_far) > 0.55) {
      local_k = edge_res.kappa_far;
    }
    double bend_k = (std::abs(local_k) > 0.35) ? local_k : road_kappa_clean;
    if (std::abs(bend_k) <= 0.35 && std::abs(mem_k) >= 0.65) {
      bend_k = mem_k;
    }
    const double nom_w = std::max(0.38, config_.nominal_lane_width_m);
    double eff_y_l = best_cp->y_raw_left;
    double eff_y_r = best_cp->y_raw_right;
    if (bend_k < -0.50) {
      eff_y_r = std::min(eff_y_r, eff_y_l - nom_w);
    } else if (bend_k > 0.50) {
      eff_y_l = std::max(eff_y_l, eff_y_r + nom_w);
    }
    if (s.d_center_m > best_cp->d_m + 0.03 && std::abs(bend_k) > 0.50) {
      const double d0 = std::max(0.0, best_cp->d_m);
      const double d1 = std::min(0.75, s.d_center_m);
      const double dy_curve = clamp_d(0.5 * bend_k * (d1 * d1 - d0 * d0), -0.25, 0.25);
      eff_y_l += dy_curve;
      eff_y_r += dy_curve;
    }
    const double y_obs_l = s.y_lat_m + s.half_w_m;
    const double y_obs_r = s.y_lat_m - s.half_w_m;
    const bool intrudes =
      (y_obs_l > eff_y_r + 0.03) &&
      (y_obs_r < eff_y_l - 0.03);
    if (!intrudes && s.d_center_m > 0.55) {
      continue;
    }
    double score_l = eff_y_l - y_obs_l;
    double score_r = y_obs_r - eff_y_r;
    if (s.pass_side > 0) {
      score_l += 0.06;
    } else if (s.pass_side < 0) {
      score_r += 0.06;
    }
    const bool sharp_right_bend =
      (!edge_res.left_metric.empty() && edge_res.right_metric.empty() &&
        bend_k < -0.35 && s.y_lat_m > -0.02) ||
      (bend_k < -0.70 && (score_r >= 0.13 || (score_r >= 0.08 && score_l < 0.20)));
    const bool sharp_left_bend =
      (!edge_res.right_metric.empty() && edge_res.left_metric.empty() &&
        bend_k > 0.35 && s.y_lat_m < 0.02) ||
      (bend_k > 0.70 && (score_l >= 0.13 || (score_l >= 0.08 && score_r < 0.20)));
    const bool mod_right_bend = (bend_k < -0.50 && bend_k >= -0.70 && score_r >= 0.14);
    const bool mod_left_bend = (bend_k > 0.50 && bend_k <= 0.70 && score_l >= 0.14);
    if ((sharp_right_bend || mod_right_bend) && !(sharp_left_bend || mod_left_bend)) {
      score_r += sharp_right_bend ? 0.35 : 0.16;
    } else if ((sharp_left_bend || mod_left_bend) && !(sharp_right_bend || mod_right_bend)) {
      score_l += sharp_left_bend ? 0.35 : 0.16;
    }
    s.pass_side = (score_l >= score_r) ? +1 : -1;
  }

  // Step D: FIFO pop passed-behind-rear-wheel obstacles and unconfirmed ghosts in clear FOV
  std::vector<EgoObstacleSlot> keep;
  keep.reserve(ego_obstacles_.size());
  for (const auto & s : ego_obstacles_) {
    const double rear_bumper_limit = s.is_no_entry ? -(L_r + 0.10) : -(L_r + 0.08);
    if ((s.d_center_m + s.half_len_m) < rear_bumper_limit) {
      continue;
    }
    if ((s.d_center_m > 0.24 && !s.confirmed && s.miss_frames >= 4) ||
      (s.d_center_m > 0.35 && s.miss_frames >= 8) ||
      s.miss_frames >= 45)
    {
      continue;
    }
    keep.push_back(s);
  }
  ego_obstacles_.swap(keep);
}

std::vector<EdgeObstacleBox> BevDwaPlanner::active_ego_obstacles() const
{
  const double L_r = std::max(0.05, config_.rear_axle_to_bumper_m);
  const double cone_rear_keep = -(L_r + 0.06);
  const double no_entry_rear_keep = -(L_r + 0.08);
  std::vector<EdgeObstacleBox> out;
  out.reserve(ego_obstacles_.size());
  for (const auto & s : ego_obstacles_) {
    const double rear_keep_limit = s.is_no_entry ? no_entry_rear_keep : cone_rear_keep;
    if ((!s.confirmed && s.miss_frames > 0) || (s.d_center_m + s.half_len_m) < rear_keep_limit) {
      continue;
    }
    EdgeObstacleBox box{};
    box.d_min = s.d_center_m - s.half_len_m;
    box.d_max = s.d_center_m + s.half_len_m;
    box.y_min = s.y_lat_m - s.half_w_m;
    box.y_max = s.y_lat_m + s.half_w_m;
    box.is_no_entry = s.is_no_entry;
    box.touches_frame_border = false;
    box.forced_pass_side = s.pass_side;
    out.push_back(box);
  }
  return out;
}

void BevDwaPlanner::update_topology_and_finish_state(
  const VehiclePose2D & pose,
  double dt,
  double width_m,
  double visual_yaw_rad,
  bool clean_straight,
  double straight_free_len_m,
  bool t_junction_right_open,
  bool left_branch_open,
  bool right_branch_open,
  bool visual_dead_end_ahead,
  const std::vector<GroundDetection> & valid_digits,
  bool yellow_ahead,
  bool yellow_dist_valid,
  double yellow_d_bumper_m,
  bool is_holding_yellow_stop,
  double now_sec,
  BevDwaPlanResult & io_res)
{
  update_heading_and_topology(
    pose, dt, width_m, visual_yaw_rad, clean_straight,
    straight_free_len_m, t_junction_right_open, is_holding_yellow_stop);

  update_yellow_visual_state(yellow_ahead, yellow_dist_valid, yellow_d_bumper_m);

  if (yellow_ahead && yellow_dist_valid) {
    io_res.visual_dead_end_ahead = visual_dead_end_ahead;
    const bool yaw_armed = (cum_abs_yaw_rad_ >= config_.finish_min_cum_yaw_rad);
    io_res.is_finish_line =
      (io_res.visual_dead_end_ahead && yaw_armed && total_arc_m_ >= config_.finish_min_dist_m) ||
      (total_arc_m_ >= config_.finish_force_dist_m);
  }

  if (is_in_fork_decision_phase() &&
    (is_holding_yellow_stop || width_m > 0.54 || (left_branch_open && right_branch_open)))
  {
    update_fork_votes(valid_digits, is_holding_yellow_stop);
  }

  // Autonomous Fork / Roundabout entry backup (decoupled from yellow_stop_end!)
  const bool waiting_decision_phase =
    (phase_ == TopologyPhase::CRUISE_START) ||
    (phase_ == TopologyPhase::RB1_APPROACH) ||
    (phase_ == TopologyPhase::RB2_APPROACH);
  if (waiting_decision_phase && !is_holding_yellow_stop && !yellow_ahead) {
    const bool dual_branch = left_branch_open && right_branch_open;
    if (dual_branch) {
      split_dual_branch_frames_ = std::min(split_dual_branch_frames_ + 1, 3);
    } else {
      split_dual_branch_frames_ = 0;
    }
    const bool split_open = (split_dual_branch_frames_ >= 3) && (width_m > 0.56);
    const bool votes_ready =
      (best_left_votes_ >= config_.fork_min_votes) ||
      (best_right_votes_ >= config_.fork_min_votes);
    if (split_open && votes_ready) {
      finalize_fork_decision();
    } else if (split_open) {
      const int natural_br = (config_.fork_manual_branch != 0) ?
        config_.fork_manual_branch : ((prev_kappa_ >= +0.20) ? -1 : +1);
      if (config_.track_mode == "roundabout") {
        if (phase_ == TopologyPhase::RB1_APPROACH && total_arc_m_ > 0.35 && width_m > 0.60) {
          committed_branch_ = natural_br;
          phase_ = TopologyPhase::RB1_ACTIVE;
          phase_arc_m_ = 0.0;
          phase_abs_yaw_rad_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        } else if (phase_ == TopologyPhase::RB2_APPROACH && phase_arc_m_ > 0.35 && width_m > 0.60) {
          committed_branch_ = natural_br;
          phase_ = TopologyPhase::RB2_ACTIVE;
          phase_arc_m_ = 0.0;
          phase_abs_yaw_rad_ = 0.0;
          phase_seen_wide_split_ = false;
          north_stem_arc_m_ = 0.0;
        }
      } else if (phase_ == TopologyPhase::CRUISE_START && total_arc_m_ > 1.80 && width_m > 0.60) {
        committed_branch_ = natural_br;
        phase_ = (natural_br > 0) ?
          TopologyPhase::FORK_RIGHT_ENTER : TopologyPhase::FORK_LEFT_UTURN;
        phase_arc_m_ = 0.0;
        phase_abs_yaw_rad_ = 0.0;
        phase_seen_wide_split_ = false;
        north_stem_arc_m_ = 0.0;
      }
    }
  }

  io_res.phase = phase_;
  io_res.committed_branch = committed_branch_;
  io_res.rel_yaw_rad = rel_yaw_rad_;
  io_res.measured_lane_width_m = width_m;
  io_res.straight_free_len_m = straight_free_len_m;
  io_res.fork_left_digit = best_left_digit_;
  io_res.fork_left_votes = best_left_votes_;
  io_res.fork_right_digit = best_right_digit_;
  io_res.fork_right_votes = best_right_votes_;

  if (pose.valid) {
    prev_pose_ = pose;
    has_prev_pose_ = true;
  }
  if (std::isfinite(now_sec)) {
    last_step_sec_ = now_sec;
  }
}

void BevDwaPlanner::compute_topology_compass(
  double & goal_yaw,
  bool & goal_yaw_active,
  bool & forbid_reverse_yaw,
  double & reverse_yaw,
  int & branch_bias) const
{
  goal_yaw = 0.0;
  goal_yaw_active = false;
  forbid_reverse_yaw = false;
  reverse_yaw = kPi;
  branch_bias = 0;

  switch (phase_) {
    case TopologyPhase::CRUISE_START:
      goal_yaw = 0.0;
      goal_yaw_active = false;
      forbid_reverse_yaw = true;
      reverse_yaw = kPi;
      break;
    case TopologyPhase::FORK_RIGHT_ENTER:
      goal_yaw = -0.5 * kPi;
      goal_yaw_active = (phase_arc_m_ >= 0.20);
      forbid_reverse_yaw = true;
      reverse_yaw = 0.5 * kPi;
      branch_bias = +1;
      break;
    case TopologyPhase::FORK_RIGHT_STEM:
      goal_yaw = -0.5 * kPi;
      goal_yaw_active = true;
      forbid_reverse_yaw = true;
      reverse_yaw = 0.5 * kPi;
      break;
    case TopologyPhase::FORK_T_RIGHT_TURN:
      goal_yaw = kPi;
      goal_yaw_active = true;
      forbid_reverse_yaw = true;
      reverse_yaw = 0.0;
      branch_bias = +1;
      break;
    case TopologyPhase::FORK_LEFT_UTURN:
      branch_bias = (committed_branch_ < 0) ? -1 : 0;
      if (rel_y_north_m_ > 0.80 && cum_abs_yaw_rad_ > 1.5) {
        forbid_reverse_yaw = true;
        reverse_yaw = 0.5 * kPi;
        goal_yaw = kPi;
        goal_yaw_active = (std::abs(wrap_angle_rad(rel_yaw_rad_ - kPi)) < 1.10);
      }
      break;
    case TopologyPhase::FORK_S_CURVE:
      forbid_reverse_yaw = true;
      reverse_yaw = 0.0;
      break;
    case TopologyPhase::RB1_APPROACH:
      forbid_reverse_yaw = true;
      reverse_yaw = kPi;
      break;
    case TopologyPhase::RB1_ACTIVE:
      branch_bias = committed_branch_;
      forbid_reverse_yaw = true;
      reverse_yaw = kPi;
      if (phase_abs_yaw_rad_ > 0.75) {
        goal_yaw = 0.0;
        goal_yaw_active = true;
      }
      break;
    case TopologyPhase::RB_UTURN:
      break;
    case TopologyPhase::RB2_APPROACH:
      forbid_reverse_yaw = true;
      reverse_yaw = 0.0;
      break;
    case TopologyPhase::RB2_ACTIVE:
      branch_bias = committed_branch_;
      forbid_reverse_yaw = true;
      reverse_yaw = 0.0;
      if (phase_abs_yaw_rad_ > 0.75) {
        goal_yaw = kPi;
        goal_yaw_active = true;
      }
      break;
    case TopologyPhase::RB2_EXIT:
      goal_yaw = kPi;
      goal_yaw_active = true;
      forbid_reverse_yaw = true;
      reverse_yaw = 0.0;
      break;
  }
}

bool BevDwaPlanner::try_pre_collision_obs_realign(
  const VehiclePose2D & pose,
  const EdgeLaneResult & edge_res,
  double dt,
  bool yellow_ahead,
  bool yellow_dist_valid,
  double yellow_d_bumper_m,
  double kappa_star,
  double k_left,
  double k_right,
  BevDwaPlanResult & io_res)
{
  obs_realign_cooldown_rem_ = std::max(0.0, obs_realign_cooldown_rem_ - dt);

  const double L_r = std::max(0.05, config_.rear_axle_to_bumper_m);
  const double r_car = 0.5 * config_.car_width_m;
  double k_eff = kappa_star;
  if (pose.valid && pose.linear_v > 0.10) {
    const double k_act = clamp_d(pose.angular_w / pose.linear_v, -4.0, 4.0);
    if (k_act * kappa_star <= 0.0) {
      k_eff = 0.0;
    } else if (kappa_star > 0.0) {
      k_eff = std::min(kappa_star, k_act);
    } else {
      k_eff = std::max(kappa_star, k_act);
    }
  }
  auto arc_hits_obs = [&](
    double d_min_o, double d_max_o, double y_min_o, double y_max_o, double k_arc, double extra_m)
  {
    const double pad = config_.obs_realign_lat_margin_m + extra_m;
    if (std::abs(k_arc) < 0.05) {
      return (y_max_o > -(r_car + pad)) && (y_min_o < (r_car + pad));
    }
    const double R_c = 1.0 / k_arc;
    const double abs_R = std::abs(R_c);
    const double r_outer = std::hypot(L_r, abs_R + r_car) + pad;
    const double r_inner = std::max(0.0, abs_R - r_car - pad);
    const double x_near = L_r + std::max(0.0, d_min_o);
    const double x_far = L_r + std::max(0.0, std::min(d_max_o, d_min_o + 0.14));
    const double y_near = clamp_d(R_c, y_min_o, y_max_o);
    const double r_obs_min = std::hypot(x_near, y_near - R_c);
    const double dy_far = std::max(std::abs(y_min_o - R_c), std::abs(y_max_o - R_c));
    const double r_obs_max = std::hypot(x_far, dy_far);
    return (r_obs_max >= r_inner) && (r_obs_min <= r_outer);
  };

  double nearest_in_path_d_min = 1e9;
  EgoObstacleSlot * imminent_slot = nullptr;
  double best_imminent_d_min = 1e9;
  bool triggered_tactical = false;
  const double path_lat_half = r_car + config_.obs_realign_lat_margin_m + 0.015;
  const double curve_k_mag = std::max(
    std::abs(kappa_star),
    std::max(std::abs(edge_res.kappa_near), std::abs(edge_res.kappa_far)));
  const bool in_tight_curve = (curve_k_mag > 0.85);
  const bool in_tactical_curve_zone = in_tight_curve ||
    (phase_ == TopologyPhase::FORK_S_CURVE) ||
    (phase_ == TopologyPhase::RB1_ACTIVE) ||
    (phase_ == TopologyPhase::RB2_ACTIVE) ||
    (phase_ == TopologyPhase::RB2_EXIT);
  const double eff_trigger_dist =
    config_.obs_realign_trigger_dist_m + (in_tight_curve ? 0.025 : 0.0);
  const double eff_extra_lat = in_tight_curve ? 0.008 : 0.0;

  for (auto & s : ego_obstacles_) {
    const int max_miss_allowed = (s.d_center_m < 0.28) ? 14 : 3;
    if (!s.confirmed || s.miss_frames > max_miss_allowed) {
      continue;
    }
    const double d_min = s.d_center_m - s.half_len_m;
    const double d_max = s.d_center_m + s.half_len_m;
    const double y_min = s.y_lat_m - s.half_w_m;
    const double y_max = s.y_lat_m + s.half_w_m;
    if (d_min > -0.02 && y_max > -path_lat_half && y_min < path_lat_half) {
      nearest_in_path_d_min = std::min(nearest_in_path_d_min, d_min);
    }
    bool hit_std = (d_min >= -0.02 && d_min <= eff_trigger_dist &&
      arc_hits_obs(d_min, d_max, y_min, y_max, k_eff, eff_extra_lat));
    bool hit_tactical = false;
    if (config_.enable_curve_cone_tactical_reverse && !s.is_no_entry &&
      in_tactical_curve_zone && s.tactical_rev_count < 1 && d_min >= 0.01)
    {
      const bool in_front_corridor =
        (y_max > -(r_car + 0.045)) && (y_min < (r_car + 0.045));
      const bool hard_steer_saturated =
        (std::abs(kappa_star) >= 1.85) && (d_min <= 0.20) && in_front_corridor;
      const bool tight_curve_nose_pinched =
        (std::abs(kappa_star) >= 1.15) && (d_min <= 0.18) &&
        arc_hits_obs(d_min, d_max, y_min, y_max, k_eff, eff_extra_lat + 0.016);
      hit_tactical = hard_steer_saturated || tight_curve_nose_pinched;
    }
    if (hit_std || hit_tactical) {
      if (d_min < best_imminent_d_min) {
        best_imminent_d_min = d_min;
        imminent_slot = &s;
        triggered_tactical = hit_tactical;
      }
    }
  }

  const bool cone_ahead_of_yellow = config_.enable_curve_cone_tactical_reverse &&
    (imminent_slot != nullptr) && yellow_dist_valid && (best_imminent_d_min < yellow_d_bumper_m - 0.12);
  const bool yellow_close_obs = config_.enable_curve_cone_tactical_reverse ?
    (yellow_ahead && !cone_ahead_of_yellow &&
      ((yellow_dist_valid && yellow_d_bumper_m < 0.28) ||
       (!yellow_dist_valid && (imminent_slot == nullptr || best_imminent_d_min > 0.14)))) :
    (yellow_ahead && (!yellow_dist_valid || yellow_d_bumper_m < 0.32));

  if (obs_realign_active_) {
    obs_realign_elapsed_sec_ += dt;
    const double step_rev_m = has_prev_pose_ ?
      std::max(0.0, -frame_ds_) : (config_.escape_reverse_speed_mps * dt);
    obs_realign_rev_dist_m_ += step_rev_m;
    const double eff_min_dur = obs_realign_is_tactical_ ? 0.35 : config_.obs_realign_min_dur_sec;
    const double eff_max_dur = obs_realign_is_tactical_ ? 1.15 : config_.obs_realign_max_dur_sec;
    const double eff_max_rev_dist = obs_realign_is_tactical_ ?
      config_.curve_cone_tactical_rev_dist_m : config_.obs_realign_max_rev_dist_m;
    const double eff_cooldown = obs_realign_is_tactical_ ? 0.45 : config_.obs_realign_cooldown_sec;
    const bool min_rev_moved = !obs_realign_is_tactical_ ||
      (obs_realign_rev_dist_m_ >= std::min(0.035, 0.65 * eff_max_rev_dist));
    const bool cleared =
      (obs_realign_elapsed_sec_ >= eff_min_dur) &&
      min_rev_moved &&
      (nearest_in_path_d_min >= 0.25);
    if (cleared ||
      obs_realign_rev_dist_m_ >= eff_max_rev_dist ||
      obs_realign_elapsed_sec_ >= eff_max_dur ||
      yellow_close_obs)
    {
      const double pre_steer_cap = obs_realign_is_tactical_ ? 1.85 : 1.65;
      obs_realign_active_ = false;
      obs_realign_is_tactical_ = false;
      obs_realign_elapsed_sec_ = 0.0;
      obs_realign_rev_dist_m_ = 0.0;
      obs_realign_cooldown_rem_ = eff_cooldown;
      last_speed_cmd_ = 0.0;
      prev_kappa_ = (obs_realign_pass_side_ > 0) ?
        std::min(k_left, pre_steer_cap) : -std::min(k_right, pre_steer_cap);
      has_edge_kappa_ = true;
      return false;
    }
    io_res.escape_active = true;
    io_res.linear_speed_mps = -config_.escape_reverse_speed_mps;
    io_res.yaw_rate_rps = clamp_d(
      io_res.linear_speed_mps * obs_realign_rev_kappa_, -config_.max_yaw_rate, config_.max_yaw_rate);
    io_res.mode_tag = "edge_obs_rev";
    last_speed_cmd_ = io_res.linear_speed_mps;
    return true;
  }

  if (imminent_slot == nullptr) {
    obs_realign_clear_arc_m_ += std::max(0.0, frame_ds_);
    const double clear_reset_arc = config_.enable_curve_cone_tactical_reverse ? 0.28 : 0.55;
    if (obs_realign_retries_used_ > 0 && obs_realign_clear_arc_m_ >= clear_reset_arc) {
      obs_realign_retries_used_ = 0;
      obs_realign_clear_arc_m_ = 0.0;
    }
    return false;
  }

  if (config_.enable_obs_realign_reverse && !yellow_close_obs && !escape_active_ &&
    obs_realign_cooldown_rem_ <= 0.0 &&
    (triggered_tactical || obs_realign_retries_used_ < config_.obs_realign_max_retries))
  {
    int desired_pass = (imminent_slot->pass_side != 0) ?
      imminent_slot->pass_side : ((imminent_slot->y_lat_m <= 0.0) ? +1 : -1);
    const bool view_occluded_short =
      edge_res.centerline.empty() || (edge_res.centerline.back().s_m < 0.38);
    double bend_k = (std::abs(edge_res.kappa_near) > 0.35) ?
      edge_res.kappa_near : edge_res.kappa_far;
    if (!imminent_slot->is_no_entry && view_occluded_short &&
      std::abs(bend_k) <= 0.35 && curve_mem_age_sec_ <= 0.80 && std::abs(curve_mem_k_) >= 0.65)
    {
      bend_k = curve_mem_k_;
    }
    const bool on_straight = (std::abs(bend_k) < 0.55) &&
      (phase_ != TopologyPhase::RB1_ACTIVE) && (phase_ != TopologyPhase::RB2_ACTIVE);
    if (on_straight) {
      double y_left_ref = +0.22;
      double y_right_ref = -0.22;
      if (edge_res.valid && !edge_res.centerline.empty()) {
        const EdgeCenterPoint * best_cp = &edge_res.centerline.front();
        double best_dd = 1e9;
        for (const auto & cp : edge_res.centerline) {
          const double dd = std::abs(cp.d_m - imminent_slot->d_center_m);
          if (dd < best_dd) {
            best_dd = dd;
            best_cp = &cp;
          }
        }
        y_left_ref = best_cp->y_raw_left;
        y_right_ref = best_cp->y_raw_right;
      }
      const double gap_l = y_left_ref - (imminent_slot->y_lat_m + imminent_slot->half_w_m);
      const double gap_r = (imminent_slot->y_lat_m - imminent_slot->half_w_m) - y_right_ref;
      if (imminent_slot->y_lat_m > 0.03 && gap_r >= 0.16 && gap_r >= gap_l) {
        desired_pass = -1;
      } else if (imminent_slot->y_lat_m < -0.03 && gap_l >= 0.16 && gap_l >= gap_r) {
        desired_pass = +1;
      }
    } else if (config_.enable_curve_cone_tactical_reverse ||
      config_.enable_sharp_curve_agile_steer ||
      config_.enable_concentric_curve_mode)
    {
      if (edge_res.valid && !edge_res.centerline.empty()) {
        const EdgeCenterPoint * best_cp = &edge_res.centerline.front();
        double best_dd = 1e9;
        for (const auto & cp : edge_res.centerline) {
          const double dd = std::abs(cp.d_m - imminent_slot->d_center_m);
          if (dd < best_dd) {
            best_dd = dd;
            best_cp = &cp;
          }
        }
        const double nom_w = std::max(0.38, config_.nominal_lane_width_m);
        double eff_y_l = best_cp->y_raw_left;
        double eff_y_r = best_cp->y_raw_right;
        if (bend_k < -0.50) {
          eff_y_r = std::min(eff_y_r, eff_y_l - nom_w);
        } else if (bend_k > 0.50) {
          eff_y_l = std::max(eff_y_l, eff_y_r + nom_w);
        }
        if (imminent_slot->d_center_m > best_cp->d_m + 0.03 && std::abs(bend_k) > 0.50) {
          const double d0 = std::max(0.0, best_cp->d_m);
          const double d1 = std::min(0.75, imminent_slot->d_center_m);
          const double dy_curve = clamp_d(0.5 * bend_k * (d1 * d1 - d0 * d0), -0.25, 0.25);
          eff_y_l += dy_curve;
          eff_y_r += dy_curve;
        }
        const double gap_l = eff_y_l - (imminent_slot->y_lat_m + imminent_slot->half_w_m);
        const double gap_r = (imminent_slot->y_lat_m - imminent_slot->half_w_m) - eff_y_r;
        const bool agile_only = !config_.enable_curve_cone_tactical_reverse &&
          (config_.enable_sharp_curve_agile_steer || config_.enable_concentric_curve_mode);
        if (agile_only) {
          if (std::abs(bend_k) <= 0.55 && curve_mem_age_sec_ <= 0.80 && std::abs(curve_mem_k_) >= 0.65) {
            bend_k = curve_mem_k_;
          }
          // Pick wider gap, allowing gentle inner-curve preference only when gaps are comparable
          const double score_l_ag = gap_l + ((bend_k > 0.55 && gap_l >= 0.16) ? 0.04 : 0.0);
          const double score_r_ag = gap_r + ((bend_k < -0.55 && gap_r >= 0.16) ? 0.04 : 0.0);
          desired_pass = (score_l_ag >= score_r_ag) ? +1 : -1;
        } else {
          const bool counter_curve_bad =
            (bend_k > 0.55 && desired_pass < 0 && gap_l >= 0.14 && gap_l > gap_r + 0.02) ||
            (bend_k < -0.55 && desired_pass > 0 && gap_r >= 0.14 && gap_r > gap_l + 0.02);
          if (imminent_slot->pass_side == 0 || counter_curve_bad) {
            if (bend_k > 0.55 && gap_l >= 0.14) {
              desired_pass = +1;
            } else if (bend_k < -0.55 && gap_r >= 0.14) {
              desired_pass = -1;
            } else {
              desired_pass = (gap_l >= gap_r) ? +1 : -1;
            }
          }
        }
      } else if (imminent_slot->pass_side == 0 && std::abs(bend_k) > 0.80) {
        desired_pass = (bend_k > 0.0) ? +1 : -1;
      }
    }

    imminent_slot->pass_side = desired_pass;
    obs_realign_pass_side_ = desired_pass;
    obs_realign_is_tactical_ = triggered_tactical;
    obs_realign_rev_kappa_ = (desired_pass > 0) ?
      -std::min(k_right, triggered_tactical ? 2.60 : 2.20) :
      +std::min(k_left, triggered_tactical ? 2.35 : 2.10);
    obs_realign_active_ = true;
    obs_realign_elapsed_sec_ = 0.0;
    obs_realign_rev_dist_m_ = 0.0;
    obs_realign_clear_arc_m_ = 0.0;
    if (triggered_tactical) {
      imminent_slot->tactical_rev_count++;
    } else {
      obs_realign_retries_used_++;
    }
    io_res.escape_active = true;
    io_res.linear_speed_mps = -config_.escape_reverse_speed_mps;
    io_res.yaw_rate_rps = clamp_d(
      io_res.linear_speed_mps * obs_realign_rev_kappa_, -config_.max_yaw_rate, config_.max_yaw_rate);
    io_res.mode_tag = "edge_obs_rev";
    last_speed_cmd_ = io_res.linear_speed_mps;
    return true;
  }
  return false;
}

bool BevDwaPlanner::try_anti_stall_escape(
  const VehiclePose2D & pose,
  double dt,
  bool yellow_ahead,
  bool edge_lost,
  double corridor_len_m,
  double kappa_star,
  const char * mode_tag,
  BevDwaPlanResult & io_res,
  bool compass_steer_valid,
  double compass_goal_err_rad,
  bool has_near_blocking_obs)
{
  io_res.escape_retries_used = escape_retries_used_;
  if (!config_.enable_anti_stall_escape || yellow_ahead) {
    lost_accum_sec_ = 0.0;
    stall_accum_sec_ = 0.0;
    odom_freeze_accum_sec_ = 0.0;
    return false;
  }
  auto compute_rev_kappa = [&]() -> double {
    const double rk = std::abs(config_.escape_reverse_kappa);
    if (compass_steer_valid && std::abs(compass_goal_err_rad) > 0.45) {
      // Negative speed reverses yaw direction: to swing nose toward compass_goal_err_rad > 0 (LEFT),
      // steer right while reversing (-rk) -> yaw_rate = (-v) * (-rk) > 0 (CCW)!
      const double desired_nose_dir = (compass_goal_err_rad >= 0.0) ? 1.0 : -1.0;
      return -desired_nose_dir * rk;
    }
    return (kappa_star >= 0.0) ? -rk : +rk;
  };
  if (escape_active_) {
    escape_elapsed_sec_ += dt;
    if (!edge_lost && corridor_len_m >= 0.35 && !has_near_blocking_obs) {
      escape_clear_frames_++;
    } else {
      escape_clear_frames_ = 0;
    }
    const bool early_recovered =
      (escape_elapsed_sec_ >= config_.escape_min_dur_sec) && (escape_clear_frames_ >= 3);
    if (early_recovered || escape_elapsed_sec_ >= config_.escape_reverse_dur_sec) {
      escape_active_ = false;
      escape_elapsed_sec_ = 0.0;
      escape_clear_frames_ = 0;
      escape_locked_rev_kappa_ = 0.0;
      stall_accum_sec_ = 0.0;
      lost_accum_sec_ = 0.0;
      odom_freeze_accum_sec_ = 0.0;
      last_speed_cmd_ = 0.0;
      return false;
    }
    io_res.escape_active = true;
    io_res.linear_speed_mps = -config_.escape_reverse_speed_mps;
    io_res.yaw_rate_rps = clamp_d(
      io_res.linear_speed_mps * escape_locked_rev_kappa_, -config_.max_yaw_rate, config_.max_yaw_rate);
    io_res.mode_tag = mode_tag;
    return true;
  }

  // Normal driving recovery resets retry budget so multiple incidents on one lap can escape
  if (!edge_lost && corridor_len_m >= 0.30) {
    lost_accum_sec_ = 0.0;
    escape_recovery_arc_m_ += std::max(0.0, frame_ds_);
    if (escape_retries_used_ > 0 && escape_recovery_arc_m_ >= config_.escape_reset_arc_m) {
      escape_retries_used_ = 0;
      escape_recovery_arc_m_ = 0.0;
      io_res.escape_retries_used = 0;
    }
  } else if (edge_lost) {
    lost_accum_sec_ += dt;
    escape_recovery_arc_m_ = 0.0;
  }

  last_frame_open_road_ = (!edge_lost && corridor_len_m >= 0.45 && !has_near_blocking_obs);
  const bool odom_stalled_tick =
    pose.valid && (last_speed_cmd_ > 0.06) && (std::abs(pose.linear_v) < 0.02);
  if (odom_stalled_tick && config_.enable_odom_freeze_fallback && last_frame_open_road_) {
    odom_freeze_accum_sec_ += dt;
  } else {
    odom_freeze_accum_sec_ = std::max(0.0, odom_freeze_accum_sec_ - 2.0 * dt);
  }
  const bool freeze_shield_active =
    config_.enable_odom_freeze_fallback && last_frame_open_road_ && (odom_freeze_accum_sec_ <= 2.50);

  if (odom_stalled_tick && !freeze_shield_active) {
    stall_accum_sec_ += dt;
  } else {
    stall_accum_sec_ = std::max(0.0, stall_accum_sec_ - 2.0 * dt);
  }

  const bool stall_trig = (stall_accum_sec_ >= config_.stall_detect_sec);
  const bool lost_trig = (lost_accum_sec_ >= config_.lost_escape_sec);
  if ((stall_trig || lost_trig) && escape_retries_used_ < config_.max_escape_retries) {
    escape_active_ = true;
    escape_elapsed_sec_ = 0.0;
    escape_clear_frames_ = 0;
    escape_recovery_arc_m_ = 0.0;
    escape_retries_used_++;
    escape_locked_rev_kappa_ = compute_rev_kappa();
    io_res.escape_retries_used = escape_retries_used_;
    io_res.escape_active = true;
    io_res.linear_speed_mps = -config_.escape_reverse_speed_mps;
    io_res.yaw_rate_rps = clamp_d(
      io_res.linear_speed_mps * escape_locked_rev_kappa_, -config_.max_yaw_rate, config_.max_yaw_rate);
    io_res.mode_tag = mode_tag;
    return true;
  }
  return false;
}

void BevDwaPlanner::apply_speed_slew_and_ackermann_yaw(
  const VehiclePose2D & pose,
  double dt,
  double v_target,
  double kappa_star,
  BevDwaPlanResult & io_res)
{
  const double v_clamped = clamp_d(v_target, config_.min_speed_mps, config_.max_speed_mps);
  io_res.speed_cap_mps = v_clamped;

  const double max_up = last_speed_cmd_ + config_.max_accel_mps2 * dt;
  const double max_dn = last_speed_cmd_ - config_.max_decel_mps2 * dt;
  double v_cmd = clamp_d(v_clamped, max_dn, max_up);
  v_cmd = clamp_d(v_cmd, 0.0, config_.max_speed_mps);
  last_speed_cmd_ = v_cmd;

  const double k_left = std::max(0.5, config_.kappa_max_left);
  const double k_right = std::max(0.5, config_.kappa_max_right);
  const double v_for_steer = (v_cmd > 0.01) ? std::max(v_cmd, config_.steer_launch_v_floor) : 0.0;
  const double abs_k = std::abs(kappa_star);
  const double k_ref_max = (kappa_star >= 0.0) ? k_left : k_right;
  const double k_frac = clamp_d(abs_k / std::max(0.5, k_ref_max), 0.0, 1.0);
  const double nl_boost = 1.0 + config_.large_angle_boost_max * std::max(0.0, (k_frac - 0.35) / 0.65);

  double omega_cmd = v_for_steer * kappa_star * nl_boost;
  const double raw_gyro = (pose.has_raw_imu_gyro && std::isfinite(pose.raw_imu_gyro_z)) ?
    pose.raw_imu_gyro_z : pose.angular_w;
  if ((pose.valid || pose.has_raw_imu_gyro) && std::isfinite(raw_gyro) &&
    v_cmd > 0.05 && config_.imu_yaw_kp > 0.0)
  {
    const double omega_target = v_cmd * kappa_star;
    const double omega_imu = raw_gyro -
      (preflight_.gyro_calibrated ? preflight_.gyro_bias_rps : 0.0);
    if (k_frac < 0.94 && std::abs(omega_imu) <= std::max(1.2, std::abs(omega_target) + 0.8)) {
      const double p_corr = clamp_d(config_.imu_yaw_kp * (omega_target - omega_imu), -0.25, 0.25);
      omega_cmd += p_corr;
    }
  }
  omega_cmd = clamp_d(omega_cmd, -config_.max_yaw_rate, config_.max_yaw_rate);

  io_res.linear_speed_mps = v_cmd;
  io_res.yaw_rate_rps = omega_cmd;
}

BevDwaPlanResult BevDwaPlanner::step_edge_arc(
  const EdgeLaneResult & edge_res,
  bool has_near_cone,
  bool has_near_no_entry,
  const VehiclePose2D & pose,
  const std::vector<GroundDetection> & valid_digits,
  bool yellow_ahead,
  bool yellow_dist_valid,
  double yellow_d_bumper_m,
  double yellow_speed_cap_mps,
  bool is_holding_yellow_stop,
  double now_sec,
  double det_age_sec,
  bool has_new_det_packet)
{
  BevDwaPlanResult res{};

  double dt = 0.033;
  if (edge_frame_begun_) {
    dt = edge_frame_dt_;
    edge_frame_begun_ = false;
  } else {
    dt = compute_pose_step_dt(pose, now_sec);
  }

  const double L_r = std::max(0.05, config_.rear_axle_to_bumper_m);
  const double v_meas = (pose.valid && std::isfinite(pose.linear_v)) ?
    pose.linear_v : last_speed_cmd_;
  const double raw_gyro = (pose.has_raw_imu_gyro && std::isfinite(pose.raw_imu_gyro_z)) ?
    pose.raw_imu_gyro_z : pose.angular_w;
  const double w_meas = ((pose.valid || pose.has_raw_imu_gyro) && std::isfinite(raw_gyro)) ?
    (raw_gyro - (preflight_.gyro_calibrated ? preflight_.gyro_bias_rps : 0.0)) :
    (last_speed_cmd_ * prev_kappa_);

  // Compensate YOLO pipeline transport latency into the current rear-axle bumper frame
  std::vector<GroundDetection> comp_digits = valid_digits;
  if (det_age_sec > 0.005 && det_age_sec < 0.30) {
    const double ds_age = std::max(0.0, v_meas) * det_age_sec;
    const double dyaw_age = clamp_d(w_meas * det_age_sec, -0.35, 0.35);
    for (auto & gd : comp_digits) {
      propagate_rear_axle_pt(gd.d_bumper_m, gd.y_lat_m, L_r, ds_age, 0.0, dyaw_age);
    }
  }

  const double width_m = edge_res.valid ? edge_res.measured_lane_width_m : config_.nominal_lane_width_m;
  const double far_width_m = edge_res.valid ? edge_res.far_lane_width_m : width_m;
  const double visual_yaw_rad = edge_res.valid ? edge_res.heading_err_rad : 0.0;
  const bool clean_straight = edge_res.valid && edge_res.clean_straight;
  const double straight_free_len_m = edge_res.valid ? edge_res.straight_free_len_m : 0.0;
  const bool t_junction_right_open = edge_res.valid && edge_res.t_junction_right_open;
  const bool left_branch_open = edge_res.valid && edge_res.left_branch_open;
  const bool right_branch_open = edge_res.valid && edge_res.right_branch_open;

  // Strict geometric split scout: NEVER mistake twin straight digits for a fork/roundabout!
  const bool waiting_decision_phase =
    (phase_ == TopologyPhase::CRUISE_START) ||
    (phase_ == TopologyPhase::RB1_APPROACH) ||
    (phase_ == TopologyPhase::RB2_APPROACH);
  const bool geo_split_open =
    edge_res.valid && (far_width_m > 0.56 || width_m > 0.56 || (left_branch_open && right_branch_open));
  const bool no_yellow_fork_scout_active =
    waiting_decision_phase && !is_holding_yellow_stop && !yellow_ahead && geo_split_open;

  const double width_for_topo = no_yellow_fork_scout_active ?
    std::max(width_m, far_width_m) : width_m;

  const bool far_wide_split =
    edge_res.valid && ((far_width_m > 0.60) || (far_width_m > 0.56 && straight_free_len_m < 0.50));

  update_topology_and_finish_state(
    pose, dt, width_for_topo, visual_yaw_rad, clean_straight, straight_free_len_m,
    t_junction_right_open,
    left_branch_open || far_wide_split,
    right_branch_open || far_wide_split,
    edge_res.edge_dead_end_ahead,
    comp_digits, yellow_ahead, yellow_dist_valid, yellow_d_bumper_m,
    is_holding_yellow_stop, now_sec, res);
  res.measured_lane_width_m = width_m;

  if (is_holding_yellow_stop) {
    last_speed_cmd_ = 0.0;
    stall_accum_sec_ = 0.0;
    lost_accum_sec_ = 0.0;
    odom_freeze_accum_sec_ = 0.0;
    escape_active_ = false;
    escape_clear_frames_ = 0;
    obs_realign_active_ = false;
    obs_realign_elapsed_sec_ = 0.0;
    obs_realign_rev_dist_m_ = 0.0;
    has_edge_kappa_ = false;
    res.mode_tag = "edge_yellow_stop";
    return res;
  }

  // Rear-axle dead-reckon and refresh Stage-1 Fork/RB Digit Capture (if active)
  if (fork_digit_capture_active_) {
    const double ds_cmd_step = std::max(0.0, last_speed_cmd_) * dt;
    const double ds_dig =
      (frame_ds_ < 0.25 * ds_cmd_step && last_speed_cmd_ > 0.08) ? (0.85 * ds_cmd_step) : frame_ds_;
    fork_digit_cmd_dist_m_ += 0.85 * ds_cmd_step;
    fork_digit_elapsed_sec_ += dt;
    propagate_rear_axle_pt(
      fork_digit_d_m_, fork_digit_y_m_, L_r, ds_dig, frame_dlat_, frame_dyaw_);
    for (const auto & gd : comp_digits) {
      if (gd.type == SemanticObjectType::BONUS_DIGIT && gd.digit == fork_digit_id_ &&
        gd.confidence >= config_.digit_min_conf)
      {
        const double dd = gd.d_bumper_m - fork_digit_d_m_;
        const double dy = gd.y_lat_m - fork_digit_y_m_;
        if (dd * dd + dy * dy <= 0.16 * 0.16) {
          fork_digit_d_m_ = 0.55 * fork_digit_d_m_ + 0.45 * gd.d_bumper_m;
          fork_digit_y_m_ = 0.55 * fork_digit_y_m_ + 0.45 * gd.y_lat_m;
          break;
        }
      }
    }
    const bool obs_blocks_fork_digit =
      (has_near_cone || has_near_no_entry) &&
      ((edge_res.nearest_obs_d_min_m < 0.55) ||
       (edge_res.nearest_obs_d_min_m < std::max(0.20, fork_digit_d_m_ + config_.obs_digit_sep_m)));
    const bool rolled_past = (fork_digit_d_m_ <= -config_.fork_digit_overshoot_m);
    const bool cmd_rolled_past =
      (fork_digit_cmd_dist_m_ >= fork_digit_init_d_m_ + config_.fork_digit_overshoot_m + 0.04);
    const bool max_arc_reached =
      ((phase_arc_m_ - fork_digit_arc_start_) >= config_.fork_digit_max_dist_m);
    const bool timeout_reached = (fork_digit_elapsed_sec_ >= 1.65);
    const bool is_rb_phase =
      (phase_ == TopologyPhase::RB1_ACTIVE) || (phase_ == TopologyPhase::RB2_ACTIVE);
    // In roundabout throats, the blue island ahead makes straight_free_len_m naturally short:
    // keep Stage-1 digit alignment alive until we roll onto the digit OR island closes < 0.12m!
    const bool throat_closing = is_rb_phase ?
      (straight_free_len_m < 0.12 && fork_digit_d_m_ < -0.02) :
      (straight_free_len_m < 0.24 && fork_digit_d_m_ > 0.14);
    if (rolled_past || cmd_rolled_past || max_arc_reached || timeout_reached ||
      throat_closing || obs_blocks_fork_digit)
    {
      fork_digit_capture_active_ = false;
    }
  }

  double goal_yaw = 0.0;
  bool goal_yaw_active = false;
  bool forbid_reverse_yaw = false;
  double reverse_yaw = kPi;
  int branch_bias = 0;
  compute_topology_compass(goal_yaw, goal_yaw_active, forbid_reverse_yaw, reverse_yaw, branch_bias);
  res.goal_yaw_rad = goal_yaw;
  res.goal_yaw_active = goal_yaw_active;

  res.has_near_obstacle = has_near_cone || has_near_no_entry;
  res.has_no_entry_near = has_near_no_entry;
  res.nearest_obs_d_m = edge_res.nearest_obs_d_min_m;
  res.glare_rows_clamped = edge_res.glare_rows_clamped;
  res.fork_digit_capture_active = fork_digit_capture_active_;

  const double clean_k_near = edge_res.valid ? clamp_d(edge_res.kappa_near, -2.5, 2.5) : 0.0;
  const double clean_k_far = edge_res.valid ? clamp_d(edge_res.kappa_far, -2.5, 2.5) : 0.0;
  const double road_kappa = edge_res.valid ?
    ((std::abs(clean_k_far) > std::abs(clean_k_near)) ? clean_k_far : clean_k_near) : 0.0;

  const bool in_fork_or_t =
    (!fork_digit_capture_active_) && (
      (branch_bias != 0) ||
      (phase_ == TopologyPhase::FORK_RIGHT_ENTER) ||
      (phase_ == TopologyPhase::FORK_T_RIGHT_TURN));
  // Rules: curves NEVER contain bonus digits; gate on LOCAL near curvature so an upcoming bend
  // ahead or a lingering RB exit phase never kills a straight digit approach!
  const bool yellow_close = yellow_ahead &&
    (!yellow_dist_valid || yellow_d_bumper_m < config_.yellow_digit_gate_dist_m);
  const bool allow_digit_track =
    (fork_digit_capture_active_) ||
    ((!in_fork_or_t) && (!no_yellow_fork_scout_active) &&
     (config_.max_digit_lateral_shift_m > 0.01) && (width_m < 0.54) &&
     (std::abs(clean_k_near) <= 0.75));

  std::vector<GroundDetection> locked_digits;
  if (fork_digit_capture_active_) {
    GroundDetection fk{};
    fk.type = SemanticObjectType::BONUS_DIGIT;
    fk.digit = fork_digit_id_;
    fk.confidence = 0.90;
    fk.d_bumper_m = fork_digit_d_m_;
    fk.y_lat_m = fork_digit_y_m_;
    locked_digits.push_back(fk);
  } else {
    locked_digits = filter_and_lock_straight_digits(comp_digits, allow_digit_track, has_new_det_packet);
  }

  // Robustness-first priority: line-following + obstacle avoidance ALWAYS win over near/overlapping bonus digits!
  bool apply_digit_this_frame = allow_digit_track && !locked_digits.empty();
  if (apply_digit_this_frame && res.has_no_entry_near) {
    apply_digit_this_frame = false;
  } else if (apply_digit_this_frame && res.has_near_obstacle) {
    const double d_dig = locked_digits[0].d_bumper_m;
    const double y_dig = locked_digits[0].y_lat_m;
    const double d_obs_lo = edge_res.nearest_obs_d_min_m;
    if (digit_obstacle_risk_s(d_dig, y_dig) > 0.0 || d_obs_lo < 0.28) {
      apply_digit_this_frame = false;
    }
  }
  const double near_lat_err_m = edge_res.valid ? edge_res.lat_err_m : 0.0;
  if (apply_digit_this_frame && !fork_digit_capture_active_) {
    const double d_dig_gate = locked_digits[0].d_bumper_m;
    const bool far_bend_digit = (d_dig_gate > 0.55 && std::abs(clean_k_far) > 0.95);
    if (std::abs(clean_k_near) > 0.55 || std::abs(near_lat_err_m) > 0.12 ||
      std::abs(visual_yaw_rad) > 0.35 || far_bend_digit)
    {
      apply_digit_this_frame = false;
    }
  }
  if (apply_digit_this_frame && !fork_digit_capture_active_ && yellow_close) {
    const double d_dig = locked_digits[0].d_bumper_m;
    const bool yellow_ahead_of_digit =
      (!yellow_dist_valid) || (d_dig >= yellow_d_bumper_m - 0.12);
    if (yellow_ahead_of_digit) {
      apply_digit_this_frame = false;
    }
  }

  const double k_left = std::max(0.5, config_.kappa_max_left);
  const double k_right = std::max(0.5, config_.kappa_max_right);
  const double kappa_init = (v_meas > 0.12) ?
    clamp_d(w_meas / v_meas, -k_right, k_left) :
    clamp_d(prev_kappa_, -k_right, k_left);

  const bool in_fork_s_curve = (phase_ == TopologyPhase::FORK_S_CURVE);
  const bool sharp_curve_agile = !config_.enable_concentric_curve_mode &&
    config_.enable_sharp_curve_agile_steer &&
    (std::max(std::abs(clean_k_near), std::abs(clean_k_far)) >= 1.05);
  double Ld = clamp_d(
    config_.pp_lookahead_base_m + config_.pp_lookahead_speed_gain * std::max(0.0, v_meas),
    config_.pp_lookahead_min_m, config_.pp_lookahead_max_m);
  if (config_.enable_concentric_curve_mode) {
    if (res.has_no_entry_near) {
      Ld = std::min(Ld, 0.19);
    } else if (res.has_near_obstacle && edge_res.nearest_obs_d_min_m < 0.38) {
      Ld = std::min(Ld, 0.21);
    } else if (std::abs(clean_k_near) > 1.65) {
      Ld = std::min(Ld, 0.22);
    }
    if (!fork_digit_capture_active_ && !res.has_near_obstacle) {
      const bool c_inflection = (clean_k_near * clean_k_far < -0.35);
      const bool c_exit_str =
        (std::abs(clean_k_near) > 1.05) && (std::abs(clean_k_far) < 0.50 * std::abs(clean_k_near));
      if (c_inflection || c_exit_str) {
        Ld = std::max(config_.pp_lookahead_min_m, std::min(Ld, 0.20));
      }
    }
  } else {
    if (res.has_near_obstacle || std::abs(clean_k_near) > 1.55) {
      Ld = std::min(Ld, 0.22);
    } else if (std::abs(clean_k_near) > 0.85) {
      Ld = std::min(Ld, 0.25);
    }
    if (sharp_curve_agile && !in_fork_s_curve && !fork_digit_capture_active_ &&
      (!res.has_near_obstacle || edge_res.nearest_obs_d_min_m > 0.30))
    {
      const bool agile_inflection = (clean_k_near * clean_k_far < -0.35);
      const bool agile_exit_str =
        (std::abs(clean_k_near) > 1.05) && (std::abs(clean_k_far) < 0.50 * std::abs(clean_k_near));
      if (agile_inflection || agile_exit_str) {
        Ld = std::max(config_.pp_lookahead_min_m, std::min(Ld, 0.19));
      }
    }
    if (in_fork_s_curve && !res.has_near_obstacle) {
      const bool s_inflection = (clean_k_near * clean_k_far < -0.35);
      const bool s_exit_straight =
        (std::abs(clean_k_near) > 1.05) && (std::abs(clean_k_far) < 0.50 * std::abs(clean_k_near));
      if (s_inflection || s_exit_straight) {
        Ld = std::max(config_.pp_lookahead_min_m, std::min(Ld, 0.19));
      }
    }
  }

  res.corridor_slices = edge_res.corridor_slices;
  int hud_hit_digit = 0;
  double hud_digit_shift_m = 0.0;
  apply_digit_bias_to_corridor(
    locked_digits, apply_digit_this_frame, res.corridor_slices, hud_hit_digit, hud_digit_shift_m,
    Ld, fork_digit_capture_active_);
  if (fork_digit_capture_active_) {
    if (!res.has_near_obstacle) {
      Ld = clamp_d(fork_digit_d_m_, 0.22, 0.30);
    } else {
      Ld = std::min(Ld, 0.22);
    }
    smooth_corridor_centerline(res.corridor_slices);
  } else if (hud_hit_digit > 0) {
    Ld = std::min(Ld, 0.20);
    smooth_corridor_centerline(res.corridor_slices);
  }

  int valid_slices = 0;
  for (const auto & sl : res.corridor_slices) {
    if (sl.valid) {
      valid_slices++;
    }
  }
  res.total_slice_count = static_cast<int>(res.corridor_slices.size());
  res.valid_slice_count = valid_slices;

  const double lat_err_m = edge_res.valid ? edge_res.lat_err_m : 0.0;
  const double heading_err_rad = edge_res.valid ? edge_res.heading_err_rad : 0.0;
  const double corridor_len_m =
    (edge_res.valid && !edge_res.centerline.empty()) ? edge_res.centerline.back().s_m : 0.0;
  res.road_kappa_fit = road_kappa;
  res.lat_err_m = lat_err_m;
  res.heading_err_rad = heading_err_rad;

  double tx = Ld;
  double ty = 0.0;
  bool has_target = false;
  std::vector<std::pair<double, double>> path_pts;
  std::vector<double> s_pts;
  if (edge_res.valid && !edge_res.centerline.empty()) {
    const auto & cl = edge_res.centerline;
    auto y_with_digit = [&](size_t idx) -> double {
      double y_val = cl[idx].y_m;
      if (hud_hit_digit > 0 && !res.corridor_slices.empty()) {
        const double dm = cl[idx].d_m;
        const BevCorridorSlice * prev_sl = nullptr;
        for (const auto & sl : res.corridor_slices) {
          if (!sl.valid) {
            continue;
          }
          if (std::abs(sl.d_m - dm) <= 0.012) {
            return sl.y_target;
          }
          if (sl.d_m > dm) {
            if (prev_sl != nullptr && (sl.d_m - prev_sl->d_m) <= 0.06) {
              const double a = (dm - prev_sl->d_m) / std::max(1e-6, sl.d_m - prev_sl->d_m);
              return prev_sl->y_target + a * (sl.y_target - prev_sl->y_target);
            }
            if ((sl.d_m - dm) <= 0.035) {
              return sl.y_target;
            }
            break;
          }
          prev_sl = &sl;
        }
        if (prev_sl != nullptr && (dm - prev_sl->d_m) <= 0.035) {
          return prev_sl->y_target;
        }
      }
      return y_val;
    };

    path_pts.reserve(cl.size());
    s_pts.reserve(cl.size());
    for (size_t i = 0; i < cl.size(); ++i) {
      const double py = y_with_digit(i);
      const double px = cl[i].d_m;
      const double s_acc = path_pts.empty() ? 0.0 :
        (s_pts.back() + std::hypot(px - path_pts.back().first, py - path_pts.back().second));
      path_pts.emplace_back(px, py);
      s_pts.push_back(s_acc);
    }

    if (Ld <= cl.front().d_m) {
      tx = path_pts.front().first;
      ty = path_pts.front().second;
      has_target = true;
    } else if (Ld >= cl.back().d_m) {
      tx = path_pts.back().first;
      ty = path_pts.back().second;
      has_target = true;
    } else {
      for (size_t i = 1; i < cl.size(); ++i) {
        if (cl[i].d_m >= Ld) {
          const double dd = std::max(1e-6, cl[i].d_m - cl[i - 1U].d_m);
          const double alpha = (Ld - cl[i - 1U].d_m) / dd;
          tx = path_pts[i - 1U].first + alpha * (path_pts[i].first - path_pts[i - 1U].first);
          ty = path_pts[i - 1U].second + alpha * (path_pts[i].second - path_pts[i - 1U].second);
          has_target = true;
          break;
        }
      }
    }
  }

  // Strictly isolated FORK_S_CURVE Late-Apex / rear-axle off-tracking outward bias:
  // delays apex turn-in so the rear wheel stays cleanly off the inside black border & exit tape.
  // Skipped when enable_concentric_curve_mode is active (global concentric expansion handles it).
  const double offtrack_k_thresh = 0.75;
  if (!config_.enable_concentric_curve_mode &&
    (in_fork_s_curve || sharp_curve_agile) && edge_res.valid && has_target && !res.has_near_obstacle &&
    hud_hit_digit == 0 && !fork_digit_capture_active_ && std::abs(clean_k_near) > offtrack_k_thresh)
  {
    const double hairpin_fade = in_fork_s_curve ?
      clamp_d((2.10 - std::abs(clean_k_near)) / 0.35, 0.0, 1.0) : 1.0;
    const double offtrack_gain = in_fork_s_curve ? 0.50 : 0.62;
    const double offtrack_cap = in_fork_s_curve ? 0.024 : 0.032;
    const double offtrack_m = hairpin_fade * clamp_d(
      offtrack_gain * L_r * L_r * (std::abs(clean_k_near) - offtrack_k_thresh), 0.0, offtrack_cap);
    const double out_sign = (clean_k_near > 0.0) ? -1.0 : +1.0;
    const auto & cl = edge_res.centerline;
    size_t safe_idx = 0U;
    double best_sd = 1e9;
    for (size_t i = 0; i < cl.size(); ++i) {
      const double dd = std::abs(cl[i].d_m - tx);
      if (dd < best_sd) {
        best_sd = dd;
        safe_idx = i;
      }
    }
    const double safe_r = std::min(cl[safe_idx].y_safe_right, cl[safe_idx].y_safe_left);
    const double safe_l = std::max(cl[safe_idx].y_safe_right, cl[safe_idx].y_safe_left);
    ty = clamp_d(ty + out_sign * offtrack_m, safe_r, safe_l);
  }

  // Green-line-faithful regulated Pure Pursuit with balanced rear-axle effective offset:
  // keeps tight bends agile without understeering into outer boundaries/cones, while gating
  // curvature lead-in on signed inside drift so the car never pushes itself into the inner tape.
  double k_pp = 0.0;
  double k_far_lead = 0.0;
  double k_psi_term = 0.0;
  double kappa_cmd = prev_kappa_;

  if (edge_res.valid && has_target && path_pts.size() >= 2U) {
    const double eff_offset = clamp_d(0.65 * L_r, 0.10, 0.12);
    const double x_pp = std::max(0.06, tx) + eff_offset;
    k_pp = (2.0 * ty) / std::max(0.015, x_pp * x_pp + ty * ty);

    const double s_mid_target = clamp_d(0.5 * Ld, s_pts.front(), s_pts.back());
    size_t ref_idx = 0;
    double best_ds = 1e9;
    for (size_t i = 0; i < s_pts.size(); ++i) {
      const double ds = std::abs(s_pts[i] - s_mid_target);
      if (ds < best_ds) {
        best_ds = ds;
        ref_idx = i;
      }
    }

    size_t tang_lo = ref_idx;
    size_t tang_hi = ref_idx;
    while (tang_lo > 0 && (s_pts[ref_idx] - s_pts[tang_lo]) < 0.06) {
      tang_lo--;
    }
    while (tang_hi + 1U < s_pts.size() && (s_pts[tang_hi] - s_pts[ref_idx]) < 0.08) {
      tang_hi++;
    }
    if (tang_hi <= tang_lo) {
      tang_lo = 0;
      tang_hi = path_pts.size() - 1U;
    }
    const double tdx = path_pts[tang_hi].first - path_pts[tang_lo].first;
    const double tdy = path_pts[tang_hi].second - path_pts[tang_lo].second;
    const double psi_path = (std::hypot(tdx, tdy) > 1e-4) ? std::atan2(tdy, tdx) : heading_err_rad;
    const double psi_chord = std::atan2(ty, std::max(0.06, tx));
    const double e_psi = wrap_angle_rad(psi_path - psi_chord);
    k_psi_term = (hud_hit_digit > 0 || fork_digit_capture_active_) ?
      0.0 : clamp_d(0.42 * std::sin(e_psi), -0.45, 0.45);

    // Keep clean_k_far strictly in the speed envelope (slow early); only lead in on near curvature
    // when the car has not already drifted toward the inner curve tape.
    const double k_ref = clean_k_near;
    const double inside_drift = (std::abs(k_ref) > 0.35) ?
      (-lat_err_m * ((k_ref >= 0.0) ? 1.0 : -1.0)) : 0.0;
    const double lead_scale = clamp_d(1.0 - inside_drift / 0.025, 0.0, 1.0);
    if (inside_drift > 0.015 && k_psi_term * k_ref > 0.0) {
      k_psi_term = 0.0;
    }
    const bool allow_ff_with_cone = config_.enable_concentric_curve_mode &&
      !res.has_no_entry_near && (std::abs(k_ref) >= 0.55);
    if ((!res.has_near_obstacle || allow_ff_with_cone) &&
      hud_hit_digit == 0 && !fork_digit_capture_active_ &&
      (k_ref * k_pp >= -0.05) && (std::abs(k_ref) > std::abs(k_pp)))
    {
      const double k_excess = (k_ref >= 0.0) ?
        (k_ref - std::max(0.0, k_pp)) :
        (k_ref - std::min(0.0, k_pp));
      const double base_ff = clamp_d(config_.pp_curv_ff_gain, 0.0, 0.90);
      const double tight_t = clamp_d((std::abs(k_ref) - 1.50) / 0.50, 0.0, 1.0);
      const double tight_cap = config_.enable_concentric_curve_mode ? 0.78 : 0.85;
      const double ff_gain = std::max(base_ff, tight_cap * tight_t);
      const double obs_ff_scale = (res.has_near_obstacle && allow_ff_with_cone) ? 0.35 : 1.0;
      k_far_lead = obs_ff_scale * lead_scale * ff_gain * k_excess;
      const double psi_same = (k_psi_term * k_ref > 0.0) ? k_psi_term : 0.0;
      const double sum_k = k_pp + k_far_lead + psi_same;
      if (k_ref >= 0.0 && sum_k > k_ref) {
        k_far_lead = std::max(0.0, k_ref - k_pp - std::max(0.0, k_psi_term));
      } else if (k_ref < 0.0 && sum_k < k_ref) {
        k_far_lead = std::min(0.0, k_ref - k_pp - std::min(0.0, k_psi_term));
      }
    }
    kappa_cmd = k_pp + k_far_lead + k_psi_term;
  }

  if (hud_hit_digit > 0 && !res.has_near_obstacle && branch_bias == 0 && !fork_digit_capture_active_) {
    kappa_cmd = clamp_d(kappa_cmd, -config_.digit_max_kappa, config_.digit_max_kappa);
  }
  // Seamless roundabout Stage-1->Stage-2 swing-out once winning digit is under the bumper
  if ((phase_ == TopologyPhase::RB1_ACTIVE || phase_ == TopologyPhase::RB2_ACTIVE) &&
    fork_digit_capture_active_ && committed_branch_ != 0 && !res.has_near_obstacle)
  {
    if (fork_digit_d_m_ > 0.04) {
      kappa_cmd = clamp_d(kappa_cmd, -1.65, 1.65);
    } else if (fork_digit_d_m_ <= -0.04 && std::abs(kappa_cmd) < 0.90) {
      const double nom_rb_kappa = (committed_branch_ < 0) ? +1.25 : -1.25;
      kappa_cmd = 0.55 * kappa_cmd + 0.45 * nom_rb_kappa;
    }
  }
  if (phase_ == TopologyPhase::FORK_RIGHT_ENTER && committed_branch_ > 0 &&
    !fork_digit_capture_active_ && !res.has_near_obstacle &&
    phase_arc_m_ > 0.55 && edge_res.right_metric.empty() && !edge_res.left_metric.empty() &&
    kappa_cmd > -0.80)
  {
    kappa_cmd = std::min(kappa_cmd, -1.25);
  }
  if (phase_ == TopologyPhase::FORK_T_RIGHT_TURN && straight_free_len_m < 0.42 && kappa_cmd > -1.2) {
    kappa_cmd = std::min(kappa_cmd, config_.t_turn_min_right_kappa);
  }
  // Topology compass anti-reverse enforcement: hard-block true reverse headings even on clean wrong-way roads.
  const double compass_goal_err = goal_yaw_active ?
    wrap_angle_rad(goal_yaw - rel_yaw_rad_) : wrap_angle_rad(rel_yaw_rad_ - reverse_yaw);
  if (forbid_reverse_yaw) {
    const double rev_err = std::abs(wrap_angle_rad(rel_yaw_rad_ - reverse_yaw));
    const bool weak_or_lost_road =
      (!edge_res.valid) || (edge_res.centerline.size() < 6U) || (std::abs(kappa_cmd) < 0.55);
    if ((rev_err < 0.45) || (rev_err < 0.65 && weak_or_lost_road && !res.has_near_obstacle)) {
      if (compass_goal_err >= 0.0) {
        kappa_cmd = std::max(kappa_cmd, 0.90);
      } else {
        kappa_cmd = std::min(kappa_cmd, -0.90);
      }
    }
  }
  double kappa_star = clamp_d(kappa_cmd, -k_right, k_left);
  if (has_edge_kappa_) {
    const double base_rate = std::max(4.0, config_.edge_max_dk_rate);
    const bool s_curve_reversal = in_fork_s_curve && (kappa_star * prev_kappa_ < -0.15);
    double rate_mult = res.has_near_obstacle ? 1.4 : (s_curve_reversal ? 1.5 : 1.0);
    if (sharp_curve_agile &&
      (clean_k_near * clean_k_far < -0.35 || std::abs(clean_k_near - prev_kappa_) > 0.65 || res.has_near_obstacle))
    {
      rate_mult = std::max(rate_mult, 1.65);
    }
    const double max_dk = rate_mult * base_rate * dt;
    kappa_star = clamp_d(kappa_star, prev_kappa_ - max_dk, prev_kappa_ + max_dk);
  }
  has_edge_kappa_ = true;
  prev_kappa_ = kappa_star;

  const bool has_hard = edge_res.valid && (edge_res.centerline.size() >= 3U);
  BevArcCandidate chosen_snap{};
  chosen_snap.kappa = kappa_star;
  chosen_snap.kappa2 = kappa_star;
  chosen_snap.s_split_m = Ld;
  chosen_snap.progress_m = corridor_len_m;
  chosen_snap.safe_len_m = corridor_len_m;
  chosen_snap.min_wall_clr_m = 0.08;
  chosen_snap.min_obs_clr_m = res.has_near_obstacle ? 0.06 : 1.0;
  chosen_snap.hard_feasible = has_hard;

  res.candidates.clear();
  res.chosen_kappa = kappa_star;
  res.chosen_kappa2 = kappa_star;
  res.chosen_s_split_m = Ld;
  res.chosen_safe_len_m = std::max(0.0, corridor_len_m);
  res.min_wall_clearance_m = chosen_snap.min_wall_clr_m;
  res.min_obs_clearance_m = chosen_snap.min_obs_clr_m;
  res.has_feasible_arc = has_hard;
  res.feasible_arc_count = has_hard ? 1 : 0;
  res.digit_target_active = (hud_hit_digit > 0);
  res.target_digit = hud_hit_digit;
  res.chosen_candidate = chosen_snap;
  res.lookahead_m = Ld;
  res.lookahead_x_m = tx;
  res.lookahead_y_m = ty;
  res.kappa_pp = k_pp;
  res.kappa_lat = 0.0;
  res.kappa_curv_ff = k_psi_term + k_far_lead;
  res.kappa_digit_shift = hud_digit_shift_m;

  // Pre-collision short reverse-and-realign before bumper strikes an imminent obstacle
  if (try_pre_collision_obs_realign(
      pose, edge_res, dt, yellow_ahead, yellow_dist_valid, yellow_d_bumper_m,
      kappa_star, k_left, k_right, res))
  {
    return res;
  }

  // Anti-stall / lost-line escape (with topology compass steering toward goal_yaw!)
  const bool escape_compass_valid = forbid_reverse_yaw &&
    (goal_yaw_active || (phase_ != TopologyPhase::CRUISE_START));
  const bool near_blocking_obs =
    res.has_near_obstacle && (edge_res.nearest_obs_d_min_m < 0.30);
  const bool yellow_close_escape =
    yellow_ahead && (!yellow_dist_valid || yellow_d_bumper_m < 0.65);
  if (try_anti_stall_escape(
      pose, dt, yellow_close_escape, !has_hard, corridor_len_m, kappa_star, "edge_escape_rev", res,
      escape_compass_valid, compass_goal_err, near_blocking_obs))
  {
    return res;
  }

  // Speed Envelope: proactive centripetal curve slowdown using road_kappa + k_cmd
  double v_target = config_.cruise_speed_mps;
  if (config_.enable_clear_straight_boost &&
    clean_straight && !res.has_near_obstacle && !yellow_ahead &&
    !in_fork_or_t && corridor_len_m >= 0.72 &&
    std::abs(kappa_star) < 0.35 && std::abs(road_kappa) < 0.35)
  {
    v_target = config_.clear_straight_speed_mps;
  }

  const double k_speed = std::max({
    std::abs(kappa_star),
    std::abs(clean_k_near),
    std::abs(clean_k_far),
    0.65 * std::abs(kappa_init)});
  double eff_lat_accel = config_.max_lat_accel_mps2;
  if (config_.enable_sharp_curve_agile_steer) {
    const bool sharp_inflection_ahead =
      (clean_k_near * clean_k_far < -0.40) && (std::max(std::abs(clean_k_near), std::abs(clean_k_far)) >= 1.00);
    if (sharp_inflection_ahead) {
      eff_lat_accel = std::min(eff_lat_accel, 0.55 * config_.max_lat_accel_mps2);
    } else if (k_speed >= 1.75) {
      eff_lat_accel = std::min(eff_lat_accel, 0.72 * config_.max_lat_accel_mps2);
    }
  }
  const double v_curve = std::sqrt(eff_lat_accel / (k_speed + 0.15));
  v_target = std::min(v_target, v_curve);

  if (no_yellow_fork_scout_active) {
    v_target = std::min(v_target, 0.22);
  }

  const double k_rev = std::abs(kappa_star - kappa_init);
  if (k_rev > 1.5) {
    const double rev_frac = clamp_d((k_rev - 1.5) / 3.0, 0.0, 1.0);
    const double v_rev = config_.cruise_speed_mps - (config_.cruise_speed_mps - 0.22) * rev_frac;
    v_target = std::min(v_target, v_rev);
  }

  if (phase_ == TopologyPhase::FORK_T_RIGHT_TURN || phase_ == TopologyPhase::FORK_RIGHT_ENTER) {
    v_target = std::min(v_target, config_.corner_approach_speed_mps);
  }
  if (has_near_no_entry || has_near_cone) {
    double obs_v_cap = has_near_no_entry ?
      config_.no_entry_speed_mps : config_.obstacle_speed_mps;
    const bool straight_clear_pass =
      (std::abs(clean_k_near) < 0.45) &&
      (std::abs(kappa_star) < 0.65) &&
      (edge_res.nearest_obs_d_min_m > 0.14);
    if (straight_clear_pass) {
      obs_v_cap = std::max(obs_v_cap, config_.straight_obstacle_speed_mps);
    } else if (config_.enable_sharp_curve_agile_steer && has_near_cone && !has_near_no_entry &&
      (std::abs(clean_k_near) >= 0.85 || std::abs(clean_k_far) >= 0.85) &&
      edge_res.nearest_obs_d_min_m < 0.75)
    {
      obs_v_cap = std::min(obs_v_cap, std::max(config_.creep_speed_mps, 0.85 * config_.obstacle_speed_mps));
    }
    v_target = std::min(v_target, obs_v_cap);
  }
  if (!has_hard) {
    v_target = std::min(v_target, config_.creep_speed_mps);
  }

  const bool in_curve_phase =
    (phase_ == TopologyPhase::RB_UTURN) ||
    (phase_ == TopologyPhase::FORK_S_CURVE) ||
    (phase_ == TopologyPhase::FORK_LEFT_UTURN) ||
    (phase_ == TopologyPhase::RB1_ACTIVE) ||
    (phase_ == TopologyPhase::RB2_ACTIVE);
  if ((in_curve_phase || straight_free_len_m < 0.65) && straight_free_len_m < 0.78) {
    const double v_bend = clamp_d(
      config_.creep_speed_mps + (config_.cruise_speed_mps - config_.creep_speed_mps) *
        (straight_free_len_m / 0.78),
      config_.creep_speed_mps, config_.cruise_speed_mps);
    v_target = std::min(v_target, v_bend);
  }

  if (digit_slowdown_cap_mps_ < 1e8 && std::abs(road_kappa) < 0.85) {
    v_target = std::min(v_target, digit_slowdown_cap_mps_);
  }
  if (yellow_ahead && is_yellow_rearmed() && std::isfinite(yellow_speed_cap_mps)) {
    v_target = std::min(v_target, std::max(0.0, yellow_speed_cap_mps));
  }

  apply_speed_slew_and_ackermann_yaw(pose, dt, v_target, kappa_star, res);
  if (!is_holding_yellow_stop && !res.escape_active) {
    cmd_speed_arc_m_ += std::max(0.0, res.linear_speed_mps) * dt;
  }

  const char * mode_suffix = "cruise";
  if (!has_hard) {
    mode_suffix = "lost";
  } else if (phase_ == TopologyPhase::FORK_T_RIGHT_TURN) {
    mode_suffix = "T_right";
  } else if (has_near_no_entry) {
    mode_suffix = "avoid_ne";
  } else if (has_near_cone) {
    mode_suffix = "avoid_cone";
  } else if (fork_digit_capture_active_) {
    mode_suffix = "fork_dig";
  } else if (branch_bias < 0) {
    mode_suffix = "fork_L";
  } else if (branch_bias > 0) {
    mode_suffix = "fork_R";
  } else if (res.digit_target_active) {
    mode_suffix = "digit";
  }
  res.mode_tag = std::string("edge_") + mode_suffix;
  return res;
}

}  // namespace line_follower
