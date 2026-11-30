#include "line_follower/bev_dwa_planner.hpp"
#include "line_follower/edge_lane_tracker.hpp"
#include "line_follower/finals_types.hpp"
#include "line_follower/finish_guard.hpp"
#include "line_follower/ground_projector.hpp"
#include "line_follower/motion_controller.hpp"
#include "line_follower/track_state_machine.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(condition)                                                                 \
  do {                                                                                   \
    if (!(condition)) {                                                                  \
      throw std::runtime_error(                                                          \
        std::string(__func__) + ":" + std::to_string(__LINE__) + " failed: " #condition); \
    }                                                                                    \
  } while (false)

namespace
{

using line_follower::AdaptiveSpeedResult;
using line_follower::ClearPathInput;
using line_follower::CurveAssistState;
using line_follower::FinishGuard;
using line_follower::FinishGuardConfig;
using line_follower::GroundDetection;
using line_follower::GroundProjector;
using line_follower::GroundProjectorConfig;
using line_follower::LocalObstacle;
using line_follower::MotionCommand;
using line_follower::MotionController;
using line_follower::MotionControllerConfig;
using line_follower::MotionState;
using line_follower::RedDetectionSource;
using line_follower::SemanticObjectType;
using line_follower::TrackState;
using line_follower::TrackStateConfig;
using line_follower::fuse_red_obstacles_or;
using line_follower::TrackStateMachine;
using line_follower::VehiclePose2D;
using line_follower::YellowStopAdvice;

void test_ground_projector_pinhole_and_homography()
{
  GroundProjectorConfig cfg{};
  cfg.use_homography = false;
  cfg.cam_height_m = 0.11;
  cfg.cam_pitch_deg = 12.5;
  cfg.focal_px = 325.0;
  cfg.cx = 320.0;
  cfg.cy = 240.0;
  cfg.front_overhang_m = 0.06;
  GroundProjector proj(cfg);

  CHECK(!proj.using_homography());
  const double horizon = proj.pinhole_horizon_v();
  CHECK(horizon > 150.0 && horizon < 185.0);

  // Above horizon fails
  double d_bad = 0.0, y_bad = 0.0;
  CHECK(!proj.pixel_to_ground(320.0, horizon - 5.0, d_bad, y_bad));

  // Center column near bottom projects forward with y=0
  double d_near = 0.0, y_near = 0.0;
  double d_far = 0.0, y_far = 0.0;
  CHECK(proj.pixel_to_ground(320.0, 440.0, d_near, y_near));
  CHECK(proj.pixel_to_ground(320.0, 280.0, d_far, y_far));
  CHECK(std::abs(y_near) < 1e-6);
  CHECK(d_far > d_near && d_near > 0.0);

  // ROS REP-103 convention: u < cx (left in image) -> +y_lat_m (LEFT)
  double d_l = 0.0, y_l = 0.0, d_r = 0.0, y_r = 0.0;
  CHECK(proj.pixel_to_ground(220.0, 360.0, d_l, y_l));
  CHECK(proj.pixel_to_ground(420.0, 360.0, d_r, y_r));
  CHECK(y_l > 0.05 && y_r < -0.05 && std::abs(y_l + y_r) < 1e-6);

  // Exact round-trip pixel -> ground -> pixel
  double u_rt = 0.0, v_rt = 0.0;
  CHECK(proj.ground_to_pixel(d_l, y_l, u_rt, v_rt));
  CHECK(std::abs(u_rt - 220.0) < 1e-4 && std::abs(v_rt - 360.0) < 1e-4);

  // Lane width in pixels increases monotonically toward bottom of image
  const double w_far = proj.lane_width_px_at_row(280.0, 0.43);
  const double w_near = proj.lane_width_px_at_row(420.0, 0.43);
  CHECK(w_far > 20.0 && w_near > w_far);

  // Homography mode: simple scaling/translation matrix + singular fallback
  const std::vector<double> h_valid{
    0.0, -0.002, 1.0,
    -0.001, 0.0, 0.32,
    0.0, 0.0, 1.0};
  CHECK(proj.set_homography_from_vector(h_valid, true));
  CHECK(proj.using_homography() && proj.homography_valid());
  double dh = 0.0, yh = 0.0;
  CHECK(proj.pixel_to_ground(220.0, 300.0, dh, yh));
  CHECK(std::abs(dh - 0.40) < 1e-6 && std::abs(yh - 0.10) < 1e-6);
  CHECK(proj.ground_to_pixel(dh, yh, u_rt, v_rt));
  CHECK(std::abs(u_rt - 220.0) < 1e-5 && std::abs(v_rt - 300.0) < 1e-5);

  // Atomic rejection of singular homography preserves prior valid state
  const std::vector<double> h_singular{1, 0, 0, 2, 0, 0, 0, 0, 0};
  CHECK(!proj.set_homography_from_vector(h_singular, true));
  CHECK(proj.using_homography());

  // Fresh projector with singular homography in config falls back cleanly to pinhole
  GroundProjectorConfig bad_cfg = cfg;
  bad_cfg.use_homography = true;
  bad_cfg.homography_matrix = {1, 0, 0, 2, 0, 0, 0, 0, 0};
  GroundProjector fallback_proj(bad_cfg);
  CHECK(!fallback_proj.using_homography());
  CHECK(fallback_proj.pixel_to_ground(320.0, 440.0, d_near, y_near));
  CHECK(d_near > 0.0);
}

void test_finish_guard_random_yellow_rejection_and_two_stage_stop()
{
  FinishGuardConfig cfg{};
  cfg.odom_scale_factor = 1.05;
  cfg.finish_min_dist_m = 8.5;
  cfg.finish_force_dist_m = 11.5;
  cfg.pre_brake_dist_m = 0.70;
  cfg.creep_speed_mps = 0.24;
  cfg.brake_decel_mps2 = 1.8;
  cfg.control_latency_s = 0.10;
  cfg.bumper_margin_m = 0.08;
  cfg.rearm_travel_dist_m = 0.35;
  FinishGuard guard(cfg);

  // At s = 4.2m (4.0 * 1.05): random straight yellow line MUST NOT trigger finish even if dead_end=true
  guard.update_motion(4.0, 0.5);
  CHECK(!guard.is_finish_armed());
  CHECK(!guard.evaluate_is_finish(true));

  // Two-stage yellow stop law at v = 0.24 m/s:
  // stop_trigger_dist = 0.24^2/(2*1.8) + 0.24*0.10 + 0.08 = 0.016 + 0.024 + 0.08 = 0.120m
  const YellowStopAdvice far_adv = guard.evaluate_yellow_stop(true, true, 0.90, 0.50, false);
  CHECK(!far_adv.pre_brake && !far_adv.trigger_stop);

  const YellowStopAdvice pre_adv = guard.evaluate_yellow_stop(true, true, 0.55, 0.50, false);
  CHECK(pre_adv.pre_brake && !pre_adv.trigger_stop);
  CHECK(std::abs(pre_adv.speed_cap_mps - 0.24) < 1e-6);

  const YellowStopAdvice stop_adv = guard.evaluate_yellow_stop(true, true, 0.11, 0.24, false);
  CHECK(stop_adv.pre_brake && stop_adv.trigger_stop && !stop_adv.is_finish_line);
  CHECK(std::abs(stop_adv.speed_cap_mps) < 1e-9);

  // Rearm travel guard prevents double-triggering AND prevents 0.0 m/s resume deadlock
  // while still sitting right in front of the yellow line just stopped for!
  guard.mark_yellow_stop_triggered();
  CHECK(!guard.is_yellow_rearmed());
  const YellowStopAdvice resume_adv = guard.evaluate_yellow_stop(true, true, 0.08, 0.0, false);
  CHECK(!resume_adv.pre_brake && !resume_adv.trigger_stop && resume_adv.speed_cap_mps > 1.0);
  guard.update_motion(0.20, 0.0);  // 0.21m < 0.35m
  CHECK(!guard.is_yellow_rearmed());
  const YellowStopAdvice crossing_adv = guard.evaluate_yellow_stop(true, true, 0.05, 0.30, false);
  CHECK(!crossing_adv.pre_brake && !crossing_adv.trigger_stop && crossing_adv.speed_cap_mps > 1.0);
  guard.update_motion(0.20, 0.0);  // 0.42m >= 0.35m
  CHECK(guard.is_yellow_rearmed());
  const YellowStopAdvice next_adv = guard.evaluate_yellow_stop(true, true, 0.55, 0.45, false);
  CHECK(next_adv.pre_brake && !next_adv.trigger_stop);

  // Drive past finish_min_dist_m (4.2 + 0.42 + 4.5*1.05 = 9.345m >= 8.5m)
  guard.update_motion(4.5, 2.0);
  CHECK(guard.is_finish_armed());
  CHECK(!guard.evaluate_is_finish(false));  // still < 11.5m without dead-end cue
  CHECK(guard.evaluate_is_finish(true));    // dead-end cue confirms real END line!
}

void test_track_state_machine_odom_freshness_and_finals_mode()
{
  TrackStateConfig cfg{};
  cfg.yellow_stop_duration = 1.0;
  cfg.yellow_stop_min_time = 0.30;
  cfg.odom_still_threshold = 0.02;
  cfg.odom_still_hold = 0.25;
  cfg.odom_max_age_sec = 0.20;
  cfg.yellow_require_odom_still = true;
  cfg.yellow_max_hold_sec = 3.0;
  cfg.yellow_clear_frames_required = 2;

  TrackStateMachine sm(cfg);
  sm.reset(10.0);

  // Trigger yellow stop at t=11.0 (NOT finish)
  auto ev = sm.step(true, true, 11.0, false);
  CHECK(ev.yellow_stop_begin && ev.yellow_temp_stop && ev.yellow_hold_stop);

  // Car is STILL MOVING (v=0.12) at t=12.2 (> legacy 1.0s duration): MUST NOT release in finals mode!
  sm.update_odom(0.12, 12.15);
  ev = sm.step(true, true, 12.20, false);
  CHECK(ev.odom_fresh && !ev.odom_still_ok && !ev.can_release && ev.yellow_hold_stop);

  // Car stops at t=12.30, then odom goes STALE at t=12.70 (age 0.40 > 0.20): MUST NOT count as still!
  sm.update_odom(0.005, 12.30);
  ev = sm.step(true, true, 12.70, false);
  CHECK(!ev.odom_fresh && !ev.odom_still_ok && !ev.can_release && ev.yellow_hold_stop);

  // Fresh odom confirms stillness at t=12.75 (held since 12.30 -> 0.45s >= 0.25s) -> releases!
  sm.update_odom(0.005, 12.72);
  ev = sm.step(false, true, 12.75, false);
  CHECK(ev.odom_fresh && ev.odom_still_ok && ev.can_release && ev.yellow_stop_end);

  // Clear latch and trigger 5 more random intermediate yellow lines (count=6) -> never permanent_stop!
  double t = 13.0;
  for (int k = 0; k < 5; ++k) {
    sm.step(false, true, t);
    sm.step(false, true, t + 0.05);
    ev = sm.step(true, true, t + 0.10, false);
    CHECK(!ev.yellow_final_stop && !sm.state().permanent_stop);
    sm.update_odom(0.001, t + 0.15);
    sm.update_odom(0.001, t + 0.50);
    ev = sm.step(false, true, t + 0.55, false);
    CHECK(ev.yellow_stop_end);
    t += 1.0;
  }

  // Final yellow line with external_is_finish=true -> permanent_stop!
  sm.step(false, true, t);
  sm.step(false, true, t + 0.05);
  ev = sm.step(true, true, t + 0.10, true);
  CHECK(ev.yellow_final_stop && sm.state().permanent_stop && ev.yellow_hold_stop);
}

void test_motion_controller_corridor_and_safe_lost()
{
  MotionControllerConfig cfg{};
  cfg.target_speed = 0.55;
  cfg.max_speed = 0.70;
  cfg.min_speed = 0.0;
  cfg.max_yaw_rate = 1.5;
  cfg.corridor_kp_y = 4.0;
  cfg.corridor_heading_gain = 0.8;
  cfg.line_lost_forward_speed = 0.30;
  cfg.line_lost_full_stop_time = 1.20;
  cfg.lost_line_safe_mode = true;
  cfg.lost_line_safe_speed = 0.12;
  cfg.lost_line_safe_stop_time = 0.35;

  MotionController ctrl(cfg);
  CurveAssistState curve{};
  MotionState motion{};

  // +y target (left) -> +yaw_rate (CCW / left), speed capped cleanly by speed_cap_mps
  ctrl.set_config(cfg);
  const MotionCommand cmd_l = ctrl.compute_corridor_command(
    +0.08, 0.0, 0.0, 0.30, 1.0, 0.25, curve, motion);
  CHECK(cmd_l.yaw_rate > 0.25);
  CHECK(std::abs(cmd_l.linear_speed - 0.25) < 1e-6);

  // Without event cap, curve speed scales purely with target_speed * (1 - damping * slow_factor)
  cfg.speed_gain_damping = 0.40;
  ctrl.set_config(cfg);
  const MotionCommand cmd_curve = ctrl.compute_corridor_command(
    0.0, 0.0, 0.0, 0.50, 1.0, 1.0, curve, motion);
  CHECK(cmd_curve.linear_speed > 0.25 && cmd_curve.linear_speed < cfg.target_speed);

  // Safe lost-line mode clamps blind speed to <= 0.12 and stops at > 0.35s
  MotionController::record_motion(false, cmd_l.linear_speed, cmd_l.yaw_rate, motion);
  const MotionCommand lost_early = ctrl.compute_lost_line_command(0.10, motion);
  CHECK(lost_early.linear_speed <= 0.12 + 1e-6);
  const MotionCommand lost_stop = ctrl.compute_lost_line_command(0.40, motion);
  CHECK(std::abs(lost_stop.linear_speed) < 1e-9);
}

void test_motion_controller_edge_heading_guard_and_curve_preservation()
{
  MotionControllerConfig cfg{};
  cfg.target_speed = 0.42;
  cfg.max_speed = 0.80;
  cfg.min_speed = 0.0;
  cfg.max_yaw_rate = 2.0;
  cfg.speed_gain_damping = 0.55;
  cfg.corridor_kp_y = 3.8;
  cfg.corridor_heading_gain = 0.85;
  MotionController ctrl(cfg);
  MotionState motion{};

  // 1. Exact roundabout crash frame #141: car hugging right border (near=-0.90, far=-0.18 -> hdg=+0.72),
  //    corridor wants LEFT recovery (y_ref=+0.082). Guard MUST suppress edge-pushing hdg and steer LEFT!
  {
    CurveAssistState c{};
    c.near_valid = true;
    c.far_valid = true;
    c.near_error = -0.90;
    c.far_error = -0.18;
    c.reverse_curve_active = false;
    const MotionCommand cmd = ctrl.compute_corridor_command(
      +0.082, 0.0, +0.72, 0.72, 0.90, 0.22, c, motion);
    CHECK(cmd.yaw_rate > 0.25);  // Previously -0.32 (drove off right edge!)
  }

  // 2. Exact crash onset frame #136: car near right edge (near=-0.53) while far just crosses right (+0.04),
  //    corridor wants gentle LEFT recovery (y_ref=+0.019). Guard MUST NOT flip recovery into diving right!
  {
    CurveAssistState c{};
    c.near_valid = true;
    c.far_valid = true;
    c.near_error = -0.53;
    c.far_error = +0.04;
    c.reverse_curve_active = false;
    const MotionCommand cmd = ctrl.compute_corridor_command(
      +0.019, 0.0, +0.57, 0.57, 0.92, 0.22, c, motion);
    CHECK(cmd.yaw_rate > 0.0);  // Previously -0.38!
  }

  // 3. Mirror case: car hugging LEFT border (near=+0.80, far=+0.15, hdg=-0.65), corridor wants RIGHT (-0.08)
  {
    CurveAssistState c{};
    c.near_valid = true;
    c.far_valid = true;
    c.near_error = +0.80;
    c.far_error = +0.15;
    c.reverse_curve_active = false;
    const MotionCommand cmd = ctrl.compute_corridor_command(
      -0.080, 0.0, -0.65, 0.65, 0.90, 0.22, c, motion);
    CHECK(cmd.yaw_rate < -0.25);
  }

  // 4. Anti-regression: normal centered sharp right curve (#69: near=0.0, far=+0.60, hdg=+0.60, y_ref=-0.152)
  //    MUST keep full aggressive right steering (~ -1.09 rad/s)!
  {
    CurveAssistState c{};
    c.near_valid = true;
    c.far_valid = true;
    c.near_error = 0.0;
    c.far_error = +0.60;
    c.reverse_curve_active = false;
    const MotionCommand cmd = ctrl.compute_corridor_command(
      -0.152, 0.0, +0.60, 0.60, 0.63, 0.42, c, motion);
    CHECK(cmd.yaw_rate < -1.05);
  }

  // 5. Anti-regression: active right dodge around left obstacle (#125: near=-0.28, far=-0.23, y_ref=-0.097)
  //    corridor actively asks to go RIGHT -> guard MUST NOT fight obstacle dodge!
  {
    CurveAssistState c{};
    c.near_valid = true;
    c.far_valid = true;
    c.near_error = -0.28;
    c.far_error = -0.23;
    c.reverse_curve_active = false;
    const MotionCommand cmd = ctrl.compute_corridor_command(
      -0.097, 0.0, +0.05, 0.05, 0.97, 0.22, c, motion);
    CHECK(cmd.yaw_rate < -0.40);
  }

  // 6. Fork Y-merge wide junction (#153: w=0.89, near=-0.26, far=0.0, decaying right hdg=+0.35, y_ref=+0.056)
  //    MUST preserve right-turn exit continuity (yaw < 0) instead of reversing left into outer branch!
  {
    CurveAssistState c{};
    c.near_valid = true;
    c.far_valid = true;
    c.near_error = -0.26;
    c.far_error = 0.0;
    c.last_lane_width_ratio = 0.89;
    c.reverse_curve_active = false;
    const MotionCommand cmd = ctrl.compute_corridor_command(
      +0.056, 0.0, +0.35, 0.35, 0.66, 0.44, c, motion);
    CHECK(cmd.yaw_rate < -0.05);
  }
}

void test_fork_signed_odom_guard()
{
  // TrackStateMachine preserves signed odom_linear_x for reverse-brake zero-crossing guard
  TrackStateConfig tcfg{};
  tcfg.odom_still_threshold = 0.02;
  TrackStateMachine sm(tcfg);
  sm.update_odom(-0.15, 1.0);
  CHECK(sm.state().odom_linear_x < -0.14);
  CHECK(std::abs(sm.state().odom_speed - 0.15) < 1e-9);
  CHECK(!sm.state().odom_still_valid);
  sm.update_odom(+0.005, 1.1);
  CHECK(std::abs(sm.state().odom_linear_x - 0.005) < 1e-9);
  CHECK(sm.state().odom_still_valid);
}

void test_red_obstacle_or_fusion_and_attribution()
{
  GroundDetection y_cone{};
  y_cone.type = SemanticObjectType::RED_CONE;
  y_cone.confidence = 0.88;
  y_cone.d_bumper_m = 0.70;
  y_cone.y_lat_m = 0.08;

  GroundDetection c_near{};
  c_near.type = SemanticObjectType::RED_NO_ENTRY;  // CV misclassified cone as no_entry
  c_near.confidence = 0.60;
  c_near.d_bumper_m = 0.74;
  c_near.y_lat_m = 0.06;

  GroundDetection c_extra{};
  c_extra.type = SemanticObjectType::RED_NO_ENTRY;
  c_extra.confidence = 0.60;
  c_extra.d_bumper_m = 0.55;
  c_extra.y_lat_m = -0.10;

  // Case 1: YOLO only (ideal when CV fails under glare)
  {
    const auto r = fuse_red_obstacles_or({y_cone}, {});
    CHECK(r.overall_source == RedDetectionSource::YOLO_ONLY);
    CHECK(r.fused_red_detections.size() == 1);
    CHECK(r.yolo_only_count == 1 && r.matched_both_count == 0 && r.cv_only_count == 0);
    CHECK(r.fused_sources[0] == RedDetectionSource::YOLO_ONLY);
  }

  // Case 2: CV only (pre-YOLO fallback or YOLO miss)
  {
    const auto r = fuse_red_obstacles_or({}, {c_extra});
    CHECK(r.overall_source == RedDetectionSource::CV_ONLY);
    CHECK(r.fused_red_detections.size() == 1);
    CHECK(r.cv_only_count == 1 && r.yolo_only_count == 0 && r.matched_both_count == 0);
    CHECK(r.fused_sources[0] == RedDetectionSource::CV_ONLY);
    CHECK(std::abs(r.nearest_d_bumper_m - 0.55) < 1e-6);
  }

  // Case 3: Both see same obstacle + CV sees an extra missed obstacle -> OR union, YOLO wins matched class
  {
    const auto r = fuse_red_obstacles_or({y_cone}, {c_near, c_extra}, 0.24);
    CHECK(r.overall_source == RedDetectionSource::BOTH);
    CHECK(r.fused_red_detections.size() == 2);
    CHECK(r.matched_both_count == 1 && r.cv_only_count == 1 && r.yolo_only_count == 0);
    // Matched obstacle preserves YOLO's RED_CONE type & confidence
    CHECK(r.fused_red_detections[0].type == SemanticObjectType::RED_CONE);
    CHECK(r.fused_sources[0] == RedDetectionSource::BOTH);
    // Unmatched CV obstacle is injected as CV_ONLY and is the nearest one (0.55m)
    CHECK(r.fused_red_detections[1].type == SemanticObjectType::RED_NO_ENTRY);
    CHECK(r.fused_sources[1] == RedDetectionSource::CV_ONLY);
    CHECK(std::abs(r.nearest_d_bumper_m - 0.55) < 1e-6);
  }

  // Case 4: Neither sees red
  {
    const auto r = fuse_red_obstacles_or({}, {});
    CHECK(r.overall_source == RedDetectionSource::NONE);
    CHECK(r.fused_red_detections.empty());
  }
}

void test_tier1_finish_guard_ramp_voltage_and_adaptation()
{
  FinishGuardConfig cfg{};
  cfg.pre_brake_dist_m = 0.70;
  cfg.creep_speed_mps = 0.24;
  cfg.yellow_final_ramp_dist_m = 0.35;
  cfg.yellow_final_creep_speed_mps = 0.18;
  cfg.brake_decel_mps2 = 1.8;
  cfg.control_latency_s = 0.10;
  cfg.bumper_margin_m = 0.08;
  cfg.voltage_decel_slope = 0.25;
  cfg.voltage_timeout_sec = 3.0;
  cfg.enable_brake_adaptation = true;
  cfg.brake_adapt_ema_alpha = 0.35;
  cfg.friction_scale_min = 0.65;
  cfg.friction_scale_max = 1.25;
  FinishGuard guard(cfg);

  // 1. Near-line ramp pre-deceleration: 0.24 down to 0.18 inside 0.35m
  const YellowStopAdvice adv_outer = guard.evaluate_yellow_stop(true, true, 0.50, 0.24, false, 1.0);
  const YellowStopAdvice adv_ramp1 = guard.evaluate_yellow_stop(true, true, 0.28, 0.24, false, 1.0);
  const YellowStopAdvice adv_ramp2 = guard.evaluate_yellow_stop(true, true, 0.18, 0.20, false, 1.0);
  CHECK(adv_outer.pre_brake && !adv_outer.trigger_stop);
  CHECK(std::abs(adv_outer.speed_cap_mps - 0.24) < 1e-6);
  CHECK(adv_ramp1.pre_brake && !adv_ramp1.trigger_stop);
  CHECK(adv_ramp1.speed_cap_mps < 0.24 && adv_ramp1.speed_cap_mps > 0.18);
  CHECK(adv_ramp2.pre_brake && !adv_ramp2.trigger_stop);
  CHECK(adv_ramp2.speed_cap_mps < adv_ramp1.speed_cap_mps && adv_ramp2.speed_cap_mps >= 0.18);

  // 2. Battery voltage feedforward + [9.0, 15.0]V rejection + 3.0s timeout fallback to 12.0V
  guard.update_battery_voltage(5.0, 2.0);   // invalid low -> ignored
  guard.update_battery_voltage(18.5, 2.1);  // invalid high -> ignored
  CHECK(!guard.battery_voltage_valid());
  CHECK(std::abs(guard.effective_brake_decel_mps2(2.2) - 1.8) < 1e-6);

  guard.update_battery_voltage(10.8, 10.0);  // -1.2V -> 1.8 - 0.3 = 1.5 m/s^2
  CHECK(guard.battery_voltage_valid());
  CHECK(std::abs(guard.effective_brake_decel_mps2(10.5) - 1.5) < 1e-6);
  const double d_low_v = guard.compute_stop_trigger_dist(0.30, 10.5);

  guard.update_battery_voltage(12.8, 11.0);  // +0.8V -> 1.8 + 0.2 = 2.0 m/s^2
  CHECK(std::abs(guard.effective_brake_decel_mps2(11.5) - 2.0) < 1e-6);
  const double d_high_v = guard.compute_stop_trigger_dist(0.30, 11.5);
  CHECK(d_low_v > d_high_v + 0.005);  // lower battery -> earlier stop trigger!

  // Timeout (> 3.0s since t=11.0 -> at t=14.5 falls back to 12.0V -> 1.8 m/s^2)
  CHECK(std::abs(guard.active_battery_voltage(14.5) - 12.0) < 1e-6);
  CHECK(std::abs(guard.effective_brake_decel_mps2(14.5) - 1.8) < 1e-6);

  // 3. 1-param clamped friction EMA adaptation (never diverges)
  CHECK(!guard.update_measured_yellow_stop(0.08, 0.02, 15.0));   // v_entry < 0.12 rejected
  CHECK(!guard.update_measured_yellow_stop(0.24, 0.002, 15.0));  // stop_travel <= 0.005 rejected
  CHECK(std::abs(guard.friction_scale() - 1.0) < 1e-9);

  // Slippery floor (measured decel ~ 0.45 m/s^2) -> converges smoothly & clamps at 0.65
  for (int i = 0; i < 40; ++i) {
    CHECK(guard.update_measured_yellow_stop(0.24, 0.064, 15.0 + i));
    CHECK(guard.friction_scale() >= 0.65 - 1e-9 && guard.friction_scale() <= 1.25 + 1e-9);
  }
  CHECK(std::abs(guard.friction_scale() - 0.65) < 1e-4);
  CHECK(guard.effective_brake_decel_mps2(60.0) < 1.20);

  // Ultra-grippy floor (measured decel ~ 5.0 m/s^2) -> converges smoothly & clamps at 1.25
  for (int i = 0; i < 40; ++i) {
    CHECK(guard.update_measured_yellow_stop(0.30, 0.009, 65.0 + i));
    CHECK(guard.friction_scale() >= 0.65 - 1e-9 && guard.friction_scale() <= 1.25 + 1e-9);
  }
  CHECK(std::abs(guard.friction_scale() - 1.25) < 1e-4);
  CHECK(std::abs(guard.effective_brake_decel_mps2(120.0) - 2.25) < 1e-3);

  // Disabling adaptation locks effective decel back to nominal
  cfg.enable_brake_adaptation = false;
  guard.set_config(cfg);
  CHECK(!guard.update_measured_yellow_stop(0.24, 0.05, 130.0));
  CHECK(std::abs(guard.effective_brake_decel_mps2(130.0) - 1.8) < 1e-6);
}

void test_b7_reverse_motion_never_adds_arc_length()
{
  FinishGuardConfig cfg{};
  cfg.odom_scale_factor = 1.0;
  cfg.finish_min_dist_m = 8.5;
  FinishGuard guard(cfg);

  guard.update_motion(2.5, 0.2);
  CHECK(std::abs(guard.total_arc_m() - 2.5) < 1e-9);

  guard.mark_yellow_stop_triggered();
  CHECK(std::abs(guard.dist_since_last_yellow_m()) < 1e-9);

  // Reverse braking / pushback (ds_fwd_m < 0) MUST NOT accumulate forward mileage or rearm!
  guard.update_motion(-0.40, 0.01);
  guard.update_motion(-0.10, 0.01);
  CHECK(std::abs(guard.total_arc_m() - 2.5) < 1e-9);
  CHECK(std::abs(guard.dist_since_last_yellow_m()) < 1e-9);
  CHECK(!guard.is_yellow_rearmed());
}

void test_dual_layer_brake_and_safe_speed_ceiling()
{
  FinishGuardConfig cfg{};
  cfg.pre_brake_dist_m = 0.70;
  cfg.creep_speed_mps = 0.55;
  cfg.yellow_final_ramp_dist_m = 0.35;
  cfg.yellow_final_creep_speed_mps = 0.14;
  cfg.brake_decel_mps2 = 1.8;
  cfg.control_latency_s = 0.10;
  cfg.bumper_margin_m = 0.08;
  cfg.voltage_decel_slope = 0.25;
  cfg.enable_brake_adaptation = true;
  cfg.enable_sqrt_brake_envelope = true;
  cfg.enable_closed_loop_brake = true;
  cfg.brake_damping_gain = 0.85;
  cfg.brake_zero_cutoff_mps = 0.025;
  FinishGuard guard(cfg);

  // 1. Sqrt brake envelope: drops smoothly below creep_speed_mps as d -> stop_trigger_dist,
  //    and tightens when effective decel drops via lower battery voltage!
  guard.update_battery_voltage(12.0, 1.0);
  const double d_trig_nom = guard.compute_stop_trigger_dist(0.50, 1.0);
  const double d_test = d_trig_nom + 0.06;  // inside pre-brake zone -> smoothly below creep_speed_mps
  const YellowStopAdvice adv_sqrt = guard.evaluate_yellow_stop(true, true, d_test, 0.50, false, 1.0);
  CHECK(adv_sqrt.pre_brake && !adv_sqrt.trigger_stop);
  CHECK(adv_sqrt.speed_cap_mps >= cfg.yellow_final_creep_speed_mps - 1e-9);
  CHECK(adv_sqrt.speed_cap_mps < cfg.creep_speed_mps);

  // Low battery voltage lowers a_eff -> lowers speed cap at the same physical bumper distance
  guard.update_battery_voltage(10.0, 1.2);  // a_eff = 1.8 - 0.5 = 1.3
  const YellowStopAdvice adv_low_v = guard.evaluate_yellow_stop(
    true, true, d_test, 0.50, false, 1.2);
  CHECK(adv_low_v.speed_cap_mps < adv_sqrt.speed_cap_mps);

  // Legacy fallback when enable_sqrt_brake_envelope = false vs exact sqrt envelope at fixed d_rem
  FinishGuardConfig cfg_lin = cfg;
  cfg_lin.yellow_final_ramp_dist_m = 0.0;  // pure flat creep vs sqrt envelope
  cfg_lin.enable_sqrt_brake_envelope = false;
  FinishGuard guard_lin(cfg_lin);
  const double d_lin = guard_lin.compute_stop_trigger_dist(0.50, 1.0) + 0.04;
  const YellowStopAdvice adv_lin = guard_lin.evaluate_yellow_stop(true, true, d_lin, 0.50, false, 1.0);
  CHECK(std::abs(adv_lin.speed_cap_mps - cfg_lin.creep_speed_mps) < 1e-6);

  cfg_lin.enable_sqrt_brake_envelope = true;
  guard_lin.set_config(cfg_lin);
  const YellowStopAdvice adv_sqrt_pure =
    guard_lin.evaluate_yellow_stop(true, true, d_lin, 0.50, false, 1.0);
  const double expected_v_env = std::sqrt(2.0 * 1.8 * 0.04);
  CHECK(std::abs(adv_sqrt_pure.speed_cap_mps - expected_v_env) < 1e-6);

  // Pure sqrt envelope at fixed remaining distance strictly lowers with lower battery voltage
  guard_lin.update_battery_voltage(10.0, 1.2);  // a_eff = 1.3
  const double d_lin_low = guard_lin.compute_stop_trigger_dist(0.50, 1.2) + 0.04;
  const YellowStopAdvice adv_sqrt_low =
    guard_lin.evaluate_yellow_stop(true, true, d_lin_low, 0.50, false, 1.2);
  const double expected_v_env_low = std::sqrt(2.0 * 1.3 * 0.04);
  CHECK(std::abs(adv_sqrt_low.speed_cap_mps - expected_v_env_low) < 1e-6);
  CHECK(adv_sqrt_low.speed_cap_mps < adv_sqrt_pure.speed_cap_mps);

  // 2. Closed-loop proportional damping brake & zero-reverse cutoff
  const double b_high = guard.compute_closed_loop_brake_cmd(0.40, 0.05, 0.25, 0.35);
  CHECK(std::abs(b_high - (-0.25)) < 1e-9);  // 0.85 * 0.40 = 0.34 -> clamped to -0.25
  const double b_mid = guard.compute_closed_loop_brake_cmd(0.20, 0.10, 0.25, 0.35);
  CHECK(std::abs(b_mid - (-0.17)) < 1e-9);   // -0.85 * 0.20 = -0.17
  const double b_cut = guard.compute_closed_loop_brake_cmd(0.025, 0.12, 0.25, 0.35);
  CHECK(std::abs(b_cut) < 1e-12);            // snaps cleanly to 0.0 at <= cutoff
  const double b_neg = guard.compute_closed_loop_brake_cmd(-0.01, 0.12, 0.25, 0.35);
  CHECK(std::abs(b_neg) < 1e-12);            // never commands reverse when already <= 0
  const double b_to = guard.compute_closed_loop_brake_cmd(0.20, 0.35, 0.25, 0.35);
  CHECK(std::abs(b_to) < 1e-12);             // timeout cuts off cleanly

  // 3. Exact kinematic safe speed ceiling: v^2/(2*a_eff) + v*t_lat == max(0, d - margin) + v_end^2/(2*a_eff)
  guard.update_battery_voltage(12.0, 2.0);
  const double a_eff = guard.effective_brake_decel_mps2(2.0);
  const double preview = 0.95;
  const double v_end = 0.22;
  const double v_safe = guard.compute_safe_speed_ceiling(preview, v_end, 2.0);
  CHECK(v_safe >= v_end);
  const double lhs = (v_safe * v_safe) / (2.0 * a_eff) + v_safe * cfg.control_latency_s;
  const double rhs = std::max(0.0, preview - cfg.bumper_margin_m) + (v_end * v_end) / (2.0 * a_eff);
  CHECK(std::abs(lhs - rhs) < 1e-9);

  // Shorter preview or lower friction strictly lowers v_safe
  const double v_safe_short = guard.compute_safe_speed_ceiling(0.30, 0.0, 2.0);
  const double v_safe_long = guard.compute_safe_speed_ceiling(0.95, 0.0, 2.0);
  CHECK(v_safe_short > 0.0 && v_safe_short < v_safe_long);

  // When preview <= margin and v_end > 0, still satisfies v_safe >= v_end
  CHECK(std::abs(guard.compute_safe_speed_ceiling(0.05, 0.20, 2.0) - 0.20) < 1e-9);
  CHECK(std::abs(guard.compute_safe_speed_ceiling(0.05, 0.0, 2.0)) < 1e-9);
}

void test_clear_path_adaptive_speed_and_asymmetric_slew()
{
  MotionControllerConfig cfg{};
  cfg.target_speed = 0.44;
  cfg.max_speed = 0.85;
  cfg.min_speed = 0.0;
  cfg.max_yaw_rate = 1.6;
  cfg.speed_gain_damping = 0.45;
  cfg.low_confidence_threshold = 0.55;
  cfg.low_confidence_speed = 0.24;
  cfg.enable_clear_path_speed = true;
  cfg.clear_straight_speed = 0.62;
  cfg.clear_preview_dist_m = 0.95;
  cfg.max_accel_mps2 = 0.90;
  cfg.max_decel_mps2 = 2.20;
  cfg.active_decel_kp = 0.45;

  MotionController ctrl(cfg);
  CurveAssistState curve{};
  curve.near_valid = true;
  curve.far_valid = true;
  curve.last_lane_width_ratio = 0.58;
  MotionState motion{};

  // 1. Clean centered straight -> clear_path_score == 1.0, smoothly ramps from 0.44 -> 0.62
  ClearPathInput cp{};
  cp.confidence = 0.95;
  cp.curvature_proxy = 0.02;
  cp.heading_proxy = 0.01;
  cp.lateral_err_m = 0.01;
  cp.lane_width_ratio = 0.58;
  cp.v_safe_cap_mps = 1.50;
  cp.odom_linear_x = 0.44;
  cp.odom_valid = true;
  CHECK(std::abs(ctrl.compute_clear_path_score(cp) - 1.0) < 1e-9);

  // First frame starts anchored at base cruise speed (0.44), then ramps at 0.90 m/s^2
  const AdaptiveSpeedResult r0 = ctrl.step_adaptive_corridor_command(
    0.0, 0.0, 0.01, 0.02, 0.95, 0.85, curve, motion, cp, 0.0);
  CHECK(std::abs(r0.clear_path_score - 1.0) < 1e-9);
  CHECK(r0.command.linear_speed <= 0.45);

  double last_v = r0.command.linear_speed;
  for (int i = 1; i <= 10; ++i) {
    cp.odom_linear_x = last_v;
    const AdaptiveSpeedResult ri = ctrl.step_adaptive_corridor_command(
      0.0, 0.0, 0.01, 0.02, 0.95, 0.85, curve, motion, cp, i * 0.05);
    CHECK(ri.command.linear_speed >= last_v - 1e-9);
    CHECK(ri.command.linear_speed <= last_v + cfg.max_accel_mps2 * 0.05 + 1e-6);
    last_v = ri.command.linear_speed;
  }
  CHECK(last_v > 0.58 && last_v <= 0.62 + 1e-6);

  // 2. Immediate drop to clear_path_score == 0.0 on obstacle, no-entry, yellow, or sharp curve,
  //    plus asymmetric fast decel (2.20 m/s^2) and non-negative active decel!
  ClearPathInput cp_obs = cp;
  cp_obs.has_active_obstacle = true;
  cp_obs.odom_linear_x = 0.62;
  CHECK(std::abs(ctrl.compute_clear_path_score(cp_obs)) < 1e-9);

  const AdaptiveSpeedResult r_obs = ctrl.step_adaptive_corridor_command(
    0.0, 0.0, 0.01, 0.02, 0.95, 0.22, curve, motion, cp_obs, 0.55);
  CHECK(std::abs(r_obs.clear_path_score) < 1e-9);
  CHECK(r_obs.command.linear_speed <= 0.22 + 1e-6);
  CHECK(r_obs.command.linear_speed >= 0.0);  // active decel NEVER commands < 0.0 during tracking!

  // Active decel pulls command below speed_cap when odom overspeeds sharp curve / obstacle
  ClearPathInput cp_over = cp_obs;
  cp_over.dt_sec = 0.10;
  cp_over.prev_speed_cmd_mps = 0.22;
  cp_over.odom_linear_x = 0.60;
  const AdaptiveSpeedResult r_over = ctrl.compute_adaptive_corridor_command(
    0.0, 0.0, 0.0, 0.0, 0.95, 0.22, curve, motion, cp_over);
  CHECK(r_over.command.linear_speed < 0.22 - 0.05);
  CHECK(r_over.command.linear_speed >= 0.0);

  // Wide junction & sharp curve drop clear_path_score to 0.0
  ClearPathInput cp_wide = cp;
  cp_wide.lane_width_ratio = 0.88;
  CHECK(std::abs(ctrl.compute_clear_path_score(cp_wide)) < 1e-9);
  ClearPathInput cp_curve = cp;
  cp_curve.curvature_proxy = 0.30;
  CHECK(std::abs(ctrl.compute_clear_path_score(cp_curve)) < 1e-9);
  ClearPathInput cp_yellow = cp;
  cp_yellow.has_yellow_ahead = true;
  CHECK(std::abs(ctrl.compute_clear_path_score(cp_yellow)) < 1e-9);

  // 3. Physics safe ceiling caps clear-path speed below clear_straight_speed
  ClearPathInput cp_cap = cp;
  cp_cap.v_safe_cap_mps = 0.48;
  cp_cap.dt_sec = 0.50;
  cp_cap.prev_speed_cmd_mps = 0.44;
  cp_cap.odom_linear_x = 0.44;
  const AdaptiveSpeedResult r_cap = ctrl.compute_adaptive_corridor_command(
    0.0, 0.0, 0.0, 0.0, 0.95, 0.85, curve, motion, cp_cap);
  CHECK(std::abs(r_cap.command.linear_speed - 0.48) < 1e-6);

  // 4. Asymmetric slew check: decel step > accel step for same dt
  ClearPathInput cp_acc = cp;
  cp_acc.dt_sec = 0.05;
  cp_acc.prev_speed_cmd_mps = 0.44;
  cp_acc.odom_valid = false;
  const AdaptiveSpeedResult r_acc = ctrl.compute_adaptive_corridor_command(
    0.0, 0.0, 0.0, 0.0, 0.95, 0.85, curve, motion, cp_acc);
  const double delta_up = r_acc.command.linear_speed - 0.44;

  ClearPathInput cp_dec = cp;
  cp_dec.has_active_obstacle = true;
  cp_dec.dt_sec = 0.05;
  cp_dec.prev_speed_cmd_mps = 0.62;
  cp_dec.odom_valid = false;
  const AdaptiveSpeedResult r_dec = ctrl.compute_adaptive_corridor_command(
    0.0, 0.0, 0.0, 0.0, 0.95, 0.22, curve, motion, cp_dec);
  const double delta_dn = 0.62 - r_dec.command.linear_speed;
  CHECK(std::abs(delta_up - cfg.max_accel_mps2 * 0.05) < 1e-6);
  CHECK(delta_dn > delta_up * 2.0);

  // 5. Backward compatibility when enable_clear_path_speed = false
  MotionControllerConfig cfg_off = cfg;
  cfg_off.enable_clear_path_speed = false;
  MotionController ctrl_off(cfg_off);
  const AdaptiveSpeedResult r_off = ctrl_off.compute_adaptive_corridor_command(
    0.0, 0.0, 0.0, 0.0, 0.95, 0.85, curve, motion, cp_acc);
  CHECK(std::abs(r_off.clear_path_score) < 1e-9);
  CHECK(std::abs(r_off.command.linear_speed - cfg_off.target_speed) < 1e-6);
}

void test_bev_dwa_first_principles_and_execution()
{
  using line_follower::BEV_FREE;
  using line_follower::BEV_OBS_CONE;
  using line_follower::BEV_OBS_NO_ENTRY;
  using line_follower::BEV_WALL_BLUE;
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::BevDwaPlanResult;
  using line_follower::TopologyPhase;
  using line_follower::kBevCells;
  using line_follower::kBevCols;
  using line_follower::kBevRows;

  auto make_straight_grid = [](double half_w_m) {
    std::array<uint8_t, kBevCells> g{};
    g.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        if (d >= -0.30 && d <= 1.20 && std::abs(y) <= half_w_m) {
          g[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    return g;
  };

  // 1) Pre-flight self-check: gyro bias calibration + homography width alarm
  {
    BevDwaConfig cfg{};
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    auto good_grid = make_straight_grid(0.215);  // 430mm exact
    VehiclePose2D idle_pose{true, 0.0, 0.0, 0.0, 0.0, +0.025, 0.0};
    for (int i = 0; i < 20; ++i) {
      planner.update_standstill_check(good_grid, idle_pose);
    }
    CHECK(planner.preflight_status().checked);
    CHECK(planner.preflight_status().homography_ok);
    CHECK(planner.preflight_status().gyro_calibrated);
    CHECK(std::abs(planner.preflight_status().gyro_bias_rps - 0.025) < 1e-4);

    // Tilted camera producing narrow 0.30m apparent width must trigger warning!
    auto bad_grid = make_straight_grid(0.15);
    planner.update_standstill_check(bad_grid, idle_pose);
    CHECK(!planner.preflight_status().homography_ok);
    CHECK(!planner.preflight_status().warning_msg.empty());
  }

  // 2) Fork S T-junction anti-wrong-way test:
  //    Arriving North (-90 deg) up the right shortcut, even with a red no-entry strip
  //    on the top-right shoulder (exact fork F195-F203 scenario!), MUST turn RIGHT (kappa < 0)
  //    into East-bound S-curve and NEVER turn LEFT backwards!
  {
    BevDwaConfig cfg{};
    cfg.track_mode = "fork";
    cfg.steering_controller_mode = "dwa";
    cfg.kappa_max_left = 2.38;
    cfg.kappa_max_right = 2.80;
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    VehiclePose2D p0{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    planner.reset(0.0, p0);

    // Vote single-side right=8 (left missing -> E=4.5 fallback -> chooses RIGHT +1!)
    GroundDetection d8{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.55, -0.10, 0.04, 0.04, 1, 1.0};
    planner.update_fork_votes({d8}, true);
    planner.update_fork_votes({d8}, true);
    const int chosen = planner.finalize_fork_decision();
    CHECK(chosen == +1);
    CHECK(planner.phase() == TopologyPhase::FORK_RIGHT_ENTER);

    // Rotate cleanly to North (-pi/2) along straight vertical shortcut
    auto straight = make_straight_grid(0.215);
    constexpr double kHalfPi = 1.5707963267948966;
    for (int k = 1; k <= 10; ++k) {
      VehiclePose2D pk{
        true, 0.05 * k, -0.05 * k, -kHalfPi * (static_cast<double>(k) / 10.0), 0.25, -0.5, 0.1 * k};
      planner.step(straight, pk, {}, false, false, 0.0, 1e9, false, 0.1 * k);
    }
    CHECK(planner.phase() == TopologyPhase::FORK_RIGHT_STEM);

    // Build symmetric T-junction grid: vertical stem d in [-0.30, 0.45], horizontal bar d in [0.15, 0.58], y in [-0.78, +0.78]
    // PLUS red no-entry patch on top-right corner (d in [0.46, 0.56], y in [-0.35, -0.18])!
    std::array<uint8_t, kBevCells> t_grid{};
    t_grid.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        const bool in_stem = (d >= -0.30 && d <= 0.45 && std::abs(y) <= 0.215);
        const bool in_bar = (d >= 0.15 && d <= 0.58 && std::abs(y) <= 0.78);
        if (in_stem || in_bar) {
          t_grid[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
        if (d >= 0.48 && d <= 0.57 && y >= -0.36 && y <= -0.18) {
          t_grid[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_NO_ENTRY;
        }
      }
    }

    VehiclePose2D p_t{true, 0.55, -0.80, -kHalfPi, 0.22, 0.0, 1.5};
    const BevDwaPlanResult t_res = planner.step(t_grid, p_t, {}, false, false, 0.0, 1e9, false, 1.5);
    CHECK(t_res.phase == TopologyPhase::FORK_T_RIGHT_TURN);
    // Exact rear-axle Ackermann apexing: strong right entry without rear-wheel inner cut + full right lock
    CHECK(t_res.chosen_kappa < -0.5 && t_res.chosen_kappa2 < -1.5);
    CHECK(t_res.yaw_rate_rps < -0.10);
  }

  // 3) Roundabout cross-island rejection: disconnected white road across blue island is wiped!
  {
    BevDwaConfig cfg{};
    cfg.track_mode = "roundabout";
    cfg.steering_controller_mode = "dwa";
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});

    std::array<uint8_t, kBevCells> rb_grid{};
    rb_grid.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        // Real road curves LEFT: y_center = +0.5 * d^2
        const double y_road = 0.55 * std::max(0.0, d) * std::max(0.0, d);
        if (d >= -0.30 && d <= 0.90 && std::abs(y - y_road) <= 0.215) {
          rb_grid[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
        // Disconnected opposite side of roundabout across blue island on the RIGHT (y in [-0.75, -0.45])
        if (d >= 0.45 && d <= 1.00 && y >= -0.75 && y <= -0.45) {
          rb_grid[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    const BevDwaPlanResult res = planner.step(
      rb_grid, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.25, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    // Disconnected right island blob MUST be converted to WALL_BLUE and car must turn LEFT!
    int rr = 0, rc = 0;
    CHECK(BevDwaPlanner::metric_to_cell(0.70, -0.60, rr, rc));
    CHECK(planner.fused_grid()[static_cast<size_t>(rr * kBevCols + rc)] == BEV_WALL_BLUE);
    CHECK(res.chosen_kappa > 0.2);
  }

  // 4) Asymmetric penalty economics (+30s no_entry > +10s cone) + non-freezing tight gap
  {
    BevDwaConfig cfg{};
    cfg.steering_controller_mode = "dwa";
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});
    auto g = make_straight_grid(0.215);
    // Put +30s no-entry on left (y in [+0.10, +0.21]) and +10s cone on right (y in [-0.21, -0.10]) at d=0.45m
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        if (d >= 0.38 && d <= 0.52 && y >= 0.105 && y <= 0.21) {
          g[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_NO_ENTRY;
        }
        if (d >= 0.38 && d <= 0.52 && y >= -0.21 && y <= -0.105) {
          g[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_CONE;
        }
      }
    }
    const BevDwaPlanResult res = planner.step(
      g, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(res.linear_speed_mps > 0.05);  // Never freezes!
    CHECK(res.chosen_kappa <= 0.05);     // Prefers shifting away from +30s no-entry (rightward)!
  }

  // 5) Zero-yellow-count finish immunity + dual visual/distance yellow rearm + deadzone brake floor
  {
    BevDwaConfig cfg{};
    cfg.finish_min_cum_yaw_rad = 2.2;
    cfg.yellow_rearm_dist_m = 0.25;
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    auto g = make_straight_grid(0.215);

    // Trigger yellow stop -> must NOT be rearmed immediately even after seeing yellow disappear once
    planner.notify_yellow_stop_triggered();
    CHECK(!planner.is_yellow_rearmed());
    // Still seeing yellow at d=0.08m after moving 0.30m -> still NOT rearmed until yellow exits!
    planner.step(g, VehiclePose2D{true, 0.30, 0.0, 0.0, 0.20, 0.0, 1.0}, {}, true, true, 0.08, 1e9, false, 1.0);
    CHECK(!planner.is_yellow_rearmed());
    // After 3 frames with yellow gone + dist >= 0.25m -> cleanly rearmed!
    for (int i = 1; i <= 3; ++i) {
      planner.step(g, VehiclePose2D{true, 0.30 + 0.02 * i, 0.0, 0.0, 0.20, 0.0, 1.0 + 0.05 * i},
        {}, false, false, 0.0, 1e9, false, 1.0 + 0.05 * i);
    }
    CHECK(planner.is_yellow_rearmed());

    // Deadzone-clearing FinishGuard closed-loop brake floor (brake_min_cmd_mps = 0.20)
    FinishGuardConfig fg{};
    fg.brake_damping_gain = 0.85;
    fg.brake_min_cmd_mps = 0.20;
    fg.brake_zero_cutoff_mps = 0.04;
    FinishGuard guard(fg);
    // At v=0.10 m/s, proportional alone would be -0.085 (deadzone!); floor lifts it to -0.20!
    CHECK(std::abs(guard.compute_closed_loop_brake_cmd(0.10, 0.05, 0.24, 0.28) - (-0.20)) < 1e-6);
    // At v=0.03 <= 0.04 cutoff -> immediately cuts to 0.0 (zero rollback)!
    CHECK(std::abs(guard.compute_closed_loop_brake_cmd(0.03, 0.08, 0.24, 0.28)) < 1e-9);

    // Tiny enclosed blue-tinted digit speck (6x6cm = 36 cells) inside white road MUST be healed to FREE!
    auto g_speck = make_straight_grid(0.215);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        if (d >= 0.30 && d <= 0.36 && y >= -0.03 && y <= 0.03) {
          g_speck[static_cast<size_t>(r * kBevCols + c)] = BEV_WALL_BLUE;
        }
      }
    }
    const BevDwaPlanResult speck_res = planner.step(
      g_speck, VehiclePose2D{true, 0.40, 0.0, 0.0, 0.30, 0.0, 2.0}, {}, false, false, 0.0, 1e9, false, 2.0);
    CHECK(speck_res.chosen_safe_len_m >= 0.70);
    int sr = 0, sc = 0;
    CHECK(BevDwaPlanner::metric_to_cell(0.33, 0.0, sr, sc));
    CHECK(planner.fused_grid()[static_cast<size_t>(sr * kBevCols + sc)] == BEV_FREE);
  }

  // 6) Real-car regression tests (from 2026-11-28 fork_151853 & rb_152314):
  //    a) Half-car deep in right blue wall MUST steer LEFT back onto white road (NEVER tie-lock k=-2.80!)
  //    b) Single-frame YOLO digit flicker (6+5 -> 5 -> 6+5) MUST NOT cause 60ms left-right twitching!
  //    c) Fork right branch (+1) with car angled +14 deg left MUST still steer RIGHT (not overruled by soft wall)!
  //    d) Early wall-graze 33cm past fork yellow MUST NOT prematurely jump to FORK_T_RIGHT_TURN!
  {
    BevDwaConfig cfg{};
    cfg.track_mode = "roundabout";
    cfg.steering_controller_mode = "dwa";
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});

    // (a) White road is shifted to the LEFT (y in [+0.05, +0.48]), car is deep in right blue wall (y=0)!
    std::array<uint8_t, kBevCells> off_right{};
    off_right.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        if (d >= -0.30 && d <= 1.20 && y >= 0.05 && y <= 0.48) {
          off_right[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    const BevDwaPlanResult rec = planner.step(
      off_right, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.14, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(rec.chosen_kappa > 0.5);  // Strongly steers LEFT back to white road! NEVER -2.80!

    // (b) Digit flicker immunity on straight road
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
    auto straight = make_straight_grid(0.215);
    GroundDetection d6{SemanticObjectType::BONUS_DIGIT, 6, 0.90, 0.55, +0.09, 0.04, 0.04, 1, 0.1};
    GroundDetection d5{SemanticObjectType::BONUS_DIGIT, 5, 0.90, 0.55, -0.09, 0.04, 0.04, 2, 0.1};
    // Lock onto digit 6 over 4 frames
    for (int f = 1; f <= 4; ++f) {
      planner.step(straight, VehiclePose2D{true, 0.01 * f, 0.0, 0.0, 0.40, 0.0, 0.03 * f},
        {d6, d5}, false, false, 0.0, 1e9, false, 0.03 * f);
    }
    // Flicker frame: digit 6 drops out for 2 frames, only right digit 5 remains -> MUST NOT swing right!
    const BevDwaPlanResult flk = planner.step(
      straight, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.40, 0.0, 0.15},
      {d5}, false, false, 0.0, 1e9, false, 0.15);
    CHECK(flk.chosen_kappa >= -0.05);  // Holds leftward/straight lock, ZERO 60ms right snap!

    // (d) Fork premature T-junction anti-jump guard: 0.35m past fork with L=0 graze MUST stay in FORK_RIGHT_ENTER
    BevDwaConfig fcfg{};
    fcfg.track_mode = "fork";
    auto fplanner_ptr = std::make_unique<BevDwaPlanner>(fcfg);
    BevDwaPlanner & fplanner = *fplanner_ptr;
    fplanner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    GroundDetection fr5{SemanticObjectType::BONUS_DIGIT, 5, 0.90, 0.55, -0.10, 0.04, 0.04, 1, 1.0};
    fplanner.update_fork_votes({fr5}, true);
    fplanner.update_fork_votes({fr5}, true);
    CHECK(fplanner.finalize_fork_decision() == +1);
    CHECK(fplanner.phase() == TopologyPhase::FORK_RIGHT_ENTER);
    // Move only 0.33m turning to -53 deg while grazing wall -> must NOT jump to FORK_T_RIGHT_TURN!
    for (int step_i = 1; step_i <= 6; ++step_i) {
      VehiclePose2D pp{true, 0.055 * step_i, -0.02 * step_i, -0.155 * step_i, 0.14, -0.5, 0.1 * step_i};
      fplanner.step(off_right, pp, {}, false, false, 0.0, 1e9, false, 0.1 * step_i);
    }
    CHECK(fplanner.phase() != TopologyPhase::FORK_T_RIGHT_TURN);
  }

  // 7) Safe Corridor + Curve-Arc Pure Pursuit real-car bug regressions (from 16:33-16:56 bundles):
  //    a) Curve + inner-side cone S-bypass (fork2 F230): left-curving lane with cone on left
  //       MUST steer RIGHT to bypass cone instead of cutting LEFT into cone!
  //    b) Sharp 90 deg right bend: MUST measure negative road_kappa_fit, stay feasible, turn right!
  //    c) Yellow-missed autonomous roundabout entry: wide throat + YOLO votes MUST commit RB1_ACTIVE!
  //    d) Single-sided window glare blowout (>0.62m) MUST lock continuous wall and stay straight!
  {
    // (7a) Left-curving road + left-side cone at d=0.40m
    BevDwaConfig cfg{};
    cfg.track_mode = "fork";
    cfg.steering_controller_mode = "dwa";
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & planner = *planner_ptr;
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    std::array<uint8_t, kBevCells> curve_cone{};
    curve_cone.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        const double yc = 0.45 * std::max(0.0, d) * std::max(0.0, d);
        if (d >= -0.30 && d <= 1.00 && std::abs(y - yc) <= 0.215) {
          curve_cone[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
        // Cone on the left shoulder of the left-curving lane at d in [0.34, 0.48], y in [yc+0.06, yc+0.20]
        if (d >= 0.34 && d <= 0.48 && y >= yc + 0.06 && y <= yc + 0.20) {
          curve_cone[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_CONE;
        }
      }
    }
    const BevDwaPlanResult cc_res = planner.step(
      curve_cone, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.25, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(cc_res.has_near_obstacle);
    CHECK(cc_res.has_feasible_arc);
    CHECK(cc_res.chosen_kappa <= 0.05);   // Refuses to cut LEFT into inner cone along +1.32 curve!
    CHECK(cc_res.chosen_kappa2 > 0.30);   // Counter-steers back LEFT along curving lane!
    CHECK(cc_res.min_wall_clearance_m >= 0.015);
    CHECK(cc_res.min_obs_clearance_m >= 0.015);

    // Deeper intrusive inner-left cone (y >= yc + 0.02, blocking y=0 while leaving 235mm right gap)
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    std::array<uint8_t, kBevCells> deep_curve_cone{};
    deep_curve_cone.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        const double yc = 0.25 * std::max(0.0, d) * std::max(0.0, d);
        if (d >= -0.30 && d <= 1.00 && std::abs(y - yc) <= 0.215) {
          deep_curve_cone[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
        if (d >= 0.40 && d <= 0.52 && y >= yc + 0.02 && y <= yc + 0.14) {
          deep_curve_cone[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_CONE;
        }
      }
    }
    const BevDwaPlanResult cc_deep = planner.step(
      deep_curve_cone, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.25, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(cc_deep.has_near_obstacle);
    CHECK(cc_deep.has_feasible_arc);
    CHECK(cc_deep.chosen_kappa < -0.10);  // Must actively carve RIGHT around intrusive cone!
    CHECK(cc_deep.chosen_kappa2 > 0.30);  // Counter-steers back LEFT along curving lane!

    // (7b) Sharp right bend curve-arc curvature feedforward
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0});
    std::array<uint8_t, kBevCells> sharp_right{};
    sharp_right.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        const double yc = -0.95 * std::max(0.0, d) * std::max(0.0, d);
        if (d >= -0.30 && d <= 0.90 && std::abs(y - yc) <= 0.215) {
          sharp_right[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    const BevDwaPlanResult sr_res = planner.step(
      sharp_right, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.35, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(sr_res.valid_slice_count >= 15);
    CHECK(sr_res.has_feasible_arc);
    CHECK(sr_res.road_kappa_fit < -0.8);
    CHECK(sr_res.chosen_kappa < -1.0);

    // (7c) Autonomous roundabout entry without yellow stop
    BevDwaConfig rb_cfg{};
    rb_cfg.track_mode = "roundabout";
    rb_cfg.fork_outer_branch = 0;
    rb_cfg.fork_outer_time_penalty_s = 0.0;
    rb_cfg.fork_min_votes = 2;
    rb_cfg.digit_min_conf = 0.35;
    auto rb_planner_ptr = std::make_unique<BevDwaPlanner>(rb_cfg);
    BevDwaPlanner & rb_planner = *rb_planner_ptr;
    rb_planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
    auto wide_rb = make_straight_grid(0.35);  // 0.70m wide split throat
    GroundDetection r2{SemanticObjectType::BONUS_DIGIT, 2, 0.45, 0.55, +0.16, 0.04, 0.04, 1, 0.1};
    GroundDetection r5{SemanticObjectType::BONUS_DIGIT, 5, 0.45, 0.55, -0.16, 0.04, 0.04, 2, 0.1};
    // Task6: a genuine left+right separated dual branch must persist >= 3 consecutive frames
    // before the glare-false-positive guard releases the autonomous fork/roundabout entry.
    // Feed the wide split throat for 5 frames so the hysteresis is satisfied.
    BevDwaPlanResult rb_res{};
    for (int i = 1; i <= 5; ++i) {
      rb_res = rb_planner.step(
        wide_rb, VehiclePose2D{true, 0.10 * i, 0.0, 0.0, 0.30, 0.0, 0.1 * i},
        {r2, r5}, false, false, 0.0, 1e9, false, 0.1 * i);
    }
    CHECK(rb_res.phase == TopologyPhase::RB1_ACTIVE);
    CHECK(rb_res.committed_branch == +1);  // R=5 > L=2 -> commits right autonomously!

    // (7d) Single-sided window glare blowout guard
    planner.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0});
    std::array<uint8_t, kBevCells> glare_grid{};
    glare_grid.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        const double y_left_edge = (d >= 0.32) ? 0.55 : 0.215;
        if (d >= -0.30 && d <= 0.95 && y >= -0.215 && y <= y_left_edge) {
          glare_grid[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    const BevDwaPlanResult gl_res = planner.step(
      glare_grid, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.35, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(std::abs(gl_res.chosen_kappa) < 0.35);  // Does NOT swerve into glared left blue mat!
  }

  // 8) 2-Stage Ackermann State Lattice + 2D Geodesic + Voting & Post-Stop Stamp Gate:
  {
    // (8a) Post-stop stamp gate + dynamic midpoint L/R split + tie-prefer-larger
    BevDwaConfig vcfg{};
    vcfg.track_mode = "fork";
    vcfg.fork_outer_branch = 0;
    vcfg.fork_outer_time_penalty_s = 0.0;
    vcfg.fork_min_votes = 2;
    vcfg.digit_min_conf = 0.35;
    auto vp_ptr = std::make_unique<BevDwaPlanner>(vcfg);
    BevDwaPlanner & vp = *vp_ptr;
    vp.reset(0.0);
    vp.notify_yellow_stop_triggered(10.0);
    vp.clear_fork_votes();
    // Pre-stop stale frame (stamp=9.8 < 10.0) MUST be dropped!
    GroundDetection stale_l{SemanticObjectType::BONUS_DIGIT, 8, 0.95, 0.50, +0.15, 0.04, 0.04, 1, 9.8};
    GroundDetection stale_r{SemanticObjectType::BONUS_DIGIT, 1, 0.95, 0.50, -0.15, 0.04, 0.04, 2, 9.8};
    vp.update_fork_votes({stale_l, stale_r}, true);
    CHECK(vp.finalize_fork_decision() == 0);

    // Offset post-stop digits (y=+0.25 and y=+0.02, gap=0.23 >= 0.08): midpoint 0.135 splits L vs R cleanly!
    // Left has digit 4 (conf 0.85), Right has digit 8 (conf 0.85) -> Right wins (+1)!
    GroundDetection post_l{SemanticObjectType::BONUS_DIGIT, 4, 0.85, 0.50, +0.25, 0.04, 0.04, 1, 10.1};
    GroundDetection post_r{SemanticObjectType::BONUS_DIGIT, 8, 0.85, 0.50, +0.02, 0.04, 0.04, 2, 10.2};
    vp.update_fork_votes({post_l, post_r}, true);
    vp.update_fork_votes({post_l, post_r}, true);
    CHECK(vp.finalize_fork_decision() == +1);

    // (8b) Sharp 90 deg corner (radius 0.25m) navigated by 2-stage lattice + proactive slowdown
    BevDwaConfig ccfg{};
    ccfg.track_mode = "fork";
    ccfg.steering_controller_mode = "dwa";
    ccfg.cruise_speed_mps = 0.44;
    ccfg.corner_approach_speed_mps = 0.26;
    auto cp_ptr = std::make_unique<BevDwaPlanner>(ccfg);
    BevDwaPlanner & cp = *cp_ptr;
    cp.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
    std::array<uint8_t, kBevCells> bend90{};
    bend90.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        // Vertical approach (d in [-0.30, 0.50], |y| <= 0.215) + sharp right exit arm (d in [0.18, 0.62], y in [-0.80, 0.18])
        const bool in_v = (d >= -0.30 && d <= 0.52 && std::abs(y) <= 0.215);
        const bool in_h = (d >= 0.18 && d <= 0.61 && y >= -0.80 && y <= 0.18);
        if (in_v || in_h) {
          bend90[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    const BevDwaPlanResult bres = cp.step(
      bend90, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.40, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
    CHECK(bres.has_feasible_arc);
    CHECK(bres.chosen_kappa < -0.8 || bres.chosen_kappa2 < -1.0);
    CHECK(bres.speed_cap_mps < ccfg.cruise_speed_mps);

    // (8c) Roundabout RB1 exit cleanly transitions toward RB_UTURN on straight exit
    BevDwaConfig rcfg{};
    rcfg.track_mode = "roundabout";
    rcfg.fork_min_votes = 2;
    auto rp_ptr = std::make_unique<BevDwaPlanner>(rcfg);
    BevDwaPlanner & rp = *rp_ptr;
    rp.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
    GroundDetection r_win{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.48, -0.14, 0.04, 0.04, 1, 0.1};
    rp.update_fork_votes({r_win}, true);
    rp.update_fork_votes({r_win}, true);
    CHECK(rp.finalize_fork_decision() == +1);
    CHECK(rp.phase() == TopologyPhase::RB1_ACTIVE);
    auto straight_rb = make_straight_grid(0.215);
    // Simulate curving around RB1 (accumulates > 0.9 rad abs yaw & 1.6m arc) then settling straight at rel_yaw ~= 0
    for (int i = 1; i <= 16; ++i) {
      const double yw = (i <= 8) ? (-0.08 * i) : (-0.64 + 0.08 * (i - 8));
      VehiclePose2D p{true, 0.11 * i, 0.0, yw, 0.35, 0.0, 0.1 * i};
      rp.step(straight_rb, p, {}, false, false, 0.0, 1e9, false, 0.1 * i);
    }
    const BevDwaPlanResult rb_exit = rp.step(
      straight_rb, VehiclePose2D{true, 1.90, 0.0, 0.0, 0.35, 0.0, 1.8}, {}, false, false, 0.0, 1e9, false, 1.8);
    CHECK(std::abs(rb_exit.chosen_kappa) < 0.45);  // Cleanly exits straight without compass fight!
  }

  // 9) Root-logic geometry + blind-zone memory + belly ghost guard + centerline preference:
  {
    using line_follower::BEV_UNKNOWN;

    // (9a) 240mm Narrow Squeeze Feasibility + Priority (+30s NE > blue wall, NEVER feas=0):
    //      Even if user tunes border_margin_m = 0.035m on panel, 240mm gap (49mm physical slack)
    //      stays feasible and biases smoothly away from +30s no_entry!
    BevDwaConfig ncfg{};
    ncfg.steering_controller_mode = "dwa";
    ncfg.border_margin_m = 0.035;
    ncfg.no_entry_margin_m = 0.035;
    auto np_ptr = std::make_unique<BevDwaPlanner>(ncfg);
    BevDwaPlanner & np = *np_ptr;
    np.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});
    auto narrow_g = make_straight_grid(0.215);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        // Left +30s no_entry down to y = +0.025 -> gap between [-0.215, +0.025] = 240mm!
        if (d >= 0.35 && d <= 0.60 && y >= 0.025 && y <= 0.215) {
          narrow_g[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_NO_ENTRY;
        }
      }
    }
    const BevDwaPlanResult n_res = np.step(
      narrow_g, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.22, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
    CHECK(n_res.has_feasible_arc);
    CHECK(n_res.feasible_arc_count > 0);
    CHECK(n_res.chosen_kappa <= 0.05);  // Biases away from left +30s no_entry!

    // (9b) Blind-Zone Rear-Wheel Blue Wall Memory + Live Erasure:
    //      Move forward 0.50m over 0.8s while side/rear blind zone (d <= 0.10) has BEV_UNKNOWN live input;
    //      blue walls at y = +-0.215 MUST stay memorized at d = -0.18 (rear axle), then erase on live BEV_FREE!
    BevDwaConfig mcfg{};
    mcfg.bev_memory_ttl_sec = 1.50;
    auto mp_ptr = std::make_unique<BevDwaPlanner>(mcfg);
    BevDwaPlanner & mp = *mp_ptr;
    mp.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
    mp.step(make_straight_grid(0.215), VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0},
      {}, false, false, 0.0, 1e9, false, 0.0);

    std::array<uint8_t, kBevCells> wedge_only{};
    wedge_only.fill(BEV_UNKNOWN);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        if (d >= 0.15 && d <= 1.20 && std::abs(y) <= 0.60) {
          wedge_only[static_cast<size_t>(r * kBevCols + c)] =
            (std::abs(y) <= 0.215) ? BEV_FREE : BEV_WALL_BLUE;
        }
      }
    }
    for (int k = 1; k <= 8; ++k) {
      mp.step(wedge_only, VehiclePose2D{true, 0.05 * k, 0.0, 0.0, 0.40, 0.0, 0.1 * k},
        {}, false, false, 0.0, 1e9, false, 0.1 * k);
    }
    int mr = 0, mc = 0;
    CHECK(BevDwaPlanner::metric_to_cell(-0.18, 0.26, mr, mc));
    CHECK(mp.fused_grid()[static_cast<size_t>(mr * kBevCols + mc)] == BEV_WALL_BLUE);
    // Live BEV_FREE immediately erases stale memory cell
    auto full_free = make_straight_grid(0.35);
    mp.step(full_free, VehiclePose2D{true, 0.42, 0.0, 0.0, 0.40, 0.0, 0.85},
      {}, false, false, 0.0, 1e9, false, 0.85);
    CHECK(mp.fused_grid()[static_cast<size_t>(mr * kBevCols + mc)] == BEV_FREE);

    // (9c) Zero Ghost Blue Wall Under Car Belly:
    //      Live grid has FREE only in d >= 0.04 (BEV_UNKNOWN under bumper d in [-0.30, +0.03]);
    //      warped belly cells MUST remain BEV_FREE (never turned into solid WALL_BLUE!), feas > 0!
    BevDwaConfig gcfg{};
    auto gp_ptr = std::make_unique<BevDwaPlanner>(gcfg);
    BevDwaPlanner & gp = *gp_ptr;
    gp.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0});
    gp.step(make_straight_grid(0.215), VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0},
      {}, false, false, 0.0, 1e9, false, 0.0);
    std::array<uint8_t, kBevCells> seam_live{};
    seam_live.fill(BEV_UNKNOWN);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        if (d >= 0.04 && d <= 1.20) {
          seam_live[static_cast<size_t>(r * kBevCols + c)] =
            (std::abs(y) <= 0.215) ? BEV_FREE : BEV_WALL_BLUE;
        }
      }
    }
    const BevDwaPlanResult belly_res = gp.step(
      seam_live, VehiclePose2D{true, 0.07, 0.0, 0.0, 0.35, 0.0, 0.08},
      {}, false, false, 0.0, 1e9, false, 0.08);
    CHECK(belly_res.has_feasible_arc);
    CHECK(belly_res.chosen_safe_len_m >= 0.65);
    int br = 0, bc = 0;
    CHECK(BevDwaPlanner::metric_to_cell(-0.02, 0.0, br, bc));
    CHECK(gp.fused_grid()[static_cast<size_t>(br * kBevCols + bc)] != BEV_WALL_BLUE);

    // (9d) Open Curve Centerline Preference (centerline_bias = 0.60 vs 0.0):
    std::array<uint8_t, kBevCells> open_curve{};
    open_curve.fill(BEV_WALL_BLUE);
    for (int r = 0; r < kBevRows; ++r) {
      for (int c = 0; c < kBevCols; ++c) {
        double d = 0.0, y = 0.0;
        BevDwaPlanner::cell_to_metric(r, c, d, y);
        const double yc = 0.55 * std::max(0.0, d) * std::max(0.0, d);
        if (d >= -0.30 && d <= 1.00 && std::abs(y - yc) <= 0.215) {
          open_curve[static_cast<size_t>(r * kBevCols + c)] = BEV_FREE;
        }
      }
    }
    BevDwaConfig c0_cfg{};
    c0_cfg.steering_controller_mode = "dwa";
    c0_cfg.centerline_bias = 0.0;
    auto c0_ptr = std::make_unique<BevDwaPlanner>(c0_cfg);
    c0_ptr->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
    const BevDwaPlanResult r0 = c0_ptr->step(
      open_curve, VehiclePose2D{true, 0.04, 0.0, 0.0, 0.30, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);

    BevDwaConfig c1_cfg{};
    c1_cfg.steering_controller_mode = "dwa";
    c1_cfg.centerline_bias = 0.60;
    auto c1_ptr = std::make_unique<BevDwaPlanner>(c1_cfg);
    c1_ptr->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
    const BevDwaPlanResult r1 = c1_ptr->step(
      open_curve, VehiclePose2D{true, 0.04, 0.0, 0.0, 0.30, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
    CHECK(r0.has_feasible_arc && r1.has_feasible_arc);
    CHECK(r1.min_wall_clearance_m >= r0.min_wall_clearance_m - 1e-4);
  }
}

// ============================================================================
// AIC 2026 root-cause fix regression tests (checklist gate Test A-E).
// These exercise the P0/P1/P2 changes made for the finals refactor. Each
// assertion was calibrated against a standalone diagnostic build first, so the
// expected numbers are observed behaviour, not guesses.
// ============================================================================

std::array<uint8_t, line_follower::kBevCells> nt_make_straight(double half_w_m)
{
  std::array<uint8_t, line_follower::kBevCells> g{};
  g.fill(line_follower::BEV_WALL_BLUE);
  for (int r = 0; r < line_follower::kBevRows; ++r) {
    for (int c = 0; c < line_follower::kBevCols; ++c) {
      double d = 0.0, y = 0.0;
      line_follower::BevDwaPlanner::cell_to_metric(r, c, d, y);
      if (d >= -0.35 && d <= 1.24 && std::abs(y) <= half_w_m) {
        g[static_cast<size_t>(r * line_follower::kBevCols + c)] = line_follower::BEV_FREE;
      }
    }
  }
  return g;
}

// 90-degree bend: vertical approach (|y|<=0.215) plus one horizontal arm.
// left=false -> right arm (y<0); left=true -> left arm (y>0).
std::array<uint8_t, line_follower::kBevCells> nt_make_bend(bool left)
{
  std::array<uint8_t, line_follower::kBevCells> g{};
  g.fill(line_follower::BEV_WALL_BLUE);
  for (int r = 0; r < line_follower::kBevRows; ++r) {
    for (int c = 0; c < line_follower::kBevCols; ++c) {
      double d = 0.0, y = 0.0;
      line_follower::BevDwaPlanner::cell_to_metric(r, c, d, y);
      const bool in_v = (d >= -0.30 && d <= 0.52 && std::abs(y) <= 0.215);
      const bool in_h = left
        ? (d >= 0.18 && d <= 0.61 && y >= -0.18 && y <= 0.80)
        : (d >= 0.18 && d <= 0.61 && y >= -0.80 && y <= 0.18);
      if (in_v || in_h) {
        g[static_cast<size_t>(r * line_follower::kBevCols + c)] = line_follower::BEV_FREE;
      }
    }
  }
  return g;
}

// Test A: switching /odom_combined -> /odom with a spurious +/-90 deg yaw jump
// must neither inject that jump into the topology compass nor evaporate the
// blind-zone BEV memory.
void test_aic2026_A_source_switch_no_yaw_jump()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::VehiclePose2D;
  using line_follower::BEV_UNKNOWN;
  using line_follower::BEV_WALL_BLUE;
  using line_follower::kBevCols;
  using line_follower::kBevRows;

  BevDwaConfig cfg{};
  cfg.track_mode = "fork";
  BevDwaPlanner pl(cfg);
  VehiclePose2D p0{true, 0.0, 0.0, 0.0, 0.15, 0.0, 0.0};
  p0.source_id = 1;  // /odom_combined (EKF)
  pl.reset(0.0, p0);

  const auto full = nt_make_straight(0.215);
  VehiclePose2D p1{true, 0.005, 0.0, 0.0, 0.15, 0.0, 0.033};
  p1.source_id = 1;
  pl.step(full, p1, {}, false, false, 0.0, 1e9, false, 0.033);
  const double yaw_before = pl.cum_abs_yaw_rad();

  // Frame 2: switch to /odom (source 2) with a spurious +90 deg yaw jump.
  // Blind the under-car region in the live grid (UNKNOWN) so any surviving
  // cells there can ONLY come from warp_and_fuse_bev() memory.
  auto blind = full;
  for (int r = 0; r < kBevRows; ++r) {
    for (int c = 0; c < kBevCols; ++c) {
      double d = 0.0, y = 0.0;
      BevDwaPlanner::cell_to_metric(r, c, d, y);
      if (d < 0.02) {
        blind[static_cast<size_t>(r * kBevCols + c)] = BEV_UNKNOWN;
      }
    }
  }
  const double kPi = 3.14159265358979323846;
  VehiclePose2D p2{true, 0.010, 0.0, kPi / 2.0, 0.15, 0.4, 0.066};
  p2.source_id = 2;  // /odom (raw)
  pl.step(blind, p2, {}, false, false, 0.0, 1e9, false, 0.066);

  // The +/-90 deg jump (1.57 rad) must NOT be injected; only angular_w*dt (~0.013).
  const double dyaw = pl.cum_abs_yaw_rad() - yaw_before;
  CHECK(dyaw < 0.20);
  CHECK(std::abs(pl.rel_yaw_rad()) < 0.20);

  // Blind-zone memory must survive. Pristine skipped the whole warp when
  // |dth|>0.65 and wiped mem_grid_ to UNKNOWN, so this count would be 0.
  int blind_walls = 0;
  const auto & fused = pl.fused_grid();
  for (int r = 0; r < kBevRows; ++r) {
    for (int c = 0; c < kBevCols; ++c) {
      double d = 0.0, y = 0.0;
      BevDwaPlanner::cell_to_metric(r, c, d, y);
      if (d >= -0.30 && d < 0.02 && std::abs(y) > 0.25 &&
          fused[static_cast<size_t>(r * kBevCols + c)] == BEV_WALL_BLUE) {
        ++blind_walls;
      }
    }
  }
  CHECK(blind_walls > 1000);
}

// Test B: on a right bend, scraping the inner (right) wall with the REAR
// circles while the FRONT circle is still clear must keep turning right —
// never slam a full-left reverse steer that drives the nose into the outer wall.
void test_aic2026_B_inner_graze_no_reverse_steer()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::VehiclePose2D;
  using line_follower::BEV_WALL_BLUE;
  using line_follower::kBevCols;
  using line_follower::kBevRows;

  BevDwaConfig cfg{};
  cfg.track_mode = "fork";
  cfg.steering_controller_mode = "dwa";
  cfg.cruise_speed_mps = 0.44;
  const auto g = nt_make_bend(false);  // right 90-deg bend

  BevDwaPlanner clean(cfg);
  clean.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
  const auto rc = clean.step(g, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.40, 0.0, 0.05},
                             {}, false, false, 0.0, 1e9, false, 0.05);
  CHECK(rc.has_feasible_arc);
  CHECK(rc.chosen_kappa < 0.0);  // baseline: right turn

  // Pinch the RIGHT inner wall of the vertical approach so the rear circles
  // graze the inner bend while the front circle stays clear.
  auto g2 = g;
  for (int r = 0; r < kBevRows; ++r) {
    for (int c = 0; c < kBevCols; ++c) {
      double d = 0.0, y = 0.0;
      BevDwaPlanner::cell_to_metric(r, c, d, y);
      if (d >= -0.30 && d <= 0.18 && y < -0.13 && y > -0.80) {
        g2[static_cast<size_t>(r * kBevCols + c)] = BEV_WALL_BLUE;
      }
    }
  }
  BevDwaPlanner graze(cfg);
  graze.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
  const auto rg = graze.step(g2, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.40, 0.0, 0.05},
                             {}, false, false, 0.0, 1e9, false, 0.05);
  // After the steering-rate ramp was withdrawn, the optimum for this rear-graze
  // geometry is k1=0.0 (straight-in) + k2<0 (commit to the right bend in stage
  // 2).  What must be forbidden is a forward-LEFT reverse slam (k1=+2.38) that
  // would drive the nose into the outer wall — task 2's three-way score split.
  // A small right steer (k1<0) is equally acceptable, hence <= 0.0 not < 0.0.
  CHECK(rg.chosen_kappa <= 0.0);  // no +2.38 reverse slam; k1=0 is correct here
  CHECK(rg.chosen_kappa > -3.0);  // no right full-lock overshoot
  CHECK(rg.chosen_kappa2 < 0.0);  // stage 2 still turns right into the bend
}

// Test C (revised): the checklist's steering-rate ramp was withdrawn (its 8.0
// was (1/m)/s mislabelled as (1/m)/m, ~26 (1/m)/m at v~0.30 m/s; keeping 8.0
// made tight S-curves infeasible). Guard that the plain two-stage rollout still
// produces a feasible, correctly-signed left turn without any dk_rate_per_m
// field in the config (a stale reference would fail -Werror at compile time).
void test_aic2026_C_two_stage_rollout_no_steering_ramp()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::VehiclePose2D;

  BevDwaConfig cfg{};
  cfg.track_mode = "fork";
  cfg.steering_controller_mode = "dwa";
  cfg.cruise_speed_mps = 0.44;
  BevDwaPlanner pl(cfg);
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
  const auto g = nt_make_bend(true);  // left 90-deg bend
  const auto r = pl.step(g, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.40, 0.0, 0.05},
                         {}, false, false, 0.0, 1e9, false, 0.05);
  CHECK(r.has_feasible_arc);
  CHECK(r.chosen_kappa > 0.0);  // left bend must turn left, not straight
}

// Test D: distance/confidence-weighted spatial-bin voting must slow the car in
// the d in [0.22,0.60] approach window and overturn a far-distance "8" misread
// with near, clear frames to pick the highest-value disc (6).
void test_aic2026_D_digit_slowdown_and_flip()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::VehiclePose2D;
  using line_follower::GroundDetection;
  using line_follower::SemanticObjectType;

  BevDwaConfig cfg{};
  cfg.track_mode = "fork";
  cfg.digit_approach_speed_mps = 0.20;
  cfg.digit_commit_dist_m = 0.75;
  BevDwaPlanner pl(cfg);
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
  const auto g = nt_make_straight(0.215);

  const double kStep = 0.05;  // pose.x advance / frame -> frame_ds_ = 0.05
  double t = 0.10;
  double x = 0.0;
  int far_target = 0;
  // 3 FAR misreads of "8" on the left disc (d 0.70 -> 0.60, weight 0.20).
  for (int i = 0; i < 3; ++i) {
    x += kStep; t += 0.10;
    const double d = 0.70 - kStep * i;
    GroundDetection far{SemanticObjectType::BONUS_DIGIT, 8, 0.90, d, -0.10, 0.04, 0.04, 1, t};
    const auto r = pl.step(g, VehiclePose2D{true, x, 0.0, 0.0, 0.30, 0.0, t}, {far},
                           false, false, 0.0, 1e9, false, t);
    if (r.digit_target_active && r.target_digit == 8) {
      far_target = 8;
    }
  }
  CHECK(far_target == 8);  // the far misread DID lock in first

  int final_target = 0;
  double near_cap = 1e9;
  // NEAR clear frames: left disc is really 3, right disc 6 (golden-zone weight
  // 1.50). Continuous forward motion keeps far+near in the SAME spatial bin.
  for (int i = 0; i < 5; ++i) {
    x += kStep; t += 0.10;
    const double d = 0.55 - kStep * i;
    GroundDetection three{SemanticObjectType::BONUS_DIGIT, 3, 0.95, d, -0.10, 0.04, 0.04, 1, t};
    GroundDetection six{SemanticObjectType::BONUS_DIGIT, 6, 0.95, d, +0.10, 0.04, 0.04, 2, t};
    const auto r = pl.step(g, VehiclePose2D{true, x, 0.0, 0.0, 0.30, 0.0, t}, {three, six},
                           false, false, 0.0, 1e9, false, t);
    final_target = r.target_digit;
    if (r.speed_cap_mps < near_cap) {
      near_cap = r.speed_cap_mps;
    }
  }
  CHECK(near_cap <= 0.21);   // approach-window slowdown engaged (~0.20)
  CHECK(final_target == 6);  // near clear frames overturned the far "8" lock
}

// Test E: a single/two over-wide glare frames in CRUISE_START must NOT
// false-trigger an autonomous fork (the new >=3-frame dual-branch hysteresis).
// NOTE (documented deviation): the checklist's literal Test E also asks the
// constant-width guardrail to crop a CRUISE_START glare blob. We deliberately
// restricted that guardrail to single-lane CURVE phases (see
// glare_prior_phase_allowed): the literal "all non-fork phases" form
// false-positived on the clean 90-deg bend test (8b) and zeroed every arc.
// We therefore test the checklist's core anti-glare guarantee here instead.
void test_aic2026_E_no_false_fork_and_hysteresis()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::VehiclePose2D;
  using line_follower::GroundDetection;
  using line_follower::SemanticObjectType;
  using line_follower::TopologyPhase;

  BevDwaConfig cfg{};
  cfg.track_mode = "fork";
  cfg.fork_min_votes = 2;
  BevDwaPlanner pl(cfg);
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
  const auto wide = nt_make_straight(0.40);  // 0.80 m single glare blowout
  GroundDetection dl{SemanticObjectType::BONUS_DIGIT, 2, 0.9, 0.5, -0.10, 0.04, 0.04, 1, 0.033};
  GroundDetection dr{SemanticObjectType::BONUS_DIGIT, 5, 0.9, 0.5, +0.10, 0.04, 0.04, 2, 0.033};

  const auto r1 = pl.step(wide, VehiclePose2D{true, 0.01, 0.0, 0.0, 0.30, 0.0, 0.033},
                          {dl, dr}, false, false, 0.0, 1e9, false, 0.033);
  CHECK(r1.phase == TopologyPhase::CRUISE_START);
  CHECK(r1.committed_branch == 0);
  CHECK(r1.has_feasible_arc);  // guardrail must never zero a straight corridor

  const auto r2 = pl.step(wide, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.30, 0.0, 0.066},
                          {dl, dr}, false, false, 0.0, 1e9, false, 0.066);
  CHECK(r2.phase == TopologyPhase::CRUISE_START);  // still not at 2 frames
  CHECK(r2.committed_branch == 0);
}

void test_pure_pursuit_controller_and_switch()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::GroundDetection;
  using line_follower::SemanticObjectType;
  using line_follower::VehiclePose2D;
  using line_follower::BEV_OBS_CONE;
  using line_follower::kBevCols;
  using line_follower::kBevRows;

  // 1) Default steering_controller_mode is edge_arc; explicit pure_pursuit still works cleanly
  BevDwaConfig default_cfg{};
  CHECK(default_cfg.steering_controller_mode == "edge_arc");
  BevDwaConfig cfg{};
  cfg.steering_controller_mode = "pure_pursuit";
  BevDwaPlanner pl(cfg);
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
  const auto straight = nt_make_straight(0.215);
  const auto rs = pl.step(
    straight, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.30, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
  CHECK(rs.candidates.empty());
  CHECK(rs.has_feasible_arc);
  CHECK(rs.mode_tag == "pp_cruise");
  CHECK(std::abs(rs.chosen_kappa) < 0.05);

  // 2) Sharp 90-deg left and right bends steer decisively without feas=0
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
  const auto rl = pl.step(
    nt_make_bend(true), VehiclePose2D{true, 0.02, 0.0, 0.0, 0.30, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
  CHECK(rl.has_feasible_arc);
  CHECK(rl.chosen_kappa > 0.45);
  CHECK(rl.mode_tag != "pp_lost");

  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
  const auto rr = pl.step(
    nt_make_bend(false), VehiclePose2D{true, 0.02, 0.0, 0.0, 0.30, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
  CHECK(rr.has_feasible_arc);
  CHECK(rr.chosen_kappa < -0.45);
  CHECK(rr.mode_tag != "pp_lost");

  // 3) Cone on left shifts corridor centerline right -> pp_avoid_cone & negative curvature
  auto cone_g = straight;
  for (int r = 0; r < kBevRows; ++r) {
    for (int c = 0; c < kBevCols; ++c) {
      double d = 0.0, y = 0.0;
      BevDwaPlanner::cell_to_metric(r, c, d, y);
      if (d >= 0.32 && d <= 0.46 && y >= 0.04 && y <= 0.18) {
        cone_g[static_cast<size_t>(r * kBevCols + c)] = BEV_OBS_CONE;
      }
    }
  }
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
  const auto rc = pl.step(
    cone_g, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
  CHECK(rc.has_feasible_arc);
  CHECK(rc.mode_tag == "pp_avoid_cone");
  CHECK(rc.chosen_kappa < -0.15);

  // 4) Fork right vote triggers single-edge corridor shift + pp_fork_R
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  GroundDetection r8{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.50, -0.10, 0.04, 0.04, 1, 0.1};
  pl.update_fork_votes({r8}, true);
  pl.update_fork_votes({r8}, true);
  CHECK(pl.finalize_fork_decision() == +1);
  const auto fork_wide = nt_make_straight(0.36);
  const auto rf = pl.step(
    fork_wide, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.1}, {}, false, false, 0.0, 1e9, false, 0.1);
  CHECK(rf.has_feasible_arc);
  CHECK(rf.mode_tag == "pp_fork_R");
  CHECK(rf.chosen_kappa < -0.25);
}

void test_edge_lane_tracker_and_arc_solver()
{
  using line_follower::BevDwaConfig;
  using line_follower::BevDwaPlanner;
  using line_follower::EdgeLaneConfig;
  using line_follower::EdgeLaneTracker;
  using line_follower::EdgeObstacleBox;
  using line_follower::EdgeYellowCue;
  using line_follower::GroundProjector;
  using line_follower::GroundProjectorConfig;
  using line_follower::VehiclePose2D;

  GroundProjectorConfig pcfg{};
  pcfg.use_homography = false;
  pcfg.cam_height_m = 0.11;
  pcfg.cam_pitch_deg = 12.5;
  pcfg.focal_px = 325.0;
  pcfg.cx = 320.0;
  pcfg.cy = 240.0;
  pcfg.front_overhang_m = 0.06;
  GroundProjector proj(pcfg);

  const int W = 640;
  const int H = 480;
  auto make_bgr = [&](auto && painter) {
    std::vector<uint8_t> img(static_cast<size_t>(W * H * 3), 0);
    for (int v = 0; v < H; ++v) {
      for (int u = 0; u < W; ++u) {
        double d = 0.0, y = 0.0;
        uint8_t b = 205, g = 205, r = 205;  // bright reflective grey floor tiles outside!
        if (proj.pixel_to_ground(static_cast<double>(u), static_cast<double>(v), d, y)) {
          painter(u, v, d, y, b, g, r);
        }
        const size_t idx = static_cast<size_t>((v * W + u) * 3);
        img[idx + 0] = b;
        img[idx + 1] = g;
        img[idx + 2] = r;
      }
    }
    return img;
  };

  // 1) Straight lane with bright reflective floor tiles outside black+blue border -> zero leak!
  const auto straight_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
    if (d < 0.01 || d > 1.5) { return; }
    const double ay = std::abs(y);
    if (ay <= 0.215) {
      b = 225; g = 225; r = 225;  // white road
    } else if (ay <= 0.245) {
      b = 25; g = 25; r = 25;     // black tape border
    } else if (ay <= 0.42) {
      b = 175; g = 55; r = 20;    // blue mat
    } else {
      b = 215; g = 215; r = 215;  // bright reflective grey floor tiles!
    }
  });

  EdgeLaneTracker tracker;
  const auto rs = tracker.track(
    straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
  CHECK(rs.valid);
  CHECK(std::abs(rs.measured_lane_width_m - 0.430) < 0.035);
  CHECK(std::abs(rs.kappa_road) < 0.12);
  CHECK(rs.clean_straight);

  // 2) Tight left circular curve (R_center = 0.45m -> kappa = +2.22 1/m) with outer edge visible
  tracker.reset();
  const double R_c = 0.45;
  const auto curve_img = make_bgr([R_c](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
    if (d < 0.01 || d > 1.5) { return; }
    const double rho = std::hypot(d, y - R_c);
    const double dr = rho - R_c;  // +0.215 = outer right edge, -0.215 = inner left edge
    if (std::abs(dr) <= 0.215) {
      b = 225; g = 225; r = 225;
    } else if (std::abs(dr) <= 0.245) {
      b = 25; g = 25; r = 25;
    } else {
      b = 175; g = 55; r = 20;
    }
  });
  const auto rc = tracker.track(
    curve_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
  CHECK(rc.valid);
  CHECK(rc.kappa_road > 1.65 && rc.kappa_road < 2.85);

  BevDwaConfig bcfg{};
  bcfg.steering_controller_mode = "edge_arc";
  bcfg.cruise_speed_mps = 0.42;
  BevDwaPlanner pl(bcfg);
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});
  const auto p_curve = pl.step_edge_arc(
    rc, false, false, VehiclePose2D{true, 0.01, 0.0, 0.0, 0.30, 0.0, 0.033},
    {}, false, false, 0.0, 1e9, false, 0.033);
  CHECK(p_curve.has_feasible_arc);
  CHECK(p_curve.chosen_kappa > 1.1);
  CHECK(p_curve.linear_speed_mps <= 0.42);

  // 3) Red cone ON left border -> zero floor-tile leak; interior left cone -> midpoint bypass RIGHT
  tracker.reset();
  const auto border_cone_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
    if (d < 0.01 || d > 1.5) { return; }
    if (d >= 0.35 && d <= 0.50 && y >= 0.16 && y <= 0.32) {
      b = 20; g = 25; r = 220;  // red cone sitting right on left black+blue border
      return;
    }
    const double ay = std::abs(y);
    if (ay <= 0.215) {
      b = 225; g = 225; r = 225;
    } else if (ay <= 0.245) {
      b = 25; g = 25; r = 25;
    } else if (ay <= 0.42) {
      b = 175; g = 55; r = 20;
    } else {
      b = 215; g = 215; r = 215;
    }
  });
  const auto rbc = tracker.track(
    border_cone_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
  CHECK(rbc.valid);
  CHECK(rbc.measured_lane_width_m < 0.50);  // never leaks through border cone onto floor tiles!

  tracker.reset();
  const EdgeObstacleBox mid_cone{0.35, 0.48, 0.02, 0.14, false};
  const auto rmc = tracker.track(
    straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {mid_cone}, 0, false, 0.033);
  CHECK(rmc.valid);
  double min_y_near_cone = 0.0;
  for (const auto & cp : rmc.centerline) {
    if (cp.d_m >= 0.35 && cp.d_m <= 0.48 && cp.y_m < min_y_near_cone) {
      min_y_near_cone = cp.y_m;
    }
  }
  CHECK(min_y_near_cone < -0.07);  // shifts smoothly to midpoint between cone (+0.02) and right border (-0.215)!

  // 4) Black+yellow finish line vs mid-road yellow line
  tracker.reset();
  const auto finish_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
    if (d < 0.01 || d > 1.5) { return; }
    const double ay = std::abs(y);
    if (d >= 0.38 && d <= 0.42 && ay <= 0.17) {
      b = 20; g = 210; r = 220;  // yellow stop bar
    } else if (d <= 0.44 && ay <= 0.215) {
      b = 225; g = 225; r = 225;
    } else if (d <= 0.52 && ay <= 0.245) {
      b = 25; g = 25; r = 25;     // black end wall directly behind yellow bar!
    } else {
      b = 175; g = 55; r = 20;
    }
  });
  double yu = 0.0, yv_top = 0.0, yv_bot = 0.0;
  CHECK(proj.ground_to_pixel(0.42, 0.16, yu, yv_top));
  double yu_r = 0.0;
  CHECK(proj.ground_to_pixel(0.38, -0.16, yu_r, yv_bot));
  EdgeYellowCue finish_cue{};
  finish_cue.detected = true;
  finish_cue.d_bumper_m = 0.38;
  finish_cue.bbox = {
    static_cast<int>(std::min(yu, yu_r)),
    static_cast<int>(yv_top),
    static_cast<int>(std::abs(yu_r - yu)),
    std::max(4, static_cast<int>(yv_bot - yv_top))};

  const auto rfin = tracker.track(
    finish_img.data(), W, H, W * 3, proj, {}, finish_cue, {}, 0, false, 0.033);
  CHECK(rfin.edge_dead_end_ahead);

  const auto rmid = tracker.track(
    straight_img.data(), W, H, W * 3, proj, {}, finish_cue, {}, 0, false, 0.033);
  CHECK(!rmid.edge_dead_end_ahead);

  // 5) Bottom nose-shadow + mid-road yellow tape regression (real-car failure case)
  {
    std::vector<uint8_t> shadow_img(static_cast<size_t>(W * H * 3), 0);
    for (int v = 0; v < H; ++v) {
      for (int u = 0; u < W; ++u) {
        double d = 0.0, y = 0.0;
        uint8_t b = 145, g = 145, r = 145;
        if (proj.pixel_to_ground(static_cast<double>(u), static_cast<double>(v), d, y)) {
          if (v >= 385 && v <= 405 && std::abs(y) <= 0.21) {
            b = 40; g = 130; r = 155;  // real-car yellow tape
          } else if (std::abs(y) <= 0.215) {
            const uint8_t lum = (v >= 435) ? 105 : 155;  // nose shadow dims bottom 45 rows!
            b = lum; g = lum; r = lum;
          } else if (std::abs(y) <= 0.245) {
            b = 20; g = 20; r = 20;
          } else if (std::abs(y) <= 0.42) {
            b = 120; g = 60; r = 45;
          }
        }
        const size_t idx = static_cast<size_t>((v * W + u) * 3);
        shadow_img[idx + 0] = b;
        shadow_img[idx + 1] = g;
        shadow_img[idx + 2] = r;
      }
    }
    EdgeYellowCue mid_cue{};
    mid_cue.detected = true;
    mid_cue.d_bumper_m = 0.16;
    mid_cue.bbox = {10, 385, W - 20, 20};
    tracker.reset();
    const auto r_sh = tracker.track(
      shadow_img.data(), W, H, W * 3, proj, {}, mid_cue, {}, 0, false, 0.033);
    CHECK(r_sh.valid);
    CHECK(r_sh.centerline.size() >= 10U);
    CHECK(!r_sh.edge_dead_end_ahead);
    CHECK(r_sh.black_yellow_ratio < 0.15);
    CHECK(r_sh.row_u_min[479] >= 0);
  }

  // 6) Exposure sweep (0.55x dark & 1.45x bright)
  for (double gain : {0.55, 1.45}) {
    std::vector<uint8_t> exp_img(straight_img.size(), 0);
    for (size_t i = 0; i < straight_img.size(); ++i) {
      const double scaled = std::round(static_cast<double>(straight_img[i]) * gain);
      exp_img[i] = static_cast<uint8_t>(std::max(0.0, std::min(255.0, scaled)));
    }
    tracker.reset();
    const auto r_exp = tracker.track(
      exp_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(r_exp.valid);
    CHECK(r_exp.measured_lane_width_m >= 0.36 && r_exp.measured_lane_width_m <= 0.50);
  }

  // 7) Close-range Black+Yellow finish-line detection (independent of crawl early exit)
  {
    std::vector<uint8_t> close_fin(static_cast<size_t>(W * H * 3), 0);
    for (int v = 0; v < H; ++v) {
      for (int u = 0; u < W; ++u) {
        double d = 0.0, y = 0.0;
        uint8_t b = 120, g = 60, r = 45;
        if (proj.pixel_to_ground(static_cast<double>(u), static_cast<double>(v), d, y)) {
          if (v >= 390 && v <= 410 && std::abs(y) <= 0.21) {
            b = 40; g = 130; r = 155;  // yellow bar
          } else if (v > 410 && std::abs(y) <= 0.215) {
            b = 150; g = 150; r = 150;  // white approach
          } else if (v >= 372 && v < 390 && std::abs(y) <= 0.24) {
            b = 22; g = 22; r = 22;     // black end line right above yellow
          } else if (v < 372) {
            b = 130; g = 60; r = 40;    // blue mat beyond finish
          }
        }
        const size_t idx = static_cast<size_t>((v * W + u) * 3);
        close_fin[idx + 0] = b;
        close_fin[idx + 1] = g;
        close_fin[idx + 2] = r;
      }
    }
    EdgeYellowCue close_cue{};
    close_cue.detected = true;
    close_cue.d_bumper_m = 0.16;
    close_cue.bbox = {40, 390, W - 80, 20};
    tracker.reset();
    const auto r_cf = tracker.track(
      close_fin.data(), W, H, W * 3, proj, {}, close_cue, {}, 0, false, 0.033);
    CHECK(r_cf.edge_dead_end_ahead);
    CHECK(r_cf.black_yellow_ratio >= 0.60);
  }

  // 8) Deferred finalize_obstacles = false parity test
  {
    EdgeLaneTracker t1;
    EdgeLaneTracker t2;
    const EdgeObstacleBox obs{0.35, 0.48, 0.02, 0.14, false};
    const auto r1 = t1.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {obs}, 0, false, 0.033, true);
    auto r2 = t2.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033, false);
    t2.apply_red_obstacles({obs}, proj, 0.033, r2);
    CHECK(r1.valid && r2.valid);
    CHECK(r1.centerline.size() == r2.centerline.size());
    CHECK(std::abs(r1.kappa_road - r2.kappa_road) < 1e-9);
  }

  // 9) Branch-left (-1) fallback when only right edge is visible -> gentle LEFT arc
  {
    const auto right_only_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      if (y >= -0.215) {
        b = 220; g = 220; r = 220;
      } else if (y >= -0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;
      }
    });
    tracker.reset();
    const auto r_bl = tracker.track(
      right_only_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, -1, false, 0.033);
    CHECK(r_bl.valid);
    CHECK(r_bl.centerline.size() >= 10U);
    CHECK(r_bl.centerline.back().y_m > 0.08);
  }

  // 10) Outer border red cone rejection & active-flag precision
  {
    tracker.reset();
    const EdgeObstacleBox border_cone{0.35, 0.48, +0.205, +0.32, false};
    const auto r_oc = tracker.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {border_cone}, 0, false, 0.033);
    CHECK(r_oc.valid);
    CHECK(!r_oc.has_active_cone);
    CHECK(!r_oc.has_active_no_entry);
    CHECK(std::abs(r_oc.kappa_road) < 0.15);
  }

  // 11) Sharp right curve (left border only): curve-inside cone lock resists 4cm jitter
  {
    const double R_r = 0.70;
    const auto right_curve_left_wall = make_bgr([R_r](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double rho = std::hypot(d, y + R_r);
      if (rho <= R_r + 0.215) {
        b = 220; g = 220; r = 220;
      } else if (rho <= R_r + 0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;
      }
    });
    const double d_c = 0.40;
    const double yc = std::sqrt(std::max(0.0, R_r * R_r - d_c * d_c)) - R_r;
    tracker.reset();
    const EdgeObstacleBox obs1{0.35, 0.47, yc - 0.09, yc + 0.03, false};
    const auto cc1 = tracker.track(
      right_curve_left_wall.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {obs1}, 0, false, 0.033);
    CHECK(cc1.valid);
    CHECK(cc1.has_active_cone);
    double y_at_obs1 = 0.0;
    for (const auto & cp : cc1.centerline) {
      if (std::abs(cp.d_m - d_c) < 0.03) {
        y_at_obs1 = cp.y_m;
      }
    }
    CHECK(y_at_obs1 < yc);  // Passes to right (curve inside) instead of crossing outer left wall

    // Jitter cone 4cm leftward/rightward on frame 2 -> pass-side hysteresis keeps passing right
    const EdgeObstacleBox obs2{0.34, 0.46, yc - 0.13, yc - 0.01, false};
    const auto cc2 = tracker.track(
      right_curve_left_wall.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {obs2}, 0, false, 0.033);
    CHECK(cc2.valid);
    double y_at_obs2 = 0.0;
    for (const auto & cp : cc2.centerline) {
      if (std::abs(cp.d_m - d_c) < 0.03) {
        y_at_obs2 = cp.y_m;
      }
    }
    CHECK(y_at_obs2 < yc - 0.08);
  }

  // 12) Metric Black+Yellow finish check across a 10cm white gap ahead of END wall
  {
    const auto gap_finish_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double ay = std::abs(y);
      if (d >= 0.06 && d <= 0.10 && ay <= 0.20) {
        b = 35; g = 140; r = 165;  // yellow bar at 0.08m
      } else if (d < 0.18 && ay <= 0.215) {
        b = 180; g = 180; r = 180;  // 10cm white gap before black line!
      } else if (d < 0.25 && ay <= 0.24) {
        b = 25; g = 25; r = 25;     // black END border
      } else {
        b = 140; g = 65; r = 40;    // blue mat beyond finish
      }
    });
    double yu_l = 0.0, yv_t = 0.0, yu_r = 0.0, yv_b = 0.0;
    CHECK(proj.ground_to_pixel(0.10, +0.18, yu_l, yv_t));
    CHECK(proj.ground_to_pixel(0.06, -0.18, yu_r, yv_b));
    EdgeYellowCue gap_cue{};
    gap_cue.detected = true;
    gap_cue.d_bumper_m = 0.08;
    gap_cue.bbox = {
      static_cast<int>(std::max(0.0, std::min(yu_l, yu_r))),
      static_cast<int>(std::max(0.0, yv_t)),
      std::max(40, static_cast<int>(std::abs(yu_r - yu_l))),
      std::max(6, static_cast<int>(yv_b - yv_t))};
    tracker.reset();
    const auto r_gap = tracker.track(
      gap_finish_img.data(), W, H, W * 3, proj, {}, gap_cue, {}, 0, false, 0.033);
    CHECK(r_gap.edge_dead_end_ahead);
    CHECK(r_gap.black_yellow_ratio >= 0.40);
  }

  // 13) TrackStateMachine upgrades active yellow stop to permanent_stop when finish confirmed
  {
    line_follower::TrackStateConfig scfg{};
    scfg.yellow_stop_min_time = 0.50;
    scfg.yellow_require_odom_still = true;
    line_follower::TrackStateMachine sm(scfg);
    sm.reset(0.0);
    sm.update_odom(0.0, 0.0);
    const auto e1 = sm.step(true, true, 0.10, false);
    CHECK(e1.yellow_temp_stop);
    CHECK(!e1.yellow_final_stop);
    CHECK(!sm.state().permanent_stop);
    const auto e2 = sm.step(true, true, 0.25, true);
    CHECK(e2.yellow_final_stop);
    CHECK(sm.state().permanent_stop);
    CHECK(sm.step(false, true, 1.50, false).yellow_hold_stop);
  }

  // 14) Anti-glare 3-layer shield: washed-out grey black tape (lum=86) + weak blue mat (B-R=14)
  //     MUST stop edge crawl without false-triggering on an interior blue digit sticker!
  {
    const auto glare_mat_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double ay = std::abs(y);
      if (ay <= 0.215) {
        // Interior blue digit sticker at (d in [0.35, 0.45], y in [-0.04, 0.04])
        if (d >= 0.35 && d <= 0.45 && std::abs(y) <= 0.04) {
          b = 115; g = 75; r = 65;
        } else {
          b = 135; g = 137; r = 135;  // real road luma ~136
        }
      } else if (ay <= 0.245) {
        b = 85; g = 88; r = 86;      // glare-washed grey tape!
      } else {
        b = 115; g = 104; r = 98;    // glare-washed weak blue mat: B-R=17, B-G=11, lum=103!
      }
    });
    tracker.reset();
    const auto r_gl = tracker.track(
      glare_mat_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(r_gl.valid);
    CHECK(r_gl.measured_lane_width_m >= 0.38 && r_gl.measured_lane_width_m <= 0.48);
  }

  // 15) Sharp right curve + red cone inside curve: Frenet bypass MUST NOT flip left (+1.5)!
  {
    const double R_r = 0.65;
    const auto right_curve = make_bgr([R_r](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double rho = std::hypot(d, y + R_r);
      if (std::abs(rho - R_r) <= 0.215) {
        b = 220; g = 220; r = 220;
      } else if (std::abs(rho - R_r) <= 0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;
      }
    });
    const double d_c = 0.42;
    const double yc = std::sqrt(std::max(0.0, R_r * R_r - d_c * d_c)) - R_r;
    // Cone sitting on the right side of the curved corridor (leaving left pass side, yet curved RIGHT!)
    const EdgeObstacleBox obs{0.37, 0.49, yc - 0.16, yc - 0.04, false};
    tracker.reset();
    const auto r_rc = tracker.track(
      right_curve.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {obs}, 0, false, 0.033);
    CHECK(r_rc.valid);
    CHECK(r_rc.has_active_cone);
    // Near point at d=0.20 must STILL track gently right/near zero, NOT violently jerk +0.12 left!
    double y_near = 0.0;
    for (const auto & cp : r_rc.centerline) {
      if (std::abs(cp.d_m - 0.20) < 0.03) { y_near = cp.y_m; }
    }
    CHECK(y_near < 0.06);
  }

  // 16) Spatial obs/digit coexistence + blind-zone digit plateau hold + Fork 2-stage capture
  {
    BevDwaConfig cfg{};
    cfg.track_mode = "fork";
    cfg.steering_controller_mode = "edge_arc";
    cfg.digit_min_confirm_obs = 2;
    cfg.digit_commit_dist_m = 0.55;
    cfg.digit_pass_hold_m = 0.18;
    cfg.digit_plateau_half_len_m = 0.12;
    cfg.obs_digit_sep_m = 0.15;
    cfg.enable_fork_digit_capture = true;
    cfg.fork_digit_overshoot_m = 0.06;
    auto planner_ptr = std::make_unique<BevDwaPlanner>(cfg);
    BevDwaPlanner & pl = *planner_ptr;
    pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.0, 0.0});

    // Edge result with a FAR red cone at d=0.70m and a NEAR digit at d=0.28m, y=+0.09m
    tracker.reset();
    const EdgeObstacleBox far_cone{0.66, 0.78, -0.10, +0.02, false};
    const auto e_far = tracker.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {far_cone}, 0, false, 0.033);
    CHECK(e_far.has_active_cone);
    GroundDetection near_dig{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.28, +0.09, 0.04, 0.04, 1, 0.1};
    line_follower::BevDwaPlanResult pr{};
    for (int f = 1; f <= 3; ++f) {
      pr = pl.step_edge_arc(
        e_far, e_far.has_active_cone, false,
        VehiclePose2D{true, 0.02 * f, 0.0, 0.0, 0.30, 0.0, 0.05 * f},
        {near_dig}, false, false, 0.0, 1e9, false, 0.05 * f);
      near_dig.d_bumper_m -= 0.02;
    }
    // Far cone at d=0.66m MUST NOT cancel near digit at d=0.24m!
    CHECK(pr.digit_target_active);
    CHECK(pr.target_digit == 8);
    CHECK(pr.lookahead_y_m > 0.03);

    // Move past digit (now at d=-0.06m inside front blind zone, no YOLO detection) -> STILL holds!
    const auto e_clean = tracker.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    const auto pr_hold = pl.step_edge_arc(
      e_clean, false, false,
      VehiclePose2D{true, 0.34, 0.0, 0.0, 0.30, 0.0, 0.30},
      {}, false, false, 0.0, 1e9, false, 0.30);
    CHECK(pr_hold.digit_target_active);

    // Fork 2-stage digit capture: win right digit 5 at (d=0.30m, y=-0.09m)
    pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    GroundDetection fd4{SemanticObjectType::BONUS_DIGIT, 4, 0.90, 0.30, +0.11, 0.04, 0.04, 1, 1.0};
    GroundDetection fd5{SemanticObjectType::BONUS_DIGIT, 5, 0.90, 0.30, -0.09, 0.04, 0.04, 2, 1.0};
    pl.notify_yellow_stop_triggered(0.5);
    pl.update_fork_votes({fd4, fd5}, true);
    pl.update_fork_votes({fd4, fd5}, true);
    CHECK(pl.finalize_fork_decision() == +1);
    // Stage 1: active_branch_bias() stays 0 while car rolls over digit 5!
    CHECK(pl.active_branch_bias() == 0);
    const auto fk1 = pl.step_edge_arc(
      e_clean, false, false, VehiclePose2D{true, 0.15, 0.0, 0.0, 0.25, 0.0, 1.2},
      {}, false, false, 0.0, 1e9, false, 1.2);
    CHECK(fk1.fork_digit_capture_active);
    CHECK(fk1.mode_tag == "edge_fork_dig");
    // Roll past digit + overshoot (0.15 + 0.25 = 0.40m -> past d=0.30 + 0.06m overshoot) -> releases Stage 2!
    const auto fk2 = pl.step_edge_arc(
      e_clean, false, false, VehiclePose2D{true, 0.40, 0.0, 0.0, 0.25, 0.0, 1.4},
      {}, false, false, 0.0, 1e9, false, 1.4);
    CHECK(!fk2.fork_digit_capture_active);
    CHECK(pl.active_branch_bias() == +1);
  }

  // 17) Upgraded reverse escape: lost_escape_sec trigger, early exit on 3 clear frames, arc reset
  {
    BevDwaConfig ecfg{};
    ecfg.enable_anti_stall_escape = true;
    ecfg.lost_escape_sec = 0.50;
    ecfg.escape_min_dur_sec = 0.40;
    ecfg.escape_reverse_dur_sec = 1.45;
    ecfg.escape_reverse_speed_mps = 0.22;
    ecfg.max_escape_retries = 3;
    ecfg.escape_reset_arc_m = 0.60;
    auto ep_ptr = std::make_unique<BevDwaPlanner>(ecfg);
    BevDwaPlanner & ep = *ep_ptr;
    ep.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    line_follower::EdgeLaneResult lost_edge{};
    lost_edge.valid = false;
    line_follower::BevDwaPlanResult er{};
    double t = 0.0;
    for (int i = 1; i <= 7; ++i) {
      t = 0.1 * i;
      er = ep.step_edge_arc(
        lost_edge, false, false, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(er.escape_active);
    CHECK(er.linear_speed_mps < -0.15);
    CHECK(er.escape_retries_used == 1);

    // Regain valid lane after min_dur -> 3 clear frames triggers early stop of reverse!
    tracker.reset();
    const auto e_clean = tracker.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    for (int i = 1; i <= 6; ++i) {
      t += 0.1;
      er = ep.step_edge_arc(
        e_clean, false, false, VehiclePose2D{true, 0.0, 0.0, 0.0, -0.20, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(!er.escape_active);
    CHECK(er.linear_speed_mps > 0.0);
    // Drive 0.70m clean -> resets escape_retries_used back to 0!
    for (int i = 1; i <= 7; ++i) {
      t += 0.1;
      er = ep.step_edge_arc(
        e_clean, false, false, VehiclePose2D{true, 0.11 * i, 0.0, 0.0, 0.30, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(er.escape_retries_used == 0);
  }

  // 18) Rear-axle Pure Pursuit curvature precision & clamped IMU damping
  {
    line_follower::EdgeLaneResult offset_lane{};
    offset_lane.valid = true;
    offset_lane.measured_lane_width_m = 0.43;
    offset_lane.straight_free_len_m = 0.85;
    for (double d = 0.04; d <= 0.84 + 1e-6; d += 0.025) {
      line_follower::EdgeCenterPoint pt{};
      pt.s_m = d - 0.04;
      pt.d_m = d;
      pt.y_m = 0.05;  // 5 cm left offset on straight
      pt.y_raw_left = +0.215;
      pt.y_raw_right = -0.215;
      pt.y_safe_left = +0.10;
      pt.y_safe_right = -0.10;
      offset_lane.centerline.push_back(pt);
      line_follower::BevCorridorSlice sl{};
      sl.d_m = d;
      sl.valid = true;
      sl.y_raw_left = +0.215;
      sl.y_raw_right = -0.215;
      sl.y_safe_left = +0.10;
      sl.y_safe_right = -0.10;
      sl.y_target = 0.05;
      offset_lane.corridor_slices.push_back(sl);
    }
    BevDwaConfig rcfg{};
    rcfg.steering_controller_mode = "edge_arc";
    rcfg.rear_axle_to_bumper_m = 0.18;
    rcfg.pp_lookahead_base_m = 0.22;
    rcfg.pp_lookahead_min_m = 0.20;
    rcfg.imu_yaw_kp = 0.0;
    auto rp = std::make_unique<BevDwaPlanner>(rcfg);
    rp->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});
    const auto res_lat = rp->step_edge_arc(
      offset_lane, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.20, 0.0, 0.05},
      {}, false, false, 0.0, 1e9, false, 0.05);
    // With rear axle dx = tx + L_r ~ 0.26 + 0.18 = 0.44m, 2*0.05/0.44^2 ~ 0.51 (NEVER saturating!)
    CHECK(res_lat.chosen_kappa > 0.25 && res_lat.chosen_kappa < 0.90);
    CHECK(std::abs(res_lat.yaw_rate_rps - res_lat.linear_speed_mps * res_lat.chosen_kappa) < 0.08);
  }

  // 19) Digit blind-zone plateau covers Ld, preserves relaxed border margin, and Fork Stage-1 works under yellow_ahead
  {
    line_follower::EdgeLaneResult edge_st{};
    edge_st.valid = true;
    edge_st.measured_lane_width_m = 0.43;
    edge_st.straight_free_len_m = 0.85;
    for (double d = 0.04; d <= 0.84 + 1e-6; d += 0.02) {
      line_follower::EdgeCenterPoint pt{};
      pt.s_m = d - 0.04;
      pt.d_m = d;
      pt.y_m = 0.0;
      pt.y_raw_left = +0.215;
      pt.y_raw_right = -0.215;
      pt.y_safe_left = +0.10;
      pt.y_safe_right = -0.10;
      edge_st.centerline.push_back(pt);
      line_follower::BevCorridorSlice sl{};
      sl.d_m = d;
      sl.valid = true;
      sl.y_raw_left = +0.215;
      sl.y_raw_right = -0.215;
      sl.y_safe_left = +0.10;
      sl.y_safe_right = -0.10;
      sl.y_target = 0.0;
      edge_st.corridor_slices.push_back(sl);
    }

    BevDwaConfig dcfg{};
    dcfg.steering_controller_mode = "edge_arc";
    dcfg.digit_min_confirm_obs = 2;
    dcfg.digit_commit_dist_m = 0.50;
    dcfg.digit_pass_hold_m = 0.18;
    dcfg.digit_plateau_half_len_m = 0.12;
    dcfg.digit_border_margin_m = 0.015;
    dcfg.max_digit_lateral_shift_m = 0.12;
    dcfg.pp_lookahead_base_m = 0.22;
    dcfg.pp_lookahead_min_m = 0.20;
    auto dp = std::make_unique<BevDwaPlanner>(dcfg);
    dp->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});

    // Approach near-edge digit (+0.105m -> requires digit_border_margin_m=0.015m so smooth doesn't clamp back to 0.10)
    GroundDetection gd{SemanticObjectType::BONUS_DIGIT, 8, 0.92, 0.30, +0.105, 0.04, 0.04, 1, 0.05};
    for (int f = 1; f <= 3; ++f) {
      dp->step_edge_arc(
        edge_st, false, false, VehiclePose2D{true, 0.03 * f, 0.0, 0.0, 0.20, 0.0, 0.05 * f},
        {gd}, false, false, 0.0, 1e9, false, 0.05 * f);
      gd.d_bumper_m -= 0.03;
    }
    // Roll until digit sits at d = -0.10m underneath car nose (no YOLO detection!) -> Ld~0.26m must STILL stay biased > +0.08m!
    const auto r_blind = dp->step_edge_arc(
      edge_st, false, false, VehiclePose2D{true, 0.40, 0.0, 0.0, 0.20, 0.0, 0.40},
      {}, false, false, 0.0, 1e9, false, 0.40);
    CHECK(r_blind.digit_target_active);
    CHECK(r_blind.lookahead_y_m > 0.085);

    // Fork Stage-1 capture MUST remain active even when yellow_ahead is still true at yellow stop departure!
    dp->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    GroundDetection fk4{SemanticObjectType::BONUS_DIGIT, 4, 0.90, 0.34, +0.18, 0.04, 0.04, 1, 1.0};
    GroundDetection fk5{SemanticObjectType::BONUS_DIGIT, 5, 0.90, 0.34, -0.18, 0.04, 0.04, 2, 1.0};
    dp->notify_yellow_stop_triggered(0.5);
    dp->update_fork_votes({fk4, fk5}, true);
    dp->update_fork_votes({fk4, fk5}, true);
    CHECK(dp->finalize_fork_decision() == +1);
    const auto fk_yel = dp->step_edge_arc(
      edge_st, false, false, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.18, 0.0, 1.1},
      {}, true, true, 0.04, 1e9, false, 1.1);
    CHECK(fk_yel.fork_digit_capture_active);
    CHECK(fk_yel.digit_target_active);
    CHECK(fk_yel.lookahead_y_m < -0.05);  // wide-throat shift allowed beyond 0.12m toward right digit!
  }

  // 20) Raw IMU gyro-Z heading + Edge-Arc roundabout anti-reverse compass + compass reverse escape
  {
    BevDwaConfig rcfg{};
    rcfg.track_mode = "roundabout";
    rcfg.steering_controller_mode = "edge_arc";
    rcfg.lost_escape_sec = 0.25;
    auto rp = std::make_unique<BevDwaPlanner>(rcfg);
    // Calibrate standstill zero-bias from raw IMU gyro-Z even when odom angular_w == 0
    line_follower::EdgeLaneResult rb_lane{};
    rb_lane.valid = true;
    rb_lane.measured_lane_width_m = 0.72;
    rb_lane.straight_free_len_m = 0.65;
    rb_lane.left_branch_open = true;
    rb_lane.right_branch_open = true;
    for (double d = 0.04; d <= 0.70; d += 0.025) {
      line_follower::EdgeCenterPoint pt{d - 0.04, d, 0.0, +0.215, -0.215, +0.10, -0.10};
      rb_lane.centerline.push_back(pt);
      line_follower::BevCorridorSlice sl{d, -0.215, +0.215, -0.10, +0.10, 0.0, true};
      rb_lane.corridor_slices.push_back(sl);
    }

    VehiclePose2D p0{};
    p0.valid = true;
    p0.has_raw_imu_gyro = true;
    p0.raw_imu_gyro_z = 0.01;
    rp->reset(0.0, p0);
    for (int i = 0; i < 16; ++i) {
      rp->update_standstill_check_from_edge(rb_lane, p0);
    }

    // Trigger RB1_ACTIVE via yellow stop votes
    GroundDetection r_l{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.35, +0.14, 0.04, 0.04, 1, 1.0};
    GroundDetection r_r{SemanticObjectType::BONUS_DIGIT, 3, 0.90, 0.35, -0.14, 0.04, 0.04, 2, 1.0};
    rp->notify_yellow_stop_triggered(0.5);
    rp->update_fork_votes({r_l, r_r}, true);
    rp->update_fork_votes({r_l, r_r}, true);
    rp->finalize_fork_decision();

    // Rotate 180 deg via raw IMU gyro-Z ONLY (even while EKF pose.yaw stays 0 and odom angular_w == 0!)
    double t = 1.0;
    line_follower::BevDwaPlanResult res_rb{};
    for (int i = 1; i <= 15; ++i) {
      t += 0.1;
      VehiclePose2D p{};
      p.valid = true;
      p.x = 0.2 * i * 0.1;
      p.linear_v = 0.20;
      p.yaw = 0.0;         // frozen/bad EKF yaw ignored!
      p.angular_w = 0.0;
      p.has_raw_imu_gyro = true;
      p.raw_imu_gyro_z = +2.10;  // +0.209 rad/step * 15 ~= +3.13 rad (~180 deg backward!)
      res_rb = rp->step_edge_arc(rb_lane, false, false, p, {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(std::abs(rp->rel_yaw_rad()) > 2.1);  // Compass tracked ~+180 deg from raw gyro-Z!
    // Facing reverse_yaw (pi) inside RB1_ACTIVE -> anti-reverse guard MUST force turning toward goal!
    CHECK(std::abs(res_rb.chosen_kappa) >= 0.85);

    // Trigger lost-line escape while facing wrong way in RB1 -> reverse escape steers nose back toward goal!
    line_follower::EdgeLaneResult lost_rb{};
    lost_rb.valid = false;
    line_follower::BevDwaPlanResult esc_res{};
    for (int i = 1; i <= 4; ++i) {
      t += 0.1;
      VehiclePose2D p{};
      p.valid = true;
      p.linear_v = 0.0;
      p.has_raw_imu_gyro = true;
      p.raw_imu_gyro_z = 0.01;
      esc_res = rp->step_edge_arc(lost_rb, false, false, p, {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(esc_res.escape_active);
    CHECK(esc_res.linear_speed_mps < -0.15);
  }

  // 21) Dual-zone kappa_near / kappa_far scout & clean kappa_road immune to red cone bypass
  {
    const auto bend_ahead_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      double yc = 0.0;
      if (d > 0.50) {
        const double R = 0.52;
        const double dd = d - 0.50;
        if (dd < R) {
          yc = R - std::sqrt(std::max(0.0, R * R - dd * dd));
        } else {
          yc = R;
        }
      }
      const double ay = std::abs(y - yc);
      if (ay <= 0.215) {
        b = 225; g = 225; r = 225;
      } else if (ay <= 0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;
      }
    });
    EdgeLaneTracker bt;
    const auto rbend = bt.track(
      bend_ahead_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(rbend.valid);
    CHECK(rbend.kappa_far > 0.55);
    CHECK(std::abs(rbend.kappa_near) < 0.65);
    CHECK(rbend.kappa_far > rbend.kappa_near + 0.25);

    EdgeLaneTracker ct;
    line_follower::EdgeObstacleBox cone{0.34, 0.48, -0.14, +0.02, false, false, 0};
    const auto rc_bypass = ct.track(
      straight_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {cone}, 0, false, 0.033);
    CHECK(rc_bypass.valid);
    CHECK(rc_bypass.has_active_cone);
    CHECK(std::abs(rc_bypass.kappa_road) < 0.15);
  }

  // 22) Non-blue colored/textured interior digit sticker traversal without YOLO exempt box
  {
    const auto green_dig_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double ay = std::abs(y);
      if (ay <= 0.215) {
        if (d >= 0.30 && d <= 0.40 && y >= -0.05 && y <= 0.05) {
          b = 42; g = 115; r = 38;  // Green dark textured sticker on road
        } else {
          b = 225; g = 225; r = 225;
        }
      } else if (ay <= 0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;
      }
    });
    EdgeLaneTracker gt;
    const auto rg = gt.track(
      green_dig_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(rg.valid);
    CHECK(std::abs(rg.measured_lane_width_m - 0.430) < 0.045);
    CHECK(std::abs(rg.lat_err_m) < 0.04);
  }

  // 23) Rear-axle FIFO obstacle queue, clipped-border guard, curve-cone turning preservation, and rear-wheel pop
  {
    BevDwaConfig ocfg{};
    ocfg.steering_controller_mode = "edge_arc";
    ocfg.rear_axle_to_bumper_m = 0.18;
    ocfg.car_width_m = 0.191;
    BevDwaPlanner op(ocfg);
    op.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});

    line_follower::EdgeObstacleBox cone{0.34, 0.48, +0.02, +0.16, false, false, 0};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D p{true, 0.02 * f, 0.0, 0.0, 0.25, 0.0, 0.05 * f};
      op.begin_edge_frame(p, 0.05 * f);
      op.update_ego_obstacle_queue({cone}, 0.0, rs);
      cone.d_min -= 0.02;
      cone.d_max -= 0.02;
      op.step_edge_arc(rs, true, false, p, {}, false, false, 0.0, 1e9, false, 0.05 * f);
    }
    const auto q1 = op.active_ego_obstacles();
    CHECK(q1.size() == 1U);
    CHECK(q1[0].forced_pass_side == -1);  // Cone on LEFT (+0.09) -> pass RIGHT (-1)

    // Move into close/clipped zone with bogus clipped detection -> FIFO prediction keeps cone pose
    // and rejects clipped noise! Also verify a tight right-curve bypass preserves strong right turn (< -0.90).
    VehiclePose2D p_close{true, 0.28, 0.0, 0.0, 0.25, 0.0, 0.20};
    op.begin_edge_frame(p_close, 0.20);
    line_follower::EdgeObstacleBox clipped_cone{-0.01, 0.08, -0.15, -0.05, false, true, 0};
    op.update_ego_obstacle_queue({clipped_cone}, 0.0, rs);
    const auto q_close = op.active_ego_obstacles();
    CHECK(q_close.size() == 1U);
    CHECK(q_close[0].y_max > 0.05);  // kept predicted LEFT y, ignored clipped RIGHT noise!

    // Sharp R=0.55m right curve with outer-left cone bypass: MUST keep turning right sharply (not clamped at -0.25!)
    line_follower::EdgeLaneResult rcurve{};
    rcurve.valid = true;
    rcurve.measured_lane_width_m = 0.43;
    rcurve.far_lane_width_m = 0.43;
    rcurve.straight_free_len_m = 0.40;
    const double R_rc = 0.55;
    rcurve.kappa_near = -1.0 / R_rc;
    rcurve.kappa_far = -1.0 / R_rc;
    rcurve.kappa_road = -1.0 / R_rc;
    rcurve.has_active_cone = true;
    rcurve.nearest_obs_d_min_m = 0.14;
    rcurve.nearest_obs_d_max_m = 0.28;
    for (double d = 0.04; d <= 0.72 + 1e-6; d += 0.025) {
      const double y_base = -(R_rc - std::sqrt(std::max(0.0, R_rc * R_rc - d * d)));
      const double y_curve = y_base - 0.03;  // slightly right-bypassing outer cone on the bend
      line_follower::EdgeCenterPoint pt{};
      pt.s_m = d - 0.04;
      pt.d_m = d;
      pt.y_m = y_curve;
      pt.y_raw_left = y_base + 0.215;
      pt.y_raw_right = y_base - 0.215;
      pt.y_safe_left = y_base + 0.10;
      pt.y_safe_right = y_base - 0.10;
      rcurve.centerline.push_back(pt);
      line_follower::BevCorridorSlice sl{d, pt.y_raw_right, pt.y_raw_left, pt.y_safe_right, pt.y_safe_left, y_curve, true};
      rcurve.corridor_slices.push_back(sl);
    }
    const auto r_curve_cone = op.step_edge_arc(
      rcurve, true, false, p_close, {}, false, false, 0.0, 1e9, false, 0.20);
    CHECK(r_curve_cone.chosen_kappa < -0.90);

    // Drive past rear wheels (extra +0.42m forward) -> cone pops cleanly out of FIFO queue!
    double t = 0.20;
    for (int f = 1; f <= 8; ++f) {
      t += 0.08;
      VehiclePose2D pf{true, 0.28 + 0.06 * f, 0.0, 0.0, 0.25, 0.0, t};
      op.begin_edge_frame(pf, t);
      op.update_ego_obstacle_queue({}, 0.0, rs);
      op.step_edge_arc(rs, false, false, pf, {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(op.active_ego_obstacles().empty());
  }

  // 24) 10cm twin handwritten digits anti-merge, anti-hesitation lock & YOLO det_age_sec compensation
  {
    BevDwaConfig dcfg{};
    dcfg.steering_controller_mode = "edge_arc";
    dcfg.digit_min_confirm_obs = 2;
    dcfg.digit_commit_dist_m = 0.48;
    BevDwaPlanner dp(dcfg);
    dp.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});

    // Lock onto left '3' (+0.055m) across two frames at d=0.35->0.33 while right '6' (-0.055m, 11cm away) flashes once late
    GroundDetection d3{SemanticObjectType::BONUS_DIGIT, 3, 0.85, 0.35, +0.055, 0.04, 0.04, 1, 0.05};
    dp.step_edge_arc(rs, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.22, 0.0, 0.05}, {d3}, false, false, 0.0, 1e9, false, 0.05);
    d3.d_bumper_m = 0.33;
    const auto r_lock = dp.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.04, 0.0, 0.0, 0.22, 0.0, 0.10}, {d3}, false, false, 0.0, 1e9, false, 0.10, 0.12);
    CHECK(r_lock.digit_target_active);
    CHECK(r_lock.target_digit == 3);

    GroundDetection d6{SemanticObjectType::BONUS_DIGIT, 6, 0.85, 0.31, -0.055, 0.04, 0.04, 2, 0.15};
    d3.d_bumper_m = 0.31;
    const auto r_hold = dp.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.06, 0.0, 0.0, 0.22, 0.0, 0.15}, {d3, d6}, false, false, 0.0, 1e9, false, 0.15, 0.12);
    CHECK(r_hold.digit_target_active);
    CHECK(r_hold.target_digit == 3);  // Anti-hesitation lock refuses last-second jump!
  }

  // 25) No-yellow fork/roundabout far-width scout + RB1 Stage-1 survival under short straight view
  {
    BevDwaConfig rb_cfg{};
    rb_cfg.track_mode = "roundabout";
    rb_cfg.steering_controller_mode = "edge_arc";
    rb_cfg.fork_min_votes = 2;
    BevDwaPlanner rbp(rb_cfg);
    rbp.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0});

    line_follower::EdgeLaneResult rb_throat = rs;
    rb_throat.measured_lane_width_m = 0.43;
    rb_throat.far_lane_width_m = 0.68;
    rb_throat.straight_free_len_m = 0.22;  // Island ahead!
    GroundDetection rb8{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.52, +0.15, 0.04, 0.04, 1, 0.05};
    GroundDetection rb3{SemanticObjectType::BONUS_DIGIT, 3, 0.90, 0.52, -0.15, 0.04, 0.04, 2, 0.05};

    line_follower::BevDwaPlanResult res_scout{};
    for (int f = 1; f <= 3; ++f) {
      res_scout = rbp.step_edge_arc(
        rb_throat, false, false, VehiclePose2D{true, 0.02 * f, 0.0, 0.0, 0.22, 0.0, 0.05 * f},
        {rb8, rb3}, false, false, 0.0, 1e9, false, 0.05 * f);
      if (f == 1) {
        CHECK(res_scout.speed_cap_mps <= 0.225);  // Slows down proactively when scouting no-yellow split!
      }
      rb8.d_bumper_m -= 0.02;
      rb3.d_bumper_m -= 0.02;
    }
    CHECK(rbp.phase() == line_follower::TopologyPhase::RB1_ACTIVE);
    CHECK(res_scout.committed_branch == -1);
    CHECK(res_scout.fork_digit_capture_active);  // Survives short straight_free_len_m = 0.22m!
  }

  // 26) Dead-end yellow white-gap truncation (zero left turn) & cmd_speed_arc fallback
  {
    const auto deadend_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double ay = std::abs(y);
      if (d <= 0.34) {
        if (ay <= 0.215) { b = 225; g = 225; r = 225; }
        else if (ay <= 0.245) { b = 25; g = 25; r = 25; }
        else { b = 175; g = 55; r = 20; }
      } else if (d <= 0.39) {
        if (ay <= 0.215) { b = 25; g = 215; r = 225; }  // yellow finish strip
        else { b = 175; g = 55; r = 20; }
      } else if (d <= 0.47 && y >= 0.04 && y <= 0.215) {
        b = 225; g = 225; r = 225;  // asymmetric white gap past yellow only on left!
      } else {
        b = 175; g = 55; r = 20;    // END blue/dark finish wall
      }
    });
    double u_yl = 0.0, v_yl = 0.0, u_yr = 0.0, v_yr = 0.0;
    proj.ground_to_pixel(0.39, +0.18, u_yl, v_yl);
    proj.ground_to_pixel(0.34, -0.18, u_yr, v_yr);
    const int bx = static_cast<int>(std::round(std::min(u_yl, u_yr)));
    const int bw = std::max(20, static_cast<int>(std::round(std::abs(u_yr - u_yl))));
    const int by = static_cast<int>(std::round(std::min(v_yl, v_yr)));
    const int bh = std::max(4, static_cast<int>(std::round(std::abs(v_yr - v_yl))));
    EdgeLaneTracker det;
    auto r_de = det.track(
      deadend_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033, false);
    EdgeYellowCue ycue{true, line_follower::EdgeImgBox{bx, by, bw, bh}, 0.34};
    det.evaluate_and_truncate_dead_end_yellow(
      deadend_img.data(), W, H, W * 3, ycue, proj, r_de);
    CHECK(r_de.edge_dead_end_ahead);
    CHECK(std::abs(r_de.centerline.back().y_m) < 0.06);

    BevDwaPlanner ap(bcfg);
    ap.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    for (int i = 1; i <= 10; ++i) {
      VehiclePose2D pf{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1 * i};
      ap.step_edge_arc(rs, false, false, pf, {}, false, false, 0.0, 1e9, false, 0.1 * i);
    }
    CHECK(ap.cmd_speed_arc_m() > 0.20);
  }

  // 27) Tight-curve non-understeer (R=0.45m -> k>1.75) & angled-exit heading recovery (214115 f=82)
  {
    BevDwaConfig ucfg{};
    ucfg.steering_controller_mode = "edge_arc";
    ucfg.cruise_speed_mps = 0.42;
    ucfg.edge_max_dk_rate = 30.0;
    BevDwaPlanner up(ucfg);
    up.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    const auto rc_res = up.step_edge_arc(
      rc, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.10},
      {}, false, false, 0.0, 1e9, false, 0.10);
    CHECK(rc_res.has_feasible_arc);
    CHECK(rc_res.chosen_kappa > 1.75);

    // Angled exit scenario: car angled +25 deg LEFT toward left black border (road tangent -25 deg)
    // while near point is still +0.02m left -> MUST steer RIGHT (< -0.45), NOT left!
    line_follower::EdgeLaneResult exit_lane{};
    exit_lane.valid = true;
    exit_lane.measured_lane_width_m = 0.43;
    exit_lane.far_lane_width_m = 0.43;
    exit_lane.straight_free_len_m = 0.50;
    const double slope = std::tan(-0.436);  // -25 deg
    for (double d = 0.04; d <= 0.74; d += 0.025) {
      const double ym = 0.02 + slope * (d - 0.12);
      exit_lane.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.04, d, ym, ym + 0.215, ym - 0.215, ym + 0.10, ym - 0.10});
      exit_lane.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, ym - 0.215, ym + 0.215, ym - 0.10, ym + 0.10, ym, true});
    }
    up.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    const auto exit_res = up.step_edge_arc(
      exit_lane, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.10},
      {}, false, false, 0.0, 1e9, false, 0.10);
    CHECK(exit_res.chosen_kappa < -0.45);
  }

  // 28) Paired straight digits on CRUISE_START must NOT trigger fork scout, and glare/far-curve flickers keep lock
  {
    BevDwaConfig pcfg28{};
    pcfg28.track_mode = "fork";
    pcfg28.steering_controller_mode = "edge_arc";
    pcfg28.digit_min_confirm_obs = 2;
    pcfg28.digit_commit_dist_m = 0.48;
    pcfg28.digit_max_kappa = 2.00;
    BevDwaPlanner p28(pcfg28);
    p28.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});

    line_follower::EdgeLaneResult narrow_st = rs;
    narrow_st.measured_lane_width_m = 0.43;
    narrow_st.far_lane_width_m = 0.43;
    narrow_st.left_branch_open = false;
    narrow_st.right_branch_open = false;

    GroundDetection d3{SemanticObjectType::BONUS_DIGIT, 3, 0.92, 0.42, +0.08, 0.04, 0.04, 1, 0.05};
    GroundDetection d8{SemanticObjectType::BONUS_DIGIT, 8, 0.94, 0.42, -0.08, 0.04, 0.04, 2, 0.05};
    line_follower::BevDwaPlanResult r28{};
    for (int f = 1; f <= 3; ++f) {
      r28 = p28.step_edge_arc(
        narrow_st, false, false, VehiclePose2D{true, 0.02 * f, 0.0, 0.0, 0.22, 0.0, 0.05 * f},
        {d3, d8}, false, false, 0.0, 1e9, false, 0.05 * f);
      d3.d_bumper_m -= 0.02;
      d8.d_bumper_m -= 0.02;
    }
    CHECK(p28.phase() == line_follower::TopologyPhase::CRUISE_START);
    CHECK(r28.digit_target_active);
    CHECK(r28.target_digit == 8);
    CHECK(r28.chosen_kappa < -0.35);

    // 1-frame far curve / glare width flicker must NOT clear straight digit slots!
    line_follower::EdgeLaneResult glare_far = narrow_st;
    glare_far.measured_lane_width_m = 0.62;
    glare_far.kappa_near = 0.05;
    glare_far.kappa_far = -2.20;
    p28.step_edge_arc(
      glare_far, false, false, VehiclePose2D{true, 0.08, 0.0, 0.0, 0.20, 0.0, 0.20},
      {}, false, false, 0.0, 1e9, false, 0.20, 0.0, false);

    // Back to normal straight with far curve still visible ahead -> digit 8 stays locked!
    line_follower::EdgeLaneResult near_st_far_curve = narrow_st;
    near_st_far_curve.kappa_near = 0.04;
    near_st_far_curve.kappa_far = -2.20;
    const auto r_rec = p28.step_edge_arc(
      near_st_far_curve, false, false, VehiclePose2D{true, 0.10, 0.0, 0.0, 0.20, 0.0, 0.25},
      {d3, d8}, false, false, 0.0, 1e9, false, 0.25);
    CHECK(r_rec.digit_target_active);
    CHECK(r_rec.target_digit == 8);
  }

  // 29) Yellow bar directly before a sharp right curve is NOT flagged as DEAD_END / FINISH
  {
    const auto bend_yel_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      double yc = 0.0;
      if (d > 0.34) {
        const double Rb = 0.55;
        const double dd = d - 0.34;
        yc = (dd < Rb) ? -(Rb - std::sqrt(std::max(0.0, Rb * Rb - dd * dd))) : -Rb;
      }
      const double ay = std::abs(y - yc);
      if (d >= 0.29 && d <= 0.33 && ay <= 0.20) {
        b = 25; g = 215; r = 225;  // yellow bar before right curve
      } else if (ay <= 0.215) {
        b = 225; g = 225; r = 225;  // white lane curving right
      } else if (ay <= 0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;    // blue mat straight ahead at y=0 beyond curve
      }
    });
    double u_l = 0.0, v_l = 0.0, u_r = 0.0, v_r = 0.0;
    proj.ground_to_pixel(0.33, +0.18, u_l, v_l);
    proj.ground_to_pixel(0.29, -0.18, u_r, v_r);
    EdgeYellowCue bend_cue{
      true,
      line_follower::EdgeImgBox{
        static_cast<int>(std::round(std::min(u_l, u_r))),
        static_cast<int>(std::round(std::min(v_l, v_r))),
        std::max(20, static_cast<int>(std::round(std::abs(u_r - u_l)))),
        std::max(4, static_cast<int>(std::round(std::abs(v_r - v_l))))},
      0.29};
    EdgeLaneTracker bt_yel;
    auto r_by = bt_yel.track(
      bend_yel_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033, false);
    bt_yel.evaluate_and_truncate_dead_end_yellow(
      bend_yel_img.data(), W, H, W * 3, bend_cue, proj, r_by);
    CHECK(!r_by.edge_dead_end_ahead);
    CHECK(r_by.centerline.back().d_m > 0.60);
  }

  // 30) Mid-range adaptive pass_side + <0.38m lock, decay_fork_votes, and non-YOLO packet survival
  {
    BevDwaConfig p30cfg{};
    p30cfg.steering_controller_mode = "edge_arc";
    p30cfg.fork_min_votes = 2;
    BevDwaPlanner p30(p30cfg);
    p30.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});

    // At d=0.62m noisy cone reads y=+0.05 (gap_L < gap_R -> -1 RIGHT), then at d=0.44m clearly on right side (gap_L > gap_R -> +1 LEFT)
    line_follower::EdgeObstacleBox far_noisy{0.56, 0.68, -0.02, +0.12, false, false, 0};
    VehiclePose2D p_a{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.05};
    p30.begin_edge_frame(p_a, 0.05);
    p30.update_ego_obstacle_queue({far_noisy}, 0.0, rs);
    CHECK(p30.active_ego_obstacles()[0].forced_pass_side == -1);

    for (int f = 1; f <= 3; ++f) {
      const double dm = 0.54 - 0.04 * (f - 1);
      line_follower::EdgeObstacleBox mid_clear{dm - 0.06, dm + 0.06, -0.15, -0.01, false, false, 0};
      VehiclePose2D p_b{true, 0.02 + 0.04 * f, 0.0, 0.0, 0.25, 0.0, 0.05 + 0.05 * f};
      p30.begin_edge_frame(p_b, 0.05 + 0.05 * f);
      p30.update_ego_obstacle_queue({mid_clear}, 0.0, rs);
    }
    CHECK(p30.active_ego_obstacles()[0].forced_pass_side == +1);  // Adapted cleanly before <0.38m!

    // Lock permanently once < 0.38m & confirmed
    line_follower::EdgeObstacleBox close_shift{0.22, 0.34, +0.02, +0.14, false, false, 0};
    VehiclePose2D p_c{true, 0.20, 0.0, 0.0, 0.25, 0.0, 0.20};
    p30.begin_edge_frame(p_c, 0.20);
    p30.update_ego_obstacle_queue({close_shift}, 0.0, rs);
    CHECK(p30.active_ego_obstacles()[0].forced_pass_side == +1);  // Locked <0.38m!

    // decay_fork_votes keeps fresh approach votes, clears stale >0.80m votes
    p30.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    GroundDetection fl{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.35, +0.15, 0.04, 0.04, 1, 0.1};
    GroundDetection fr{SemanticObjectType::BONUS_DIGIT, 3, 0.90, 0.35, -0.15, 0.04, 0.04, 2, 0.1};
    p30.update_fork_votes({fl, fr}, false);
    p30.update_fork_votes({fl, fr}, false);
    p30.decay_fork_votes(0.35);
    CHECK(p30.finalize_fork_decision() == -1);

    // 15 camera frames with has_new_det_packet=false must NOT expire an unlocked straight digit!
    p30.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});
    GroundDetection d_s{SemanticObjectType::BONUS_DIGIT, 7, 0.90, 0.44, +0.09, 0.04, 0.04, 1, 0.05};
    p30.step_edge_arc(rs, false, false, VehiclePose2D{true, 0.01, 0.0, 0.0, 0.20, 0.0, 0.05},
      {d_s}, false, false, 0.0, 1e9, false, 0.05, 0.0, true);
    for (int k = 1; k <= 15; ++k) {
      p30.step_edge_arc(rs, false, false, VehiclePose2D{true, 0.01 + 0.005 * k, 0.0, 0.0, 0.20, 0.0, 0.05 + 0.02 * k},
        {}, false, false, 0.0, 1e9, false, 0.05 + 0.02 * k, 0.0, false);
    }
    const auto r_surv = p30.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.09, 0.0, 0.0, 0.20, 0.0, 0.40},
      {GroundDetection{SemanticObjectType::BONUS_DIGIT, 7, 0.90, 0.35, +0.09, 0.04, 0.04, 1, 0.40}},
      false, false, 0.0, 1e9, false, 0.40, 0.0, true);
    CHECK(r_surv.digit_target_active);
    CHECK(r_surv.target_digit == 7);
  }

  // 31) Escape reverse direction lock, strong yaw rate (>=0.35 rad/s), & blocking-cone non-early-exit
  {
    BevDwaConfig e31cfg{};
    e31cfg.enable_anti_stall_escape = true;
    e31cfg.lost_escape_sec = 0.25;
    e31cfg.escape_min_dur_sec = 0.40;
    e31cfg.escape_reverse_dur_sec = 1.45;
    e31cfg.escape_reverse_speed_mps = 0.22;
    e31cfg.escape_reverse_kappa = 1.85;
    BevDwaPlanner e31(e31cfg);
    e31.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    line_follower::EdgeLaneResult lost_e{};
    lost_e.valid = false;
    line_follower::BevDwaPlanResult er{};
    double t = 0.0;
    for (int i = 1; i <= 4; ++i) {
      t = 0.1 * i;
      er = e31.step_edge_arc(
        lost_e, false, false, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(er.escape_active);
    CHECK(std::abs(er.yaw_rate_rps) >= 0.35);
    const double initial_yaw_sign = er.yaw_rate_rps;

    // Even when clear road appears WITH a near blocking cone (<0.30m), early-exit stays blocked and sign stays locked!
    line_follower::EdgeLaneResult clear_with_cone = rs;
    clear_with_cone.has_active_cone = true;
    clear_with_cone.nearest_obs_d_min_m = 0.15;
    for (int i = 1; i <= 8; ++i) {
      t += 0.1;
      er = e31.step_edge_arc(
        clear_with_cone, true, false, VehiclePose2D{true, 0.0, 0.0, 0.0, -0.20, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
      if (er.escape_active) {
        CHECK(er.yaw_rate_rps * initial_yaw_sign > 0.0);
      }
    }
    CHECK(er.escape_active);
  }
}

}  // namespace

int main()
{
  test_ground_projector_pinhole_and_homography();
  test_finish_guard_random_yellow_rejection_and_two_stage_stop();
  test_track_state_machine_odom_freshness_and_finals_mode();
  test_motion_controller_corridor_and_safe_lost();
  test_motion_controller_edge_heading_guard_and_curve_preservation();
  test_fork_signed_odom_guard();
  test_red_obstacle_or_fusion_and_attribution();
  test_b7_reverse_motion_never_adds_arc_length();
  test_tier1_finish_guard_ramp_voltage_and_adaptation();
  test_dual_layer_brake_and_safe_speed_ceiling();
  test_clear_path_adaptive_speed_and_asymmetric_slew();
  test_bev_dwa_first_principles_and_execution();
  test_aic2026_A_source_switch_no_yaw_jump();
  test_aic2026_B_inner_graze_no_reverse_steer();
  test_aic2026_C_two_stage_rollout_no_steering_ramp();
  test_aic2026_D_digit_slowdown_and_flip();
  test_aic2026_E_no_false_fork_and_hysteresis();
  test_pure_pursuit_controller_and_switch();
  test_edge_lane_tracker_and_arc_solver();
  std::cout << "ALL_FINALS_CPP_TESTS_PASSED" << std::endl;
  return 0;
}
