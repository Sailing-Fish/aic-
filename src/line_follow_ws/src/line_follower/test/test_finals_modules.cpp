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
    const auto r_surv2 = p30.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.09, 0.0, 0.0, 0.20, 0.0, 0.40},
      {GroundDetection{SemanticObjectType::BONUS_DIGIT, 7, 0.90, 0.35, +0.09, 0.04, 0.04, 1, 0.40}},
      false, false, 0.0, 1e9, false, 0.40, 0.0, true);
    CHECK(!r_surv2.digit_target_active);  // Needs 3 confirming packets under default digit_min_confirm_obs == 3
    const auto r_surv = p30.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.12, 0.0, 0.0, 0.20, 0.0, 0.45},
      {GroundDetection{SemanticObjectType::BONUS_DIGIT, 7, 0.90, 0.32, +0.09, 0.04, 0.04, 1, 0.45}},
      false, false, 0.0, 1e9, false, 0.45, 0.0, true);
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

  // 32) Pure Pursuit follows green bypass trajectory without clean_k_near overpowering cone or fork digit
  {
    BevDwaConfig c32{};
    c32.steering_controller_mode = "edge_arc";
    c32.pp_lookahead_base_m = 0.22;
    c32.pp_lookahead_min_m = 0.20;
    c32.pp_curv_ff_gain = 0.22;
    BevDwaPlanner p32(c32);
    p32.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.26, 0.0, 0.0});

    // Simulate green bypass curving RIGHT (-y) while clean_k_near is strongly LEFT (+2.20)
    line_follower::EdgeLaneResult cone_bend{};
    cone_bend.valid = true;
    cone_bend.measured_lane_width_m = 0.43;
    cone_bend.far_lane_width_m = 0.43;
    cone_bend.straight_free_len_m = 0.50;
    cone_bend.kappa_near = +2.20;
    cone_bend.kappa_far = +1.80;
    cone_bend.kappa_road = +2.20;
    cone_bend.has_active_cone = true;
    cone_bend.nearest_obs_d_min_m = 0.28;
    cone_bend.nearest_obs_d_max_m = 0.40;
    for (double d = 0.05; d <= 0.70; d += 0.025) {
      const double y_bypass = -0.10 * std::sin(std::min(1.0, d / 0.35) * 1.5707963);
      cone_bend.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, y_bypass, y_bypass + 0.215, y_bypass - 0.215, y_bypass + 0.10, y_bypass - 0.10});
      cone_bend.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, y_bypass - 0.215, y_bypass + 0.215, y_bypass - 0.10, y_bypass + 0.10, y_bypass, true});
    }
    const auto r_bypass = p32.step_edge_arc(
      cone_bend, true, false, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.26, 0.0, 0.05},
      {}, false, false, 0.0, 1e9, false, 0.05);
    CHECK(r_bypass.chosen_kappa < -0.50);
  }

  // 33) Straight digit requires 3 confirm frames and upgrades locked smaller digit (5) to larger (7)
  {
    BevDwaConfig c33{};
    c33.track_mode = "fork";
    c33.steering_controller_mode = "edge_arc";
    c33.digit_min_confirm_obs = 3;
    c33.digit_commit_dist_m = 0.44;
    c33.digit_max_kappa = 1.45;
    BevDwaPlanner p33(c33);
    p33.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});

    GroundDetection d5{SemanticObjectType::BONUS_DIGIT, 5, 0.90, 0.34, +0.09, 0.04, 0.04, 1, 0.05};
    // Frames 1..2: must NOT commit turn prematurely before 3 confirm frames
    for (int f = 1; f <= 2; ++f) {
      const auto r_early = p33.step_edge_arc(
        rs, false, false, VehiclePose2D{true, 0.01 * f, 0.0, 0.0, 0.20, 0.0, 0.03 * f},
        {d5}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
      CHECK(!r_early.digit_target_active);
      d5.d_bumper_m -= 0.01;
    }
    // Frame 3: commits digit 5 (+y left)
    const auto r_c5 = p33.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.03, 0.0, 0.0, 0.20, 0.0, 0.09},
      {d5}, false, false, 0.0, 1e9, false, 0.09, 0.0, true);
    CHECK(r_c5.digit_target_active);
    CHECK(r_c5.target_digit == 5);

    // Larger sibling digit 7 appears at d=0.28m on right (-y) across 2 frames -> MUST upgrade from locked 5 to 7!
    GroundDetection d7{SemanticObjectType::BONUS_DIGIT, 7, 0.92, 0.28, -0.09, 0.04, 0.04, 2, 0.12};
    const auto r_mid7 = p33.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.04, 0.0, 0.0, 0.20, 0.0, 0.12},
      {d7}, false, false, 0.0, 1e9, false, 0.12, 0.0, true);
    d7.d_bumper_m -= 0.01;
    const auto r_up7 = p33.step_edge_arc(
      rs, false, false, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.20, 0.0, 0.15},
      {d7}, false, false, 0.0, 1e9, false, 0.15, 0.0, true);
    CHECK(r_up7.digit_target_active);
    CHECK(r_up7.target_digit == 7);
    CHECK(r_up7.chosen_kappa < r_mid7.chosen_kappa);
    double k_after = r_up7.chosen_kappa;
    for (int f = 1; f <= 3; ++f) {
      d7.d_bumper_m -= 0.01;
      const double t_f = 0.15 + 0.03 * f;
      const auto r_s = p33.step_edge_arc(
        rs, false, false, VehiclePose2D{true, 0.05 + 0.01 * f, 0.0, 0.0, 0.20, 0.0, t_f},
        {d7}, false, false, 0.0, 1e9, false, t_f, 0.0, true);
      k_after = r_s.chosen_kappa;
    }
    CHECK(k_after < 0.0);
  }

  // 34) Fork-vote phase isolation (no bogus decision after RB1) & RB_UTURN->RB2_ACTIVE fallback
  {
    BevDwaConfig c34{};
    c34.track_mode = "roundabout";
    c34.steering_controller_mode = "edge_arc";
    c34.fork_min_votes = 2;
    BevDwaPlanner p34(c34);
    p34.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    GroundDetection r_a{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.40, +0.12, 0.04, 0.04, 1, 0.1};
    p34.update_fork_votes({r_a}, true);
    p34.update_fork_votes({r_a}, true);
    CHECK(p34.finalize_fork_decision() == -1);
    CHECK(p34.phase() == line_follower::TopologyPhase::RB1_ACTIVE);

    // While inside RB1_ACTIVE, finalize_fork_decision() MUST be blocked (returns 0, keeps phase RB1_ACTIVE)
    p34.update_fork_votes({r_a}, true);
    p34.update_fork_votes({r_a}, true);
    CHECK(p34.finalize_fork_decision() == 0);
    CHECK(p34.phase() == line_follower::TopologyPhase::RB1_ACTIVE);

    // Rotate through RB1 (>1.8rad, >1.4m back to West=0) -> RB_UTURN, then >1.8rad U-turn & >4.0m total -> RB2 fallback
    double t = 0.2;
    double x = 0.0;
    double y = 0.0;
    for (int i = 1; i <= 20; ++i) {
      t += 0.1;
      const double yw = (i <= 10) ? (0.20 * i) : (2.00 - 0.20 * (i - 10));
      x += 0.12 * std::cos(yw);
      y += 0.12 * std::sin(yw);
      p34.step_edge_arc(rs, false, false, VehiclePose2D{true, x, y, yw, 0.40, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(p34.phase() == line_follower::TopologyPhase::RB_UTURN);
    for (int i = 1; i <= 22; ++i) {
      t += 0.1;
      const double yw = -0.10 * i;  // >2.0 rad in RB_UTURN, still slightly shy of RB2_APPROACH or near end
      x += 0.12 * std::cos(yw);
      y += 0.12 * std::sin(yw);
      p34.step_edge_arc(rs, false, false, VehiclePose2D{true, x, y, yw, 0.40, 0.0, t},
        {}, false, false, 0.0, 1e9, false, t);
    }
    CHECK(p34.is_in_fork_decision_phase());
    GroundDetection rb2_r{SemanticObjectType::BONUS_DIGIT, 8, 0.90, 0.40, -0.14, 0.04, 0.04, 2, t + 0.1};
    p34.update_fork_votes({rb2_r}, true);
    p34.update_fork_votes({rb2_r}, true);
    CHECK(p34.finalize_fork_decision() == +1);
    CHECK(p34.phase() == line_follower::TopologyPhase::RB2_ACTIVE);
  }

  // 35) Pre-collision short reverse-and-realign (`edge_obs_rev`) swings nose AWAY from
  //     the obstacle side (left cone -> nose swings right; right cone -> nose swings left),
  //     and ignores obstacles clearing safely beside the car.
  {
    BevDwaConfig c35{};
    c35.steering_controller_mode = "edge_arc";
    c35.enable_obs_realign_reverse = true;
    auto p35 = std::make_unique<BevDwaPlanner>(c35);
    p35->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});

    // 35a) Cone on RIGHT (y = -0.06m) -> open LEFT -> reverse right (omega > 0 swings nose LEFT)
    line_follower::EdgeObstacleBox cone_right{};
    cone_right.d_min = 0.12;
    cone_right.d_max = 0.20;
    cone_right.y_min = -0.10;
    cone_right.y_max = -0.02;

    VehiclePose2D pose1{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.03};
    p35->begin_edge_frame(pose1, 0.03);
    p35->update_ego_obstacle_queue({cone_right}, 0.0, rs);
    const auto r_f1 = p35->step_edge_arc(
      rs, true, false, pose1, {}, false, false, 0.0, 1e9, false, 0.03, 0.0, true);
    CHECK(r_f1.mode_tag != "edge_obs_rev");
    CHECK(r_f1.linear_speed_mps > 0.0);

    VehiclePose2D pose2{true, 0.01, 0.0, 0.0, 0.20, 0.0, 0.06};
    p35->begin_edge_frame(pose2, 0.06);
    p35->update_ego_obstacle_queue({cone_right}, 0.0, rs);
    const auto r_f2 = p35->step_edge_arc(
      rs, true, false, pose2, {}, false, false, 0.0, 1e9, false, 0.06, 0.0, true);
    CHECK(r_f2.mode_tag == "edge_obs_rev");
    CHECK(r_f2.linear_speed_mps < 0.0);
    CHECK(r_f2.yaw_rate_rps > 0.0);

    // 35b) Cone on LEFT (y = +0.06m) -> open RIGHT -> reverse left (omega < 0 swings nose RIGHT)
    auto p35_l = std::make_unique<BevDwaPlanner>(c35);
    p35_l->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});
    line_follower::EdgeObstacleBox cone_left{};
    cone_left.d_min = 0.12;
    cone_left.d_max = 0.20;
    cone_left.y_min = +0.02;
    cone_left.y_max = +0.10;
    line_follower::BevDwaPlanResult r_left{};
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pl_s{true, 0.01 * f, 0.0, 0.0, 0.20, 0.0, 0.03 * f};
      p35_l->begin_edge_frame(pl_s, 0.03 * f);
      p35_l->update_ego_obstacle_queue({cone_left}, 0.0, rs);
      r_left = p35_l->step_edge_arc(
        rs, true, false, pl_s, {}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
    }
    CHECK(r_left.mode_tag == "edge_obs_rev");
    CHECK(r_left.linear_speed_mps < 0.0);
    CHECK(r_left.yaw_rate_rps < 0.0);

    // 35c) Safely clear beside-car obstacle (y in [-0.30, -0.22]) -> MUST keep moving forward
    auto p35b = std::make_unique<BevDwaPlanner>(c35);
    p35b->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});
    line_follower::EdgeObstacleBox cone_side{};
    cone_side.d_min = 0.12;
    cone_side.d_max = 0.20;
    cone_side.y_min = -0.30;
    cone_side.y_max = -0.22;
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D ps{true, 0.01 * f, 0.0, 0.0, 0.20, 0.0, 0.03 * f};
      p35b->begin_edge_frame(ps, 0.03 * f);
      p35b->update_ego_obstacle_queue({cone_side}, 0.0, rs);
      const auto r_side = p35b->step_edge_arc(
        rs, true, false, ps, {}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
      CHECK(r_side.mode_tag != "edge_obs_rev");
      CHECK(r_side.linear_speed_mps > 0.0);
    }
  }

  // 36) Fork right turn-in enforcement on wide fork throat + outer-loop self-correction
  {
    BevDwaConfig c36{};
    c36.track_mode = "fork";
    c36.steering_controller_mode = "edge_arc";
    c36.fork_min_votes = 2;
    auto p36 = std::make_unique<BevDwaPlanner>(c36);
    p36->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});

    GroundDetection r8{SemanticObjectType::BONUS_DIGIT, 8, 0.92, 0.45, -0.10, 0.04, 0.04, 1, 0.1};
    p36->update_fork_votes({r8}, true);
    p36->update_fork_votes({r8}, true);
    CHECK(p36->finalize_fork_decision() == +1);
    CHECK(p36->phase() == line_follower::TopologyPhase::FORK_RIGHT_ENTER);

    line_follower::EdgeLaneResult rs_fork = rs;
    rs_fork.measured_lane_width_m = 0.62;
    rs_fork.far_lane_width_m = 0.68;
    rs_fork.right_branch_open = true;
    rs_fork.left_metric = {{0.20, 0.22}, {0.40, 0.22}};
    rs_fork.right_metric.clear();
    line_follower::BevDwaPlanResult r_turn{};
    for (int i = 1; i <= 7; ++i) {
      r_turn = p36->step_edge_arc(
        rs_fork, false, false, VehiclePose2D{true, 0.10 * i, 0.0, 0.0, 0.22, 0.0, 0.10 * i},
        {}, false, false, 0.0, 1e9, false, 0.10 * i);
    }
    CHECK(r_turn.chosen_kappa <= -1.20);

    // Push past stem mouth (> 1.25m) still facing North-ish/West without turning East -> FORK_LEFT_UTURN handoff
    auto p36b = std::make_unique<BevDwaPlanner>(c36);
    p36b->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});
    p36b->update_fork_votes({r8}, true);
    p36b->update_fork_votes({r8}, true);
    CHECK(p36b->finalize_fork_decision() == +1);
    double tb = 0.1;
    for (int i = 1; i <= 15; ++i) {
      tb += 0.1;
      const double yaw_i = 0.06 * i;  // drifted slightly left (+yaw -> err_north > 0.90)
      p36b->step_edge_arc(
        rs, false, false, VehiclePose2D{true, 0.10 * i, 0.0, yaw_i, 0.22, 0.0, tb},
        {}, false, false, 0.0, 1e9, false, tb);
    }
    CHECK(p36b->phase() == line_follower::TopologyPhase::FORK_LEFT_UTURN);
    CHECK(p36b->committed_branch() == 0);
  }

  // 37) Exact Ackermann annulus anti-false-reverse + occluded curve inward lock + 0.14m cap
  {
    // 37a) Cone at d=0.17, y=+0.14 while steering right k=-1.92 clears outer swept arc -> NO reverse!
    BevDwaConfig c37{};
    c37.steering_controller_mode = "edge_arc";
    c37.enable_obs_realign_reverse = true;
    c37.edge_max_dk_rate = 40.0;
    auto p37a = std::make_unique<BevDwaPlanner>(c37);
    p37a->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});
    line_follower::EdgeLaneResult rcurve_37{};
    rcurve_37.valid = true;
    rcurve_37.measured_lane_width_m = 0.43;
    rcurve_37.far_lane_width_m = 0.43;
    rcurve_37.straight_free_len_m = 0.35;
    const double R_37 = 0.65;
    rcurve_37.kappa_near = -1.0 / R_37;
    rcurve_37.kappa_far = -1.0 / R_37;
    rcurve_37.kappa_road = -1.0 / R_37;
    rcurve_37.has_active_cone = true;
    rcurve_37.nearest_obs_d_min_m = 0.13;
    rcurve_37.nearest_obs_d_max_m = 0.21;
    for (double d = 0.04; d <= 0.44 + 1e-6; d += 0.025) {
      const double x_ra = 0.18 + d;
      const double y_base = -(R_37 - std::sqrt(std::max(0.0, R_37 * R_37 - x_ra * x_ra)));
      line_follower::EdgeCenterPoint pt{};
      pt.s_m = d - 0.04;
      pt.d_m = d;
      pt.y_m = y_base;
      pt.y_raw_left = y_base + 0.215;
      pt.y_raw_right = y_base - 0.215;
      pt.y_safe_left = y_base + 0.10;
      pt.y_safe_right = y_base - 0.10;
      rcurve_37.centerline.push_back(pt);
      rcurve_37.corridor_slices.push_back({d, pt.y_raw_right, pt.y_raw_left, pt.y_safe_right, pt.y_safe_left, y_base, true});
    }
    line_follower::EdgeObstacleBox cone_clear{};
    cone_clear.d_min = 0.13;
    cone_clear.d_max = 0.21;
    cone_clear.y_min = +0.08;
    cone_clear.y_max = +0.20;
    for (int f = 1; f <= 3; ++f) {
      const double th = -0.01 * f / R_37;
      VehiclePose2D pf{
        true, R_37 * std::sin(-th), -R_37 * (1.0 - std::cos(-th)), th, 0.22, -0.22 / R_37, 0.03 * f};
      p37a->begin_edge_frame(pf, 0.03 * f);
      p37a->update_ego_obstacle_queue({cone_clear}, rcurve_37.kappa_road, rcurve_37);
      const auto r_clr = p37a->step_edge_arc(
        rcurve_37, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
      CHECK(r_clr.mode_tag != "edge_obs_rev");
      CHECK(r_clr.linear_speed_mps > 0.0);
    }

    // 37b) Single-lane left bend occluded by close cone (R=INF, right wall only) -> pass_side stays +1!
    auto p37b = std::make_unique<BevDwaPlanner>(c37);
    p37b->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});
    line_follower::EdgeLaneResult lcurve_37 = rc;
    lcurve_37.measured_lane_width_m = 0.43;
    lcurve_37.far_lane_width_m = 0.43;
    lcurve_37.kappa_near = +1.30;
    lcurve_37.kappa_far = +1.30;
    lcurve_37.kappa_road = +1.30;
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pf{true, 0.02 * f, 0.0, 0.0, 0.22, 0.0, 0.05 * f};
      p37b->begin_edge_frame(pf, 0.05 * f);
      p37b->update_ego_obstacle_queue({}, lcurve_37.kappa_road, lcurve_37);
      p37b->step_edge_arc(lcurve_37, false, false, pf, {}, false, false, 0.0, 1e9, false, 0.05 * f);
    }
    line_follower::EdgeLaneResult occluded_37{};
    occluded_37.valid = true;
    occluded_37.measured_lane_width_m = 0.43;
    occluded_37.far_lane_width_m = 0.43;
    occluded_37.kappa_near = 0.0;
    occluded_37.kappa_far = 0.0;
    occluded_37.kappa_road = 0.0;
    occluded_37.right_metric = {{0.10, -0.20}, {0.22, -0.18}};
    occluded_37.left_metric.clear();
    occluded_37.centerline = {{0.0, 0.10, +0.02, 0.22, -0.20, 0.10, -0.10}, {0.12, 0.22, +0.04, 0.25, -0.18, 0.12, -0.08}};
    line_follower::EdgeObstacleBox apex_cone{0.14, 0.22, +0.01, +0.13, false, true};
    for (int f = 3; f <= 5; ++f) {
      VehiclePose2D pf{true, 0.02 * f, 0.0, 0.0, 0.22, 0.0, 0.05 * f};
      p37b->begin_edge_frame(pf, 0.05 * f);
      p37b->update_ego_obstacle_queue({apex_cone}, 0.0, occluded_37);
      p37b->step_edge_arc(occluded_37, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.05 * f);
    }
    const auto obs_b = p37b->active_ego_obstacles();
    CHECK(!obs_b.empty());
    CHECK(obs_b[0].forced_pass_side == +1);  // Inward LEFT, never outward RIGHT!

    // 37c) Hard <= 0.14m reverse distance cap cuts off edge_obs_rev even before 0.85s
    auto p37c = std::make_unique<BevDwaPlanner>(c37);
    p37c->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.20, 0.0, 0.0});
    line_follower::EdgeObstacleBox front_cone{0.12, 0.20, -0.04, +0.04, false, false};
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.20, 0.0, 0.04 * f};
      p37c->begin_edge_frame(pf, 0.04 * f);
      p37c->update_ego_obstacle_queue({front_cone}, 0.0, rs);
      p37c->step_edge_arc(rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f);
    }
    bool exited_by_dist = false;
    for (int f = 3; f <= 8; ++f) {
      VehiclePose2D pf{true, 0.02 - 0.04 * (f - 2), 0.0, 0.0, -0.22, 0.0, 0.04 * f};
      p37c->begin_edge_frame(pf, 0.04 * f);
      p37c->update_ego_obstacle_queue({front_cone}, 0.0, rs);
      const auto rr = p37c->step_edge_arc(rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f);
      if (rr.mode_tag != "edge_obs_rev") {
        exited_by_dist = true;
        break;
      }
    }
    CHECK(exited_by_dist);
  }

  // 38) Expected-value digit risk scoring (5*E[D] - RiskCost) beats greedy max-digit near no_entry
  {
    BevDwaConfig c38{};
    c38.track_mode = "fork";
    c38.steering_controller_mode = "edge_arc";
    c38.digit_min_confirm_obs = 2;
    c38.digit_commit_dist_m = 0.45;
    c38.max_digit_lateral_shift_m = 0.12;
    c38.fork_min_votes = 2;

    line_follower::EdgeLaneResult rs_38{};
    rs_38.valid = true;
    rs_38.measured_lane_width_m = 0.43;
    rs_38.far_lane_width_m = 0.43;
    rs_38.straight_free_len_m = 0.90;
    for (double d = 0.05; d <= 0.85 + 1e-6; d += 0.025) {
      rs_38.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, 0.0, +0.215, -0.215, +0.10, -0.10});
      rs_38.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, -0.215, +0.215, -0.10, +0.10, 0.0, true});
    }

    // 38a) Paired straight digits (left 8 vs right 5) with no_entry ahead of 8 -> selects 5 (+25s > +10s)
    auto p38a = std::make_unique<BevDwaPlanner>(c38);
    p38a->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::EdgeObstacleBox ne_left{0.32, 0.56, +0.05, +0.18, true, false};
    rs_38.has_active_no_entry = true;
    rs_38.nearest_obs_d_min_m = 0.32;
    rs_38.nearest_obs_d_max_m = 0.56;
    line_follower::BevDwaPlanResult r38a{};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p38a->begin_edge_frame(pf, 0.04 * f);
      p38a->update_ego_obstacle_queue({ne_left}, 0.0, rs_38);
      GroundDetection d8{SemanticObjectType::BONUS_DIGIT, 8, 0.95, 0.44 - 0.01 * f, +0.085, 0.04, 0.04, 1, 0.04 * f};
      GroundDetection d5{SemanticObjectType::BONUS_DIGIT, 5, 0.95, 0.44 - 0.01 * f, -0.085, 0.04, 0.04, 1, 0.04 * f};
      r38a = p38a->step_edge_arc(rs_38, true, false, pf, {d8, d5}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(r38a.digit_target_active);
    CHECK(r38a.target_digit == 5);

    // 38b) Lone small digit 3 (+15s) right behind confirmed no_entry (-30s => -15s <= 0) -> refuses target
    auto p38b = std::make_unique<BevDwaPlanner>(c38);
    p38b->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::BevDwaPlanResult r38b{};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p38b->begin_edge_frame(pf, 0.04 * f);
      p38b->update_ego_obstacle_queue({ne_left}, 0.0, rs_38);
      GroundDetection d3{SemanticObjectType::BONUS_DIGIT, 3, 0.95, 0.62 - 0.01 * f, +0.085, 0.04, 0.04, 1, 0.04 * f};
      r38b = p38b->step_edge_arc(rs_38, true, false, pf, {d3}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(!r38b.digit_target_active);

    // 38c) Fork entrance: left 8 blocked by visible no_entry (+40 - 30 = +10s) vs right 5 clear (+25s) -> picks +1
    auto p38c = std::make_unique<BevDwaPlanner>(c38);
    p38c->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    line_follower::EdgeObstacleBox fork_ne_left{0.62, 0.86, +0.05, +0.18, true, false};
    p38c->begin_edge_frame(VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04}, 0.04);
    p38c->update_ego_obstacle_queue({fork_ne_left}, 0.0, rs_38);
    p38c->begin_edge_frame(VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08}, 0.08);
    p38c->update_ego_obstacle_queue({fork_ne_left}, 0.0, rs_38);
    GroundDetection l8{SemanticObjectType::BONUS_DIGIT, 8, 0.92, 0.45, +0.10, 0.04, 0.04, 1, 0.10};
    GroundDetection r5{SemanticObjectType::BONUS_DIGIT, 5, 0.92, 0.45, -0.10, 0.04, 0.04, 1, 0.10};
    p38c->update_fork_votes({l8, r5}, true);
    p38c->update_fork_votes({l8, r5}, true);
    CHECK(p38c->finalize_fork_decision() == +1);
  }

  // 39) Straight obstacle speed boost & YAML-tunable obs_realign sensitivity
  {
    // 39a) Straight no_entry uses straight_obstacle_speed_mps while curved no_entry stays capped
    BevDwaConfig c39{};
    c39.steering_controller_mode = "edge_arc";
    c39.cruise_speed_mps = 0.75;
    c39.max_speed_mps = 0.85;
    c39.max_lat_accel_mps2 = 0.42;
    c39.no_entry_speed_mps = 0.24;
    c39.obstacle_speed_mps = 0.28;
    c39.straight_obstacle_speed_mps = 0.48;
    auto p39a = std::make_unique<BevDwaPlanner>(c39);
    p39a->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.46, 0.0, 0.0});
    line_follower::EdgeLaneResult str_ne = rs;
    str_ne.has_active_no_entry = true;
    str_ne.nearest_obs_d_min_m = 0.35;
    line_follower::BevDwaPlanResult res_str{};
    for (int f = 1; f <= 18; ++f) {
      res_str = p39a->step_edge_arc(
        str_ne, true, true, VehiclePose2D{true, 0.02 * f, 0.0, 0.0, 0.46, 0.0, 0.04 * f},
        {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(res_str.speed_cap_mps >= 0.44);
    CHECK(res_str.linear_speed_mps >= 0.40);

    line_follower::EdgeLaneResult crv_ne = rc;
    crv_ne.has_active_no_entry = true;
    crv_ne.nearest_obs_d_min_m = 0.35;
    crv_ne.kappa_near = +1.20;
    crv_ne.kappa_far = +1.20;
    crv_ne.kappa_road = +1.20;
    p39a->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0});
    line_follower::BevDwaPlanResult res_crv{};
    for (int f = 1; f <= 10; ++f) {
      res_crv = p39a->step_edge_arc(
        crv_ne, true, true, VehiclePose2D{true, 0.02 * f, 0.0, 0.0, 0.24, 0.0, 0.04 * f},
        {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(res_crv.speed_cap_mps <= 0.25);
    CHECK(res_crv.linear_speed_mps <= 0.26);

    // 39b) Aggressive obs_realign (0.11m, 0.002m) ignores side cone at d=0.14 y=+0.11,
    //      still reverses on dead-center block at d=0.09, and enable=false suppresses reversal.
    BevDwaConfig c39b{};
    c39b.steering_controller_mode = "edge_arc";
    c39b.enable_obs_realign_reverse = true;
    c39b.obs_realign_trigger_dist_m = 0.11;
    c39b.obs_realign_lat_margin_m = 0.002;
    auto p39b = std::make_unique<BevDwaPlanner>(c39b);
    p39b->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::EdgeObstacleBox side_cone{0.14, 0.22, +0.11, +0.21, false, false};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p39b->begin_edge_frame(pf, 0.04 * f);
      p39b->update_ego_obstacle_queue({side_cone}, 0.0, rs);
      const auto rr = p39b->step_edge_arc(
        rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
      CHECK(rr.mode_tag != "edge_obs_rev");
    }
    line_follower::EdgeObstacleBox center_cone{0.09, 0.17, -0.04, +0.04, false, false};
    auto p39b_hit = std::make_unique<BevDwaPlanner>(c39b);
    p39b_hit->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    p39b_hit->begin_edge_frame(VehiclePose2D{true, 0.01, 0.0, 0.0, 0.25, 0.0, 0.04}, 0.04);
    p39b_hit->update_ego_obstacle_queue({center_cone}, 0.0, rs);
    p39b_hit->begin_edge_frame(VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.08}, 0.08);
    p39b_hit->update_ego_obstacle_queue({center_cone}, 0.0, rs);
    const auto rr_hit = p39b_hit->step_edge_arc(
      rs, true, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.08},
      {}, false, false, 0.0, 1e9, false, 0.08, 0.0, true);
    CHECK(rr_hit.mode_tag == "edge_obs_rev");

    c39b.enable_obs_realign_reverse = false;
    auto p39c = std::make_unique<BevDwaPlanner>(c39b);
    p39c->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p39c->begin_edge_frame(pf, 0.04 * f);
      p39c->update_ego_obstacle_queue({center_cone}, 0.0, rs);
      const auto rr_off = p39c->step_edge_arc(
        rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
      CHECK(rr_off.mode_tag != "edge_obs_rev");
    }
  }

  // 40) Blind-zone obs_realign dead-reckoning & roundabout delayed RB swing-out / full digit capture
  {
    // 40a) Confirmed close cone (d_min=0.18->0.11m) that vanishes into bumper blind zone for 8 frames
    //      MUST still trigger edge_obs_rev, while a far disappearing cone (d_center>=0.32, miss=5) does NOT.
    BevDwaConfig c40a{};
    c40a.steering_controller_mode = "edge_arc";
    c40a.enable_obs_realign_reverse = true;
    c40a.obs_realign_trigger_dist_m = 0.14;
    c40a.obs_realign_lat_margin_m = 0.010;
    auto p40a = std::make_unique<BevDwaPlanner>(c40a);
    p40a->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::EdgeObstacleBox blind_cone{0.18, 0.26, -0.05, +0.05, false, false};
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.03 * f};
      p40a->begin_edge_frame(pf, 0.03 * f);
      p40a->update_ego_obstacle_queue({blind_cone}, 0.0, rs);
      p40a->step_edge_arc(rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
    }
    bool triggered_blind = false;
    for (int m = 1; m <= 9; ++m) {
      const double t_m = 0.06 + 0.03 * m;
      VehiclePose2D pm{true, 0.02 + 0.01 * m, 0.0, 0.0, 0.25, 0.0, t_m};
      p40a->begin_edge_frame(pm, t_m);
      p40a->update_ego_obstacle_queue({}, 0.0, rs);
      const auto rm = p40a->step_edge_arc(
        rs, true, false, pm, {}, false, false, 0.0, 1e9, false, t_m, 0.0, true);
      if (rm.mode_tag == "edge_obs_rev") {
        triggered_blind = true;
        break;
      }
    }
    CHECK(triggered_blind);

    auto p40_far = std::make_unique<BevDwaPlanner>(c40a);
    p40_far->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::EdgeObstacleBox far_cone{0.42, 0.50, -0.05, +0.05, false, false};
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.03 * f};
      p40_far->begin_edge_frame(pf, 0.03 * f);
      p40_far->update_ego_obstacle_queue({far_cone}, 0.0, rs);
      p40_far->step_edge_arc(rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
    }
    for (int m = 1; m <= 6; ++m) {
      const double t_m = 0.06 + 0.03 * m;
      VehiclePose2D pm{true, 0.02 + 0.02 * m, 0.0, 0.0, 0.25, 0.0, t_m};
      p40_far->begin_edge_frame(pm, t_m);
      p40_far->update_ego_obstacle_queue({}, 0.0, rs);
      const auto rf = p40_far->step_edge_arc(
        rs, true, false, pm, {}, false, false, 0.0, 1e9, false, t_m, 0.0, true);
      CHECK(rf.mode_tag != "edge_obs_rev");
    }

    // 40b) Roundabout RB1_ACTIVE full digit capture: gentler throat curvature on approach,
    //      stays in Stage-1 across d=+0.06m, and releases Stage-2 past -0.14m overshoot!
    BevDwaConfig c40b{};
    c40b.track_mode = "roundabout";
    c40b.steering_controller_mode = "edge_arc";
    c40b.fork_min_votes = 2;
    c40b.enable_fork_digit_capture = true;
    c40b.fork_digit_overshoot_m = 0.13;
    c40b.fork_digit_max_dist_m = 0.58;
    c40b.fork_digit_max_shift_m = 0.12;
    auto p40b = std::make_unique<BevDwaPlanner>(c40b);
    p40b->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0});
    GroundDetection rb_l{SemanticObjectType::BONUS_DIGIT, 3, 0.90, 0.30, +0.12, 0.04, 0.04, 1, 0.1};
    GroundDetection rb_r{SemanticObjectType::BONUS_DIGIT, 8, 0.92, 0.30, -0.12, 0.04, 0.04, 2, 0.1};
    p40b->update_fork_votes({rb_l, rb_r}, true);
    p40b->update_fork_votes({rb_l, rb_r}, true);
    CHECK(p40b->finalize_fork_decision() == +1);
    CHECK(p40b->phase() == line_follower::TopologyPhase::RB1_ACTIVE);

    line_follower::EdgeLaneResult rb_throat = rs;
    rb_throat.measured_lane_width_m = 0.64;
    rb_throat.far_lane_width_m = 0.72;
    rb_throat.straight_free_len_m = 0.18;
    const auto r_app = p40b->step_edge_arc(
      rb_throat, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.22, 0.0, 0.15},
      {}, false, false, 0.0, 1e9, false, 0.15);
    CHECK(r_app.fork_digit_capture_active);
    CHECK(std::abs(r_app.chosen_kappa) <= 1.36);

    const auto r_front = p40b->step_edge_arc(
      rb_throat, false, false, VehiclePose2D{true, 0.24, 0.0, 0.0, 0.22, 0.0, 0.25},
      {}, false, false, 0.0, 1e9, false, 0.25);
    CHECK(r_front.fork_digit_capture_active);
    CHECK(r_front.mode_tag == "edge_fork_dig");

    const auto r_rel = p40b->step_edge_arc(
      rb_throat, false, false, VehiclePose2D{true, 0.45, 0.0, 0.0, 0.22, 0.0, 0.35},
      {}, false, false, 0.0, 1e9, false, 0.35);
    CHECK(!r_rel.fork_digit_capture_active);
    CHECK(p40b->active_branch_bias() == +1);

    // 40c) pp_curv_ff_gain genuinely controls bend-entry curvature (no hardcoded 0.85/0.55 floor)
    line_follower::EdgeLaneResult r_bend = rs;
    r_bend.kappa_near = 1.35;
    r_bend.kappa_far = 1.35;
    r_bend.kappa_road = 1.35;
    r_bend.lat_err_m = 0.0;
    r_bend.centerline.clear();
    r_bend.corridor_slices.clear();
    for (double d = 0.05; d <= 0.65; d += 0.025) {
      const double y_arc = 0.25 * 0.70 * d * d;  // gentle near chord while clean_k_near = 1.35
      r_bend.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, y_arc, y_arc + 0.215, y_arc - 0.215, y_arc + 0.10, y_arc - 0.10});
      r_bend.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, y_arc - 0.215, y_arc + 0.215, y_arc - 0.10, y_arc + 0.10, y_arc, true});
    }
    BevDwaConfig c40_lo{};
    c40_lo.steering_controller_mode = "edge_arc";
    c40_lo.pp_curv_ff_gain = 0.0;
    auto p40_lo = std::make_unique<BevDwaPlanner>(c40_lo);
    p40_lo->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    const auto rr_lo = p40_lo->step_edge_arc(
      r_bend, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.05},
      {}, false, false, 0.0, 1e9, false, 0.05);

    BevDwaConfig c40_hi = c40_lo;
    c40_hi.pp_curv_ff_gain = 0.70;
    auto p40_hi = std::make_unique<BevDwaPlanner>(c40_hi);
    p40_hi->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    const auto rr_hi = p40_hi->step_edge_arc(
      r_bend, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.05},
      {}, false, false, 0.0, 1e9, false, 0.05);
    CHECK(rr_hi.chosen_kappa > rr_lo.chosen_kappa + 0.25);

    // 40d) Blind-zone obstacle miss_frames<=14 still blocks overlapping straight digit, AND
    //      digit_pass_hold_m < 0.16 genuinely releases locked digit early
    BevDwaConfig c40d{};
    c40d.track_mode = "fork";
    c40d.steering_controller_mode = "edge_arc";
    c40d.digit_commit_dist_m = 0.44;
    c40d.digit_min_confirm_obs = 2;
    c40d.digit_pass_hold_m = 0.06;
    c40d.fork_min_votes = 2;
    c40d.fork_outer_time_penalty_s = 0.0;
    auto p40d = std::make_unique<BevDwaPlanner>(c40d);
    p40d->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::EdgeObstacleBox close_cone{0.16, 0.24, +0.10, +0.20, false, false};
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.03 * f};
      p40d->begin_edge_frame(pf, 0.03 * f);
      p40d->update_ego_obstacle_queue({close_cone}, 0.0, rs);
      p40d->step_edge_arc(rs, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
    }
    for (int m = 1; m <= 8; ++m) {
      const double tm = 0.06 + 0.03 * m;
      VehiclePose2D pm{true, 0.02, 0.0, 0.0, 0.0, 0.0, tm};  // stationary at yellow stop: d_center stays ~0.19m, miss=8
      p40d->begin_edge_frame(pm, tm);
      p40d->update_ego_obstacle_queue({}, 0.0, rs);
      p40d->step_edge_arc(rs, false, false, pm, {}, true, true, 0.20, 0.0, true, tm, 0.0, true);
    }
    // Blind-zone cone (miss=8, d~0.20, y=+0.15) overlaps LEFT digit 5 (+0.15) -> 5*5 - 12 = 13 < RIGHT digit 4 (-0.15, 5*4 = 20) -> chooses RIGHT (+1)
    GroundDetection d5_l{SemanticObjectType::BONUS_DIGIT, 5, 0.90, 0.25, +0.15, 0.04, 0.04, 1, 0.32};
    GroundDetection d4_r{SemanticObjectType::BONUS_DIGIT, 4, 0.90, 0.25, -0.15, 0.04, 0.04, 2, 0.32};
    p40d->update_fork_votes({d5_l, d4_r}, true);
    p40d->update_fork_votes({d5_l, d4_r}, true);
    CHECK(p40d->finalize_fork_decision() == +1);

    auto p40_hold = std::make_unique<BevDwaPlanner>(c40d);
    p40_hold->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    GroundDetection gd6{SemanticObjectType::BONUS_DIGIT, 6, 0.92, 0.14, +0.08, 0.04, 0.04, 1, 0.03};
    for (int f = 1; f <= 2; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.03 * f};
      p40_hold->begin_edge_frame(pf, 0.03 * f);
      p40_hold->step_edge_arc(
        rs, false, false, pf, {gd6}, false, false, 0.0, 1e9, false, 0.03 * f, 0.0, true);
    }
    // Roll forward 0.23m (d_m -> ~ -0.09m < -digit_pass_hold_m = -0.06m): MUST release early!
    VehiclePose2D p_past{true, 0.25, 0.0, 0.0, 0.25, 0.0, 0.10};
    p40_hold->begin_edge_frame(p_past, 0.10);
    const auto r_past = p40_hold->step_edge_arc(
      rs, false, false, p_past, {}, false, false, 0.0, 1e9, false, 0.10, 0.0, false);
    CHECK(!r_past.digit_target_active);
  }

  // 41) FORK_S_CURVE isolated anti-cut-corner, 24x13 no-entry rear-wheel guard, angled dead-end guard
  {
    // 41a) Enter FORK_S_CURVE cleanly; verify short Ld <= 0.17 & outward shift on S-curve bend,
    //      and verify CRUISE_START / RB1_ACTIVE remain 100% unaffected.
    BevDwaConfig c41{};
    c41.track_mode = "fork";
    c41.steering_controller_mode = "edge_arc";
    c41.pp_lookahead_base_m = 0.22;
    c41.pp_lookahead_min_m = 0.16;
    c41.rear_axle_to_bumper_m = 0.20;
    c41.car_width_m = 0.182;
    c41.car_length_m = 0.230;
    c41.wheelbase_m = 0.142;

    line_follower::EdgeLaneResult r_stem{};
    r_stem.valid = true;
    r_stem.measured_lane_width_m = 0.44;
    r_stem.far_lane_width_m = 0.44;
    r_stem.straight_free_len_m = 0.40;  // triggers FORK_RIGHT_STEM -> FORK_T_RIGHT_TURN
    for (double d = 0.05; d <= 0.65; d += 0.025) {
      r_stem.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, 0.0, +0.22, -0.22, +0.10, -0.10});
      r_stem.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, -0.22, +0.22, -0.10, +0.10, 0.0, true});
    }

    auto p41_sc = std::make_unique<BevDwaPlanner>(c41);
    p41_sc->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    double t41 = 0.0;
    for (double yv : {-0.40, -0.80, -1.20, -1.57}) {
      t41 += 0.05;
      p41_sc->step_edge_arc(
        r_stem, false, false, VehiclePose2D{true, 0.0, 0.0, yv, 0.25, 0.0, t41},
        {}, false, false, 0.0, 1e9, false, t41);
    }
    CHECK(p41_sc->phase() == line_follower::TopologyPhase::FORK_RIGHT_STEM);
    for (double ny : {-0.15, -0.30}) {
      t41 += 0.05;
      p41_sc->step_edge_arc(
        r_stem, false, false, VehiclePose2D{true, 0.0, ny, -1.57, 0.25, 0.0, t41},
        {}, false, false, 0.0, 1e9, false, t41);
    }
    CHECK(p41_sc->phase() == line_follower::TopologyPhase::FORK_T_RIGHT_TURN);
    for (double yv : {-1.97, -2.37, -2.77, 3.14159}) {
      t41 += 0.05;
      p41_sc->step_edge_arc(
        r_stem, false, false, VehiclePose2D{true, -0.02, -0.32, yv, 0.25, 0.0, t41},
        {}, false, false, 0.0, 1e9, false, t41);
    }
    CHECK(p41_sc->phase() == line_follower::TopologyPhase::FORK_S_CURVE);

    // S-curve exit bend: kappa_near = +1.40 (left curve), kappa_far = +0.40 (straight exit)
    line_follower::EdgeLaneResult r_sc_exit{};
    r_sc_exit.valid = true;
    r_sc_exit.measured_lane_width_m = 0.44;
    r_sc_exit.far_lane_width_m = 0.44;
    r_sc_exit.straight_free_len_m = 0.65;
    r_sc_exit.kappa_near = +1.40;
    r_sc_exit.kappa_far = +0.40;
    r_sc_exit.kappa_road = +1.40;
    for (double d = 0.05; d <= 0.65; d += 0.025) {
      const double ym = 0.5 * 1.40 * d * d;
      r_sc_exit.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, ym, ym + 0.22, ym - 0.22, ym + 0.10, ym - 0.10});
      r_sc_exit.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, ym - 0.22, ym + 0.22, ym - 0.10, ym + 0.10, ym, true});
    }
    const auto out_sc = p41_sc->step_edge_arc(
      r_sc_exit, false, false, VehiclePose2D{true, -0.05, -0.35, 3.14159, 0.25, 0.0, 0.20},
      {}, false, false, 0.0, 1e9, false, 0.20);
    CHECK(out_sc.lookahead_m <= 0.19 + 1e-6);
    CHECK(out_sc.lookahead_y_m < 0.5 * 1.40 * out_sc.lookahead_x_m * out_sc.lookahead_x_m - 0.004);

    // Negative isolation check: RB1_ACTIVE (roundabout) keeps standard Ld >= 0.22 and unshifted ty
    BevDwaConfig c41_rb = c41;
    c41_rb.track_mode = "roundabout";
    auto p41_rb = std::make_unique<BevDwaPlanner>(c41_rb);
    p41_rb->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    const auto out_rb = p41_rb->step_edge_arc(
      r_sc_exit, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.25, 0.0, 0.05},
      {}, false, false, 0.0, 1e9, false, 0.05);
    CHECK(out_rb.lookahead_m >= 0.219);
    CHECK(std::abs(out_rb.lookahead_y_m - 0.5 * 1.40 * out_rb.lookahead_x_m * out_rb.lookahead_x_m) < 0.005);

    // 41b) 24x13cm red no-entry at d_max = -0.10m (L_r = 0.20m) holds bypass past Ld = 0.25m,
    //      while regular cone at d_max = -0.10m uses standard cone_bypass_hold_after_m = 0.18m.
    line_follower::EdgeLaneConfig e41{};
    e41.nominal_lane_width_m = 0.44;
    e41.car_width_m = 0.182;
    e41.rear_axle_to_bumper_m = 0.20;
    e41.cone_bypass_hold_after_m = 0.18;
    EdgeLaneTracker trk_ne(e41);
    EdgeLaneTracker trk_cone(e41);

    line_follower::EdgeLaneResult base_str{};
    base_str.valid = true;
    base_str.measured_lane_width_m = 0.44;
    base_str.far_lane_width_m = 0.44;
    base_str.straight_free_len_m = 0.85;
    for (double d = 0.05; d <= 0.85 + 1e-6; d += 0.025) {
      base_str.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, 0.0, +0.22, -0.22, +0.10, -0.10});
      base_str.left_metric.push_back(line_follower::EdgeCenterPoint{d - 0.05, d, +0.22, +0.22, +0.22, +0.10, +0.10});
      base_str.right_metric.push_back(line_follower::EdgeCenterPoint{d - 0.05, d, -0.22, -0.22, -0.22, -0.10, -0.10});
    }
    auto res_ne = base_str;
    auto res_cone = base_str;
    line_follower::EdgeObstacleBox ne_tail{-0.34, -0.10, +0.02, +0.15, true, false, -1};
    line_follower::EdgeObstacleBox cone_tail{-0.23, -0.10, +0.02, +0.15, false, false, -1};
    trk_ne.apply_red_obstacles({ne_tail}, proj, 0.03, res_ne);
    trk_cone.apply_red_obstacles({cone_tail}, proj, 0.03, res_cone);

    auto y_at = [](const line_follower::EdgeLaneResult & r, double d_q) -> double {
      double best_y = 0.0, best_dd = 1e9;
      for (const auto & cp : r.centerline) {
        const double dd = std::abs(cp.d_m - d_q);
        if (dd < best_dd) { best_dd = dd; best_y = cp.y_m; }
      }
      return best_y;
    };
    CHECK(res_ne.has_active_no_entry);
    CHECK(y_at(res_ne, 0.25) < -0.05);          // no-entry STILL guards rear wheel past Ld=0.25m
    CHECK(std::abs(y_at(res_cone, 0.25)) < 1e-3);  // regular cone already returned cleanly

    // 41c) Angled dead-end approach keeps edge_dead_end_ahead=true WITHOUT straightening centerline
    auto r_ang = base_str;
    r_ang.heading_err_rad = 0.35;  // > 0.26 rad
    r_ang.kappa_near = 1.10;       // > 0.70
    r_ang.road_max_d_m = 0.38;
    r_ang.black_yellow_ratio = 0.55;
    const double y_before_back = r_ang.centerline.back().y_m;
    trk_ne.evaluate_and_truncate_dead_end_yellow(
      nullptr, W, H, W * 3, EdgeYellowCue{true, line_follower::EdgeImgBox{160, 220, 320, 12}, 0.34}, proj, r_ang);
    CHECK(r_ang.edge_dead_end_ahead);
    CHECK(std::abs(r_ang.centerline.back().y_m - y_before_back) < 1e-6);
  }

  // 42) Tactical curve-cone micro-reverse backup mode (FORK_S_CURVE tight cone + exit ahead of yellow)
  {
    // 42a) Replicate fork_202715 f=227 state: hard left k=+2.38, car pushed left (ey=+0.37m)
    //      with outer/right cone at d_min=0.17m, y=-0.10m -> tactical=true triggers edge_obs_rev
    //      and exits cleanly after >= 0.06m rollback; tactical=false keeps forward creep.
    BevDwaConfig c42{};
    c42.track_mode = "fork";
    c42.steering_controller_mode = "edge_arc";
    c42.rear_axle_to_bumper_m = 0.20;
    c42.car_width_m = 0.182;
    c42.enable_obs_realign_reverse = true;
    c42.obs_realign_trigger_dist_m = 0.14;
    c42.obs_realign_lat_margin_m = 0.010;
    c42.enable_curve_cone_tactical_reverse = true;
    c42.curve_cone_tactical_rev_dist_m = 0.06;

    line_follower::EdgeLaneResult r_pinned{};
    r_pinned.valid = true;
    r_pinned.measured_lane_width_m = 0.44;
    r_pinned.far_lane_width_m = 0.44;
    r_pinned.straight_free_len_m = 0.32;
    r_pinned.lat_err_m = +0.37;
    r_pinned.kappa_near = +2.10;
    r_pinned.kappa_far = +2.05;
    r_pinned.kappa_road = +2.10;
    for (double d = 0.05; d <= 0.55; d += 0.025) {
      const double ym = 0.37 + 0.5 * 2.10 * d * d;
      r_pinned.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, ym, ym + 0.22, ym - 0.22, ym + 0.10, ym - 0.10});
      r_pinned.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, ym - 0.22, ym + 0.22, ym - 0.10, ym + 0.10, ym, true});
    }
    line_follower::EdgeObstacleBox tricky_cone{0.19, 0.31, -0.17, -0.03, false, false};

    BevDwaConfig c42_std = c42;
    c42_std.enable_curve_cone_tactical_reverse = false;
    auto p42_std = std::make_unique<BevDwaPlanner>(c42_std);
    p42_std->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::BevDwaPlanResult r_std{};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p42_std->begin_edge_frame(pf, 0.04 * f);
      p42_std->update_ego_obstacle_queue({tricky_cone}, +2.10, r_pinned);
      r_std = p42_std->step_edge_arc(
        r_pinned, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(r_std.mode_tag != "edge_obs_rev");

    auto p42_tac = std::make_unique<BevDwaPlanner>(c42);
    p42_tac->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::BevDwaPlanResult r_tac{};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p42_tac->begin_edge_frame(pf, 0.04 * f);
      p42_tac->update_ego_obstacle_queue({tricky_cone}, +2.10, r_pinned);
      r_tac = p42_tac->step_edge_arc(
        r_pinned, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(r_tac.mode_tag == "edge_obs_rev");
    CHECK(r_tac.linear_speed_mps < 0.0);
    // Roll back 0.07m (> 0.06m tactical limit): exits micro-reverse cleanly
    VehiclePose2D p_rev{true, -0.04, 0.0, 0.0, -0.22, 0.0, 0.16};
    p42_tac->begin_edge_frame(p_rev, 0.16);
    p42_tac->update_ego_obstacle_queue({tricky_cone}, +2.10, r_pinned);
    const auto r_done = p42_tac->step_edge_arc(
      r_pinned, true, false, p_rev, {}, false, false, 0.0, 1e9, false, 0.16, 0.0, true);
    CHECK(r_done.mode_tag != "edge_obs_rev");
    // Advance past tactical cooldown (0.45s -> t=0.70): per-cone latch prevents repeat oscillation
    VehiclePose2D p_cd{true, -0.04, 0.0, 0.0, 0.20, 0.0, 0.70};
    p42_tac->begin_edge_frame(p_cd, 0.70);
    p42_tac->update_ego_obstacle_queue({tricky_cone}, +2.10, r_pinned);
    const auto r_after_cd = p42_tac->step_edge_arc(
      r_pinned, true, false, p_cd, {}, false, false, 0.0, 1e9, false, 0.70, 0.0, true);
    CHECK(r_after_cd.mode_tag != "edge_obs_rev");

    // 42b) Exit cone ahead of finish yellow line (cone d_min~0.16 < yellow_d=0.55) still allows micro-reverse
    auto p42_yel = std::make_unique<BevDwaPlanner>(c42);
    p42_yel->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    line_follower::BevDwaPlanResult r_yel{};
    for (int f = 1; f <= 3; ++f) {
      VehiclePose2D pf{true, 0.01 * f, 0.0, 0.0, 0.25, 0.0, 0.04 * f};
      p42_yel->begin_edge_frame(pf, 0.04 * f);
      p42_yel->update_ego_obstacle_queue({tricky_cone}, +2.10, r_pinned);
      r_yel = p42_yel->step_edge_arc(
        r_pinned, true, false, pf, {}, true, true, 0.55, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(r_yel.mode_tag == "edge_obs_rev");

    // 42c) Sharp left bend k=+2.80 with outer-right cone appearing at ego y=+0.03m due to curvature:
    //      tactical curved-lane check picks curve-inside pass (+1 -> w > 0 in reverse), not outer wall (-1)
    line_follower::EdgeLaneResult r_curve{};
    r_curve.valid = true;
    r_curve.measured_lane_width_m = 0.44;
    r_curve.far_lane_width_m = 0.44;
    r_curve.straight_free_len_m = 0.25;
    r_curve.lat_err_m = 0.0;
    r_curve.kappa_near = +2.80;
    r_curve.kappa_far = +2.80;
    r_curve.kappa_road = +2.80;
    for (double d = 0.05; d <= 0.55; d += 0.025) {
      const double ym = 0.5 * 2.80 * d * d;
      r_curve.centerline.push_back(line_follower::EdgeCenterPoint{
        d - 0.05, d, ym, ym + 0.22, ym - 0.22, ym + 0.10, ym - 0.10});
      r_curve.corridor_slices.push_back(line_follower::BevCorridorSlice{
        d, ym - 0.22, ym + 0.22, ym - 0.10, ym + 0.10, ym, true});
    }
    // At d=0.24, curve center ym ~ +0.081; outer-right cone centered at y=+0.03 > 0 has wider gap on LEFT (0.20 vs 0.10)
    line_follower::EdgeObstacleBox outer_curve_cone{0.18, 0.30, -0.04, +0.10, false, false};
    auto p42_dir = std::make_unique<BevDwaPlanner>(c42);
    p42_dir->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.30, 0.72, 0.0});
    line_follower::BevDwaPlanResult r_dir{};
    for (int f = 1; f <= 5; ++f) {
      VehiclePose2D pf{true, 0.008 * f, 0.0, 0.0, 0.30, 0.72, 0.04 * f};
      p42_dir->begin_edge_frame(pf, 0.04 * f);
      p42_dir->update_ego_obstacle_queue({outer_curve_cone}, +2.80, r_curve);
      r_dir = p42_dir->step_edge_arc(
        r_curve, true, false, pf, {}, false, false, 0.0, 1e9, false, 0.04 * f, 0.0, true);
    }
    CHECK(r_dir.mode_tag == "edge_obs_rev");
    CHECK(r_dir.yaw_rate_rps > 0.0);
  }

  // 43) Manual fork/roundabout branch switch (fork_manual_branch: -1 Left / 0 Auto / +1 Right)
  {
    GroundDetection d_left2{SemanticObjectType::BONUS_DIGIT, 2, 0.92, 0.35, +0.14, 0.04, 0.04, 1, 0.1};
    GroundDetection d_right8{SemanticObjectType::BONUS_DIGIT, 8, 0.92, 0.35, -0.14, 0.04, 0.04, 2, 0.1};

    // 43a) Auto (0): chooses right (+1) when right digit 8 > left digit 2
    BevDwaConfig c43{};
    c43.track_mode = "fork";
    c43.steering_controller_mode = "edge_arc";
    c43.fork_min_votes = 2;
    c43.fork_manual_branch = 0;
    auto p_auto = std::make_unique<BevDwaPlanner>(c43);
    p_auto->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    p_auto->update_fork_votes({d_left2, d_right8}, true);
    p_auto->update_fork_votes({d_left2, d_right8}, true);
    CHECK(p_auto->finalize_fork_decision() == +1);
    CHECK(p_auto->phase() == line_follower::TopologyPhase::FORK_RIGHT_ENTER);

    // 43b) Force Left (-1): overrides right=8 vs left=2, yet still returns 0 at straight yellow (no digits)
    c43.fork_manual_branch = -1;
    auto p_left = std::make_unique<BevDwaPlanner>(c43);
    p_left->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0});
    CHECK(p_left->finalize_fork_decision() == 0);
    p_left->update_fork_votes({d_left2, d_right8}, true);
    p_left->update_fork_votes({d_left2, d_right8}, true);
    CHECK(p_left->finalize_fork_decision() == -1);
    CHECK(p_left->phase() == line_follower::TopologyPhase::FORK_LEFT_UTURN);

    // 43c) Force Right (+1) on autonomous no-digit split via public step_edge_arc
    c43.fork_manual_branch = +1;
    auto p_split = std::make_unique<BevDwaPlanner>(c43);
    p_split->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.40, +0.20, 0.0});
    line_follower::EdgeLaneResult r_lean = rs;
    r_lean.straight_free_len_m = 0.80;
    for (auto & sl : r_lean.corridor_slices) {
      sl.y_target = 0.08;
    }
    for (auto & cp : r_lean.centerline) {
      cp.y_m = 0.08;
    }
    line_follower::EdgeLaneResult r_split = r_lean;
    r_split.measured_lane_width_m = 0.68;
    r_split.far_lane_width_m = 0.72;
    r_split.left_branch_open = true;
    r_split.right_branch_open = true;
    for (int f = 1; f <= 16; ++f) {
      const double t_sp = 0.15 * f;
      const double x_sp = 0.15 * f;
      VehiclePose2D pf{true, x_sp, 0.0, 0.0, 0.40, +0.20, t_sp};
      p_split->begin_edge_frame(pf, t_sp);
      p_split->step_edge_arc(
        (f >= 13) ? r_split : r_lean,
        false, false, pf, {}, false, false, 0.0, 1e9, false, t_sp, 0.0, true);
    }
    CHECK(p_split->phase() == line_follower::TopologyPhase::FORK_RIGHT_ENTER);
    CHECK(p_split->committed_branch() == +1);
  }

  // 44) Pure curvature-gated switches: enable_curve_cone_inner_guard & enable_sharp_curve_agile_steer
  {
    // 44a) curve_cone_inner_guard: on k=-2.0 outer-left cone (pass_side=-1 -> right curve inside),
    //      reserve extra inner black-border clearance & avoid pushing into inner line; ZERO change on k=0
    line_follower::GroundProjector gp44{};
    line_follower::EdgeLaneConfig ec_off{};
    ec_off.car_width_m = 0.182;
    ec_off.rear_axle_to_bumper_m = 0.20;
    ec_off.cone_margin_m = 0.030;
    ec_off.cone_bypass_wall_margin_m = 0.030;
    ec_off.enable_curve_cone_inner_guard = false;
    line_follower::EdgeLaneConfig ec_on = ec_off;
    ec_on.enable_curve_cone_inner_guard = true;

    auto make_bend = [&](double k_val) {
      line_follower::EdgeLaneResult r{};
      r.valid = true;
      r.measured_lane_width_m = 0.44;
      r.far_lane_width_m = 0.44;
      r.kappa_near = k_val;
      r.kappa_far = k_val;
      r.kappa_road = k_val;
      for (double d = 0.04; d <= 0.72; d += 0.02) {
        const double ym = 0.5 * k_val * d * d;
        r.centerline.push_back(line_follower::EdgeCenterPoint{
          d - 0.04, d, ym, ym + 0.22, ym - 0.22, ym + 0.10, ym - 0.10});
      }
      return r;
    };

    line_follower::EdgeObstacleBox outer_l_cone{0.35, 0.47, 0.05 + 0.5 * (-2.0) * 0.41 * 0.41, 0.19 + 0.5 * (-2.0) * 0.41 * 0.41, false, false, -1};
    auto r_curve_off = make_bend(-2.0);
    auto r_curve_on = make_bend(-2.0);
    line_follower::EdgeLaneTracker trk_off(ec_off);
    line_follower::EdgeLaneTracker trk_on(ec_on);
    trk_off.apply_red_obstacles({outer_l_cone}, gp44, 0.033, r_curve_off);
    trk_on.apply_red_obstacles({outer_l_cone}, gp44, 0.033, r_curve_on);

    size_t idx_cone = r_curve_off.centerline.size() / 2U;
    double best_dc = 1e9;
    for (size_t i = 0; i < r_curve_off.centerline.size(); ++i) {
      const double dc = std::abs(r_curve_off.centerline[i].d_m - 0.41);
      if (dc < best_dc) { best_dc = dc; idx_cone = i; }
    }
    CHECK(r_curve_on.centerline[idx_cone].y_m > r_curve_off.centerline[idx_cone].y_m + 0.010);

    // Straight road k=0.0: inner guard is strictly gated OFF -> identical trajectory
    line_follower::EdgeObstacleBox str_cone{0.35, 0.47, +0.05, +0.19, false, false, -1};
    auto r_str_off = make_bend(0.0);
    auto r_str_on = make_bend(0.0);
    trk_off.reset();
    trk_on.reset();
    trk_off.apply_red_obstacles({str_cone}, gp44, 0.033, r_str_off);
    trk_on.apply_red_obstacles({str_cone}, gp44, 0.033, r_str_on);
    CHECK(std::abs(r_str_on.centerline[idx_cone].y_m - r_str_off.centerline[idx_cone].y_m) < 1e-9);

    // 44b) enable_sharp_curve_agile_steer: larger |delta_kappa| on |k|>=1.05, identical on straight k=0.0
    BevDwaConfig c44_off{};
    c44_off.steering_controller_mode = "edge_arc";
    c44_off.edge_max_dk_rate = 16.0;
    c44_off.enable_sharp_curve_agile_steer = false;
    BevDwaConfig c44_on = c44_off;
    c44_on.enable_sharp_curve_agile_steer = true;

    auto make_res_edge = [&](double k_val) {
      auto er = make_bend(k_val);
      for (const auto & cp : er.centerline) {
        er.corridor_slices.push_back(line_follower::BevCorridorSlice{
          cp.d_m, cp.y_raw_right, cp.y_raw_left, cp.y_safe_right, cp.y_safe_left, cp.y_m, true});
      }
      return er;
    };
    auto p44_off = std::make_unique<BevDwaPlanner>(c44_off);
    auto p44_on = std::make_unique<BevDwaPlanner>(c44_on);
    auto r_str_edge = make_res_edge(0.0);
    auto r_sh_edge = make_res_edge(-2.0);
    p44_off->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0});
    p44_on->reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.35, 0.0, 0.0});
    const auto s_off = p44_off->step_edge_arc(r_str_edge, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.35, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
    const auto s_on = p44_on->step_edge_arc(r_str_edge, false, false, VehiclePose2D{true, 0.02, 0.0, 0.0, 0.35, 0.0, 0.05}, {}, false, false, 0.0, 1e9, false, 0.05);
    CHECK(std::abs(s_off.chosen_kappa - s_on.chosen_kappa) < 1e-9);
    const auto k_off = p44_off->step_edge_arc(r_sh_edge, false, false, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.35, 0.0, 0.10}, {}, false, false, 0.0, 1e9, false, 0.10);
    const auto k_on = p44_on->step_edge_arc(r_sh_edge, false, false, VehiclePose2D{true, 0.05, 0.0, 0.0, 0.35, 0.0, 0.10}, {}, false, false, 0.0, 1e9, false, 0.10);
    CHECK(std::abs(k_on.chosen_kappa) > std::abs(k_off.chosen_kappa) + 0.10);
  }

  // 45) Concentric curve expansion, trajectory-gated cone ignore, shadow edge guard & odom freeze fallback
  {
    // 45a) enable_concentric_curve_mode expands outward on R_c=0.45m left curve (outward = -y) & clamps safely
    EdgeLaneConfig ec_con_off{};
    ec_con_off.enable_concentric_curve_mode = false;
    EdgeLaneConfig ec_con_on = ec_con_off;
    ec_con_on.enable_concentric_curve_mode = true;
    ec_con_on.curve_expand_gain = 0.032;
    ec_con_on.curve_expand_max_m = 0.055;

    EdgeLaneTracker trk_coff(ec_con_off);
    EdgeLaneTracker trk_con(ec_con_on);
    const auto rc_off = trk_coff.track(
      curve_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    const auto rc_on = trk_con.track(
      curve_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(rc_off.valid && rc_on.valid);
    CHECK(rc_on.centerline.size() == rc_off.centerline.size());
    bool saw_outward = false;
    for (size_t i = 0; i < rc_on.centerline.size(); ++i) {
      const auto & cp = rc_on.centerline[i];
      CHECK(cp.y_m >= cp.y_safe_right - 1e-9 && cp.y_m <= cp.y_safe_left + 1e-9);
      if (cp.d_m >= 0.30 && cp.d_m <= 0.55 && cp.y_m < rc_off.centerline[i].y_m - 0.015) {
        saw_outward = true;
      }
    }
    CHECK(saw_outward);

    // 45b) Trajectory-gated curve cone ignore + blocking minimal graze + is_no_entry never ignored
    line_follower::GroundProjector gp45{};
    EdgeLaneConfig ec45_off{};
    ec45_off.car_width_m = 0.182;
    ec45_off.cone_margin_m = 0.030;
    ec45_off.no_entry_margin_m = 0.045;
    ec45_off.enable_concentric_curve_mode = false;
    EdgeLaneConfig ec45_on = ec45_off;
    ec45_on.enable_concentric_curve_mode = true;
    ec45_on.curve_cone_ignore_margin_m = 0.015;

    auto make_bend45 = [&](double k_val) {
      line_follower::EdgeLaneResult r{};
      r.valid = true;
      r.measured_lane_width_m = 0.44;
      r.far_lane_width_m = 0.44;
      r.kappa_near = k_val;
      r.kappa_far = k_val;
      r.kappa_road = k_val;
      r.left_metric.push_back(line_follower::EdgeCenterPoint{0.0, 0.40, 0.06, 0.0, 0.0, 0.0, 0.0});
      r.right_metric.push_back(line_follower::EdgeCenterPoint{0.0, 0.40, -0.38, 0.0, 0.0, 0.0, 0.0});
      for (double d = 0.04; d <= 0.72; d += 0.02) {
        const double ym = 0.5 * k_val * d * d;
        r.centerline.push_back(line_follower::EdgeCenterPoint{
          d - 0.04, d, ym, ym + 0.22, ym - 0.22, ym + 0.19, ym - 0.19});
      }
      return r;
    };
    const EdgeObstacleBox non_block_cone{0.36, 0.44, -0.36, -0.30, false, false, 0};
    EdgeObstacleBox non_block_ne = non_block_cone;
    non_block_ne.is_no_entry = true;
    const EdgeObstacleBox outer_thin_cone{0.36, 0.44, -0.050, +0.010, false, false, 0};
    const EdgeObstacleBox block_cone{0.36, 0.44, -0.26, -0.20, false, false, 0};

    EdgeLaneTracker t45_off(ec45_off);
    EdgeLaneTracker t45_on(ec45_on);
    auto rb_off = make_bend45(-2.0);
    auto rb_on = make_bend45(-2.0);
    auto rb_ne = make_bend45(-2.0);
    auto rb_swp = make_bend45(-2.0);
    auto rb_blk = make_bend45(-2.0);
    const auto rb_base = make_bend45(-2.0);

    t45_off.apply_red_obstacles({non_block_cone}, gp45, 0.033, rb_off);
    t45_on.apply_red_obstacles({non_block_cone}, gp45, 0.033, rb_on);
    CHECK(rb_off.has_active_cone);
    CHECK(!rb_on.has_active_cone);
    for (size_t i = 0; i < rb_on.centerline.size(); ++i) {
      CHECK(std::abs(rb_on.centerline[i].y_m - rb_base.centerline[i].y_m) < 1e-9);
    }

    // Outer-curve cone with static clr=0.029m (>0.015m) MUST NOT be ignored once swept clearance is deducted!
    t45_on.reset();
    t45_on.apply_red_obstacles({outer_thin_cone}, gp45, 0.033, rb_swp);
    CHECK(rb_swp.has_active_cone);

    t45_on.reset();
    t45_on.apply_red_obstacles({non_block_ne}, gp45, 0.033, rb_ne);
    CHECK(rb_ne.has_active_no_entry);  // is_no_entry is NEVER ignored!

    t45_on.reset();
    t45_on.apply_red_obstacles({block_cone}, gp45, 0.033, rb_blk);
    CHECK(rb_blk.has_active_cone);
    double max_shift_blk = 0.0;
    for (size_t i = 0; i < rb_blk.centerline.size(); ++i) {
      max_shift_blk = std::max(max_shift_blk, rb_blk.centerline[i].y_m - rb_base.centerline[i].y_m);
      CHECK(rb_blk.centerline[i].y_m <= rb_blk.centerline[i].y_safe_left + 1e-9);
    }
    CHECK(max_shift_blk > 0.015);

    // 45c) enable_shadow_edge_guard penetrates outer lighting shadow vs legacy early truncation
    const auto shadow_lane_img = make_bgr([](int, int, double d, double y, uint8_t & b, uint8_t & g, uint8_t & r) {
      if (d < 0.01 || d > 1.5) { return; }
      const double ay = std::abs(y);
      if (ay <= 0.105) {
        b = 225; g = 225; r = 225;
      } else if (ay <= 0.215) {
        b = 112; g = 112; r = 112;  // dim outer-side shadow (lum=112 < dark_thresh, wider than sticker peek & 18px wall check)
      } else if (ay <= 0.245) {
        b = 25; g = 25; r = 25;
      } else {
        b = 175; g = 55; r = 20;
      }
    });
    EdgeLaneConfig es_off{};
    es_off.enable_shadow_edge_guard = false;
    EdgeLaneConfig es_on = es_off;
    es_on.enable_shadow_edge_guard = true;
    EdgeLaneTracker trk_soff(es_off);
    EdgeLaneTracker trk_son(es_on);
    const auto rs_off = trk_soff.track(
      shadow_lane_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    const auto rs_on = trk_son.track(
      shadow_lane_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(rs_off.valid && rs_on.valid);
    CHECK(rs_off.measured_lane_width_m < 0.25);
    CHECK(rs_on.measured_lane_width_m > 0.34);

    // 45d) enable_odom_freeze_fallback: open-road suppresses false stall escape; blocked still escapes
    auto make_open_res = [&](double free_len, bool has_obs, double obs_d) {
      line_follower::EdgeLaneResult r{};
      r.valid = true;
      r.measured_lane_width_m = 0.44;
      r.far_lane_width_m = 0.44;
      r.straight_free_len_m = free_len;
      r.has_active_cone = has_obs;
      r.nearest_obs_d_min_m = obs_d;
      r.nearest_obs_d_max_m = obs_d + 0.10;
      for (double d = 0.04; d <= std::max(0.24, free_len); d += 0.02) {
        r.centerline.push_back(line_follower::EdgeCenterPoint{
          d - 0.04, d, 0.0, 0.22, -0.22, 0.19, -0.19});
        r.corridor_slices.push_back(line_follower::BevCorridorSlice{
          d, -0.22, 0.22, -0.19, 0.19, 0.0, true});
      }
      return r;
    };
    BevDwaConfig c45_off{};
    c45_off.steering_controller_mode = "edge_arc";
    c45_off.cruise_speed_mps = 0.45;
    c45_off.enable_anti_stall_escape = true;
    c45_off.stall_detect_sec = 0.30;
    c45_off.enable_odom_freeze_fallback = false;
    BevDwaConfig c45_on = c45_off;
    c45_on.enable_odom_freeze_fallback = true;

    BevDwaPlanner pf_off(c45_off);
    BevDwaPlanner pf_on(c45_on);
    const auto r_open = make_open_res(0.85, false, 99.0);
    const auto r_blk_obs = make_open_res(0.26, true, 0.20);
    pf_off.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    pf_on.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    bool saw_off_escape = false;
    bool saw_on_escape_open = false;
    for (int step = 1; step <= 12; ++step) {
      const double t = 0.05 * step;
      const VehiclePose2D frozen_pose{true, 0.0, 0.0, 0.0, 0.0, 0.0, t};
      pf_off.begin_edge_frame(frozen_pose, t);
      const auto out_off = pf_off.step_edge_arc(
        r_open, false, false, frozen_pose, {}, false, false, 0.0, 1e9, false, t);
      if (out_off.escape_active) { saw_off_escape = true; }

      pf_on.begin_edge_frame(frozen_pose, t);
      const auto out_on = pf_on.step_edge_arc(
        r_open, false, false, frozen_pose, {}, false, false, 0.0, 1e9, false, t);
      if (out_on.escape_active) { saw_on_escape_open = true; }
    }
    CHECK(saw_off_escape);
    CHECK(!saw_on_escape_open);

    bool saw_on_escape_blocked = false;
    for (int step = 13; step <= 24; ++step) {
      const double t = 0.05 * step;
      const VehiclePose2D frozen_pose{true, 0.0, 0.0, 0.0, 0.0, 0.0, t};
      pf_on.begin_edge_frame(frozen_pose, t);
      const auto out_blk = pf_on.step_edge_arc(
        r_blk_obs, false, false, frozen_pose, {}, false, false, 0.0, 1e9, false, t);
      if (out_blk.escape_active) { saw_on_escape_blocked = true; }
    }
    CHECK(saw_on_escape_blocked);
  }
}

void test_geometric_glare_straightening()
{
  using namespace line_follower;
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
  std::vector<uint8_t> bulge_img(static_cast<size_t>(W * H * 3), 0);
  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      double d = 0.0, y = 0.0;
      uint8_t b = 205, g = 205, r = 205;
      if (proj.pixel_to_ground(static_cast<double>(u), static_cast<double>(v), d, y)) {
        if (d >= 0.01 && d <= 1.5) {
          double y_left_edge = +0.215;
          if (d >= 0.22 && d <= 0.56) {
            const double ph = std::sin(3.14159265358979 * (d - 0.22) / 0.34);
            y_left_edge -= 0.065 * ph;  // single-side glare/crease indentation up to 6.5 cm
          }
          if (y >= -0.215 && y <= y_left_edge) {
            b = 225; g = 225; r = 225;
          } else if (y >= -0.245 && y <= y_left_edge + 0.030) {
            b = 25; g = 25; r = 25;
          } else if (std::abs(y) <= 0.42) {
            b = 175; g = 55; r = 20;
          }
        }
      }
      const size_t idx = static_cast<size_t>((v * W + u) * 3);
      bulge_img[idx + 0] = b;
      bulge_img[idx + 1] = g;
      bulge_img[idx + 2] = r;
    }
  }

  EdgeLaneConfig cfg_off{};
  cfg_off.enable_edge_geo_straightener = false;
  EdgeLaneConfig cfg_on = cfg_off;
  cfg_on.enable_edge_geo_straightener = true;
  EdgeLaneTracker trk_off(cfg_off);
  EdgeLaneTracker trk_on(cfg_on);
  const auto res_off = trk_off.track(
    bulge_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
  const auto res_on = trk_on.track(
    bulge_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
  CHECK(res_off.valid && res_on.valid);

  auto max_abs_y = [](const std::vector<EdgeCenterPoint> & cl) {
    double m = 0.0;
    for (const auto & pt : cl) {
      if (pt.d_m >= 0.16 && pt.d_m <= 0.68) {
        m = std::max(m, std::abs(pt.y_m));
      }
    }
    return m;
  };
  const double err_off = max_abs_y(res_off.centerline);
  const double err_on = max_abs_y(res_on.centerline);
  CHECK(err_off > 0.020);
  CHECK(err_on < err_off - 0.006);

  // Border red cone sitting on the outer wall of a right bend keeps outer metric edge continuous past cone
  const double R_bc = 0.70;
  std::vector<uint8_t> border_cone_img(static_cast<size_t>(W * H * 3), 0);
  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      double d = 0.0, y = 0.0;
      uint8_t b = 205, g = 205, r = 205;
      if (proj.pixel_to_ground(static_cast<double>(u), static_cast<double>(v), d, y)) {
        if (d >= 0.01 && d <= 1.5) {
          const double radial = std::hypot(d, y + R_bc) - R_bc;
          // Border cone spans outer-left curved band d in [0.30, 0.44] (and tall 3D height occluding left border)
          if (d >= 0.30 && d <= 0.44 && radial >= 0.12 && radial <= 0.235) {
            b = 20; g = 25; r = 220;
          } else if (std::abs(radial) <= 0.215) {
            b = 225; g = 225; r = 225;
          } else if (std::abs(radial) <= 0.245) {
            b = 25; g = 25; r = 25;
          } else if (std::abs(radial) <= 0.42) {
            b = 175; g = 55; r = 20;
          }
        }
      }
      const size_t idx = static_cast<size_t>((v * W + u) * 3);
      border_cone_img[idx + 0] = b;
      border_cone_img[idx + 1] = g;
      border_cone_img[idx + 2] = r;
    }
  }
  trk_on.reset();
  const auto res_bc = trk_on.track(
    border_cone_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
  CHECK(res_bc.valid);
  CHECK(res_bc.measured_lane_width_m < 0.50);
  CHECK(res_bc.left_metric.size() >= 8U);
}

void test_geometric_regularizer_clean_road_noop()
{
  using namespace line_follower;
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
  for (double k_bend : {0.0, 1.40}) {
    std::vector<uint8_t> clean_img(static_cast<size_t>(W * H * 3), 0);
    for (int v = 0; v < H; ++v) {
      for (int u = 0; u < W; ++u) {
        double d = 0.0, y = 0.0;
        uint8_t b = 205, g = 205, r = 205;
        if (proj.pixel_to_ground(static_cast<double>(u), static_cast<double>(v), d, y)) {
          if (d >= 0.01 && d <= 1.5) {
            const double dy = (std::abs(k_bend) < 1e-6) ?
              std::abs(y) :
              std::abs(std::hypot(d, y - 1.0 / k_bend) - std::abs(1.0 / k_bend));
            if (dy <= 0.215) {
              b = 225; g = 225; r = 225;
            } else if (dy <= 0.245) {
              b = 25; g = 25; r = 25;
            } else if (dy <= 0.42) {
              b = 175; g = 55; r = 20;
            }
          }
        }
        const size_t idx = static_cast<size_t>((v * W + u) * 3);
        clean_img[idx + 0] = b;
        clean_img[idx + 1] = g;
        clean_img[idx + 2] = r;
      }
    }
    EdgeLaneConfig c_off{};
    c_off.enable_edge_geo_straightener = false;
    EdgeLaneConfig c_on = c_off;
    c_on.enable_edge_geo_straightener = true;
    EdgeLaneTracker trk_off(c_off);
    EdgeLaneTracker trk_on(c_on);
    const auto r_off = trk_off.track(
      clean_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    const auto r_on = trk_on.track(
      clean_img.data(), W, H, W * 3, proj, {}, EdgeYellowCue{}, {}, 0, false, 0.033);
    CHECK(r_off.valid && r_on.valid);
    CHECK(r_off.centerline.size() == r_on.centerline.size());
    for (size_t i = 0; i < r_off.centerline.size(); ++i) {
      CHECK(std::abs(r_on.centerline[i].y_m - r_off.centerline[i].y_m) < 1e-9);
    }
  }
}

void test_fork_digit_exits_under_frozen_odom()
{
  using namespace line_follower;
  BevDwaConfig cfg{};
  cfg.track_mode = "roundabout";
  cfg.steering_controller_mode = "edge_arc";
  cfg.fork_min_votes = 2;
  cfg.enable_fork_digit_capture = true;
  cfg.enable_odom_freeze_fallback = true;
  cfg.fork_digit_overshoot_m = 0.05;
  cfg.fork_digit_max_dist_m = 0.70;
  cfg.cruise_speed_mps = 0.42;

  BevDwaPlanner pl(cfg);
  pl.reset(0.0, VehiclePose2D{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
  GroundDetection rb_l{SemanticObjectType::BONUS_DIGIT, 2, 0.90, 0.35, +0.11, 0.04, 0.04, 1, 0.05};
  GroundDetection rb_r{SemanticObjectType::BONUS_DIGIT, 7, 0.92, 0.35, -0.11, 0.04, 0.04, 2, 0.05};
  pl.update_fork_votes({rb_l, rb_r}, true);
  pl.update_fork_votes({rb_l, rb_r}, true);
  CHECK(pl.finalize_fork_decision() == +1);

  line_follower::EdgeLaneResult rb_road{};
  rb_road.valid = true;
  rb_road.measured_lane_width_m = 0.56;
  rb_road.far_lane_width_m = 0.64;
  rb_road.straight_free_len_m = 0.40;
  for (double d = 0.04; d <= 0.75; d += 0.025) {
    rb_road.centerline.push_back(line_follower::EdgeCenterPoint{
      d - 0.04, d, 0.0, 0.28, -0.28, 0.22, -0.22});
    rb_road.corridor_slices.push_back(line_follower::BevCorridorSlice{
      d, -0.28, 0.28, -0.22, 0.22, 0.0, true});
  }

  bool saw_active = false;
  bool exited_cleanly = false;
  double exit_t = 99.0;
  const VehiclePose2D frozen_pose{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int step = 1; step <= 40; ++step) {
    const double t = 0.05 * step;
    pl.begin_edge_frame(frozen_pose, t);
    const auto out = pl.step_edge_arc(
      rb_road, false, false, frozen_pose, {}, false, false, 0.0, 1e9, false, t);
    if (out.fork_digit_capture_active) {
      saw_active = true;
    } else if (saw_active && !exited_cleanly) {
      exited_cleanly = true;
      exit_t = t;
      break;
    }
  }
  CHECK(saw_active);
  CHECK(exited_cleanly);
  CHECK(exit_t <= 1.70);
}

void test_launch_yellow_approach_no_false_escape()
{
  using namespace line_follower;
  BevDwaConfig cfg{};
  cfg.track_mode = "roundabout";
  cfg.steering_controller_mode = "edge_arc";
  cfg.enable_anti_stall_escape = true;
  cfg.enable_odom_freeze_fallback = true;
  cfg.stall_detect_sec = 0.60;
  cfg.cruise_speed_mps = 0.40;

  line_follower::EdgeLaneResult open_road{};
  open_road.valid = true;
  open_road.measured_lane_width_m = 0.44;
  open_road.far_lane_width_m = 0.44;
  open_road.straight_free_len_m = 0.85;
  for (double d = 0.04; d <= 0.86; d += 0.025) {
    open_road.centerline.push_back(line_follower::EdgeCenterPoint{
      d - 0.04, d, 0.0, 0.22, -0.22, 0.19, -0.19});
    open_road.corridor_slices.push_back(line_follower::BevCorridorSlice{
      d, -0.22, 0.22, -0.19, 0.19, 0.0, true});
  }

  BevDwaPlanner pl(cfg);
  const VehiclePose2D frozen_pose{true, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  pl.reset(0.0, frozen_pose);

  // 1) Launch approaching Y1 at 0.50m for 1.40s with frozen /odom -> must NOT trigger reverse escape
  bool saw_yellow_escape = false;
  for (int step = 1; step <= 28; ++step) {
    const double t = 0.05 * step;
    pl.begin_edge_frame(frozen_pose, t);
    const auto out = pl.step_edge_arc(
      open_road, false, false, frozen_pose, {}, true, true, 0.50, 1e9, false, t);
    if (out.escape_active) {
      saw_yellow_escape = true;
    }
  }
  CHECK(!saw_yellow_escape);

  // 2) Open road without yellow: suppressed within 2.5s cap, then triggers genuine escape by 4.0s
  bool saw_early_escape = false;
  bool saw_late_escape = false;
  for (int step = 29; step <= 108; ++step) {
    const double t = 0.05 * step;
    pl.begin_edge_frame(frozen_pose, t);
    const auto out = pl.step_edge_arc(
      open_road, false, false, frozen_pose, {}, false, false, 0.0, 1e9, false, t);
    const double open_elapsed = t - 1.40;
    if (open_elapsed <= 2.30 && out.escape_active) {
      saw_early_escape = true;
    }
    if (open_elapsed > 2.50 && out.escape_active) {
      saw_late_escape = true;
      break;
    }
  }
  CHECK(!saw_early_escape);
  CHECK(saw_late_escape);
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
  test_edge_lane_tracker_and_arc_solver();
  test_geometric_glare_straightening();
  test_geometric_regularizer_clean_road_noop();
  test_fork_digit_exits_under_frozen_odom();
  test_launch_yellow_approach_no_false_escape();
  std::cout << "ALL_FINALS_CPP_TESTS_PASSED" << std::endl;
  return 0;
}
