#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "line_follower/finals_types.hpp"

namespace line_follower
{

struct EdgeLaneResult;
struct EdgeObstacleBox;

// ============================================================================
// Pure C++17 First-Principles BEV Occupancy + Topology Compass + Ackermann DWA
// + Real-Car Execution Layer (Zero OpenCV / Zero ROS2 dependencies)
//
// Grid coordinate convention (bumper-centered, ROS REP-103):
//   d_m in [kBevDMin, kBevDMax) = [-0.35m, +1.25m], +d = forward ahead of bumper
//   y_m in [kBevYMin, kBevYMax) = [-0.80m, +0.80m], +y = LEFT, -y = RIGHT
//   Resolution = 0.01 m/cell -> 160 x 160 cells (25,600 bytes)
//     row = floor((d_m - kBevDMin) / kBevRes)   (0 = rear -0.35m, 159 = +1.24m)
//     col = floor((kBevYMax - y_m) / kBevRes)   (0 = left +0.80m, 159 = right -0.79m)
// ============================================================================

constexpr int kBevRows = 160;
constexpr int kBevCols = 160;
constexpr int kBevCells = kBevRows * kBevCols;
constexpr double kBevRes = 0.01;
constexpr double kBevDMin = -0.35;
constexpr double kBevDMax = kBevDMin + kBevRows * kBevRes;  // +1.25 m
constexpr double kBevYMin = -0.80;
constexpr double kBevYMax = kBevYMin + kBevCols * kBevRes;  // +0.80 m

enum BevCellType : uint8_t
{
  BEV_UNKNOWN = 0,
  BEV_FREE = 1,
  BEV_WALL_BLUE = 2,
  BEV_OBS_CONE = 3,
  BEV_OBS_NO_ENTRY = 4
};

enum class TopologyPhase
{
  CRUISE_START = 0,
  FORK_RIGHT_ENTER,
  FORK_RIGHT_STEM,
  FORK_T_RIGHT_TURN,
  FORK_LEFT_UTURN,
  FORK_S_CURVE,
  RB1_APPROACH,
  RB1_ACTIVE,
  RB_UTURN,
  RB2_APPROACH,
  RB2_ACTIVE,
  RB2_EXIT
};

inline const char * topology_phase_to_string(TopologyPhase phase)
{
  switch (phase) {
    case TopologyPhase::CRUISE_START: return "cruise_start";
    case TopologyPhase::FORK_RIGHT_ENTER: return "fork_R_enter";
    case TopologyPhase::FORK_RIGHT_STEM: return "fork_R_stem";
    case TopologyPhase::FORK_T_RIGHT_TURN: return "fork_T_right";
    case TopologyPhase::FORK_LEFT_UTURN: return "fork_L_uturn";
    case TopologyPhase::FORK_S_CURVE: return "fork_S_curve";
    case TopologyPhase::RB1_APPROACH: return "rb1_approach";
    case TopologyPhase::RB1_ACTIVE: return "rb1_active";
    case TopologyPhase::RB_UTURN: return "rb_uturn";
    case TopologyPhase::RB2_APPROACH: return "rb2_approach";
    case TopologyPhase::RB2_ACTIVE: return "rb2_active";
    case TopologyPhase::RB2_EXIT: return "rb2_exit";
    default: return "unknown";
  }
}

struct BevDwaConfig
{
  // Track mode ("fork" | "roundabout")
  std::string track_mode{"fork"};

  // Steering controller mode ("edge_arc" | "pure_pursuit" | "dwa")
  std::string steering_controller_mode{"edge_arc"};
  double pp_lookahead_base_m{0.22};
  double pp_lookahead_speed_gain{0.22};
  double pp_curv_ff_gain{0.30};

  // Real-measured Wheeltec mini_akm physical geometry & asymmetric steering limits
  double wheelbase_m{0.1395};
  double car_width_m{0.191};
  double car_length_m{0.280};
  double rear_axle_to_bumper_m{0.180};
  double kappa_max_left{2.38};   // Measured +18.0 deg -> R_min_left  ~= 0.42 m
  double kappa_max_right{2.80};  // Measured -21.4 deg -> R_min_right ~= 0.36 m
  double max_yaw_rate{1.60};
  double servo_slew_rps2{2.70};

  // Control latency compensation & IMU yaw-rate inner loop
  double control_latency_s{0.15};
  double imu_yaw_kp{0.0};
  double large_angle_boost_max{0.18};
  double steer_launch_v_floor{0.16};

  // Safe Corridor + Curve-Arc Curvature Feedforward + Regulated Pure Pursuit
  double lookahead_min_m{0.28};
  double lookahead_time_s{0.65};
  double curv_ff_gain{0.55};
  double stanley_k_y{1.20};
  double border_margin_m{0.020};
  double cone_margin_m{0.025};
  double no_entry_margin_m{0.035};

  // Speed envelope (single clean physics pipeline)
  double cruise_speed_mps{0.44};
  double clear_straight_speed_mps{0.56};
  bool enable_clear_straight_boost{false};
  double min_speed_mps{0.0};
  double max_speed_mps{0.80};
  double max_lat_accel_mps2{0.42};
  double max_accel_mps2{0.90};
  double max_decel_mps2{2.00};
  double obstacle_speed_mps{0.26};
  double no_entry_speed_mps{0.22};
  double corner_approach_speed_mps{0.26};
  double creep_speed_mps{0.14};

  // BEV blind-zone rolling local map (covers side + rear wheels, erased instantly by live road)
  double bev_memory_ttl_sec{1.50};
  double forward_memory_ttl_sec{0.40};  // Task6: shorter TTL for cells ahead of the car (kill rotation saw-tooth)
  double centerline_bias{0.60};

  // Corridor rollout geometry & physical-footprint hard margins (zero artificial bloat)
  int num_arc_samples{29};
  double rollout_horizon_m{0.85};
  double rollout_step_m{0.025};
  double wall_hard_margin_m{0.003};
  double cone_hard_margin_m{0.004};
  double no_entry_hard_margin_m{0.008};
  double rear_wall_hard_margin_m{-0.006};
  double rear_cone_hard_margin_m{0.000};
  double rear_no_entry_hard_margin_m{0.004};
  double wall_soft_margin_m{0.055};
  double cone_soft_margin_m{0.050};
  double no_entry_soft_margin_m{0.065};
  double wall_soft_weight{20.0};
  double cone_soft_weight{12.0};
  double no_entry_soft_weight{35.0};
  double safe_len_weight{4.2};
  double heading_weight{1.8};
  double wrong_way_penalty{4.5};
  double branch_bias_weight{6.5};
  double smooth_weight{0.35};
  double center_bias_weight{0.25};

  // Fork & straight bonus digit strategy (debounced & non-twitchy)
  int fork_outer_branch{-1};
  double fork_outer_time_penalty_s{3.0};
  int fork_min_votes{2};
  double digit_min_conf{0.35};
  double digit_bonus_weight{0.45};
  // Task7: smooth speed cap while resolving digit identity in the golden window d in [0.22,0.60]m
  double digit_approach_speed_mps{0.20};
  double digit_repel_weight{0.95};
  bool allow_dual_digit_cover{false};
  double max_digit_lateral_shift_m{0.12};
  double digit_commit_dist_m{0.48};
  int digit_min_confirm_obs{2};
  double digit_pass_hold_m{0.18};
  double digit_plateau_half_len_m{0.06};
  double digit_border_margin_m{0.015};
  double obs_digit_sep_m{0.15};
  bool enable_fork_digit_capture{true};
  double fork_digit_overshoot_m{0.06};
  double fork_digit_max_dist_m{0.45};

  // Finish gate (zero yellow-count dependence; immune to random yellow lines & +/-25% odom drift)
  double finish_min_cum_yaw_rad{2.2};
  double finish_min_dist_m{6.5};
  double finish_force_dist_m{11.5};
  double yellow_rearm_dist_m{0.25};

  // Edge-Arc / corridor strategy thresholds (configurable instead of hardcoded literals)
  double yellow_digit_gate_dist_m{0.42};
  double t_turn_min_right_kappa{-1.6};
  double escape_reverse_kappa{1.85};
  double pp_lookahead_min_m{0.20};
  double pp_lookahead_max_m{0.42};
  double edge_max_dk_rate{16.0};
  double fork_digit_max_shift_m{0.22};
  double digit_max_kappa{2.00};

  // Anti-stall / lost-line Level-3 escape
  bool enable_anti_stall_escape{true};
  double stall_detect_sec{1.0};
  double lost_escape_sec{0.85};
  double escape_reverse_speed_mps{0.22};
  double escape_reverse_dur_sec{1.45};
  double escape_min_dur_sec{0.95};
  int max_escape_retries{3};
  double escape_reset_arc_m{0.80};

  // Pre-flight homography self-check bounds
  double nominal_lane_width_m{0.430};
  double preflight_width_tol_m{0.045};
  double preflight_center_tol_m{0.060};
};

struct PreFlightStatus
{
  bool checked{false};
  bool homography_ok{true};
  bool gyro_calibrated{false};
  double measured_lane_width_m{0.0};
  double measured_center_y_m{0.0};
  double measured_edge_angle_deg{0.0};
  double gyro_bias_rps{0.0};
  int standstill_samples{0};
  std::string warning_msg{};
};

struct BevCorridorSlice
{
  double d_m{0.0};
  double y_raw_right{0.0};
  double y_raw_left{0.0};
  double y_safe_right{0.0};
  double y_safe_left{0.0};
  double y_target{0.0};
  bool valid{false};
};

struct BevArcCandidate
{
  double kappa{0.0};
  double kappa2{0.0};
  double s_split_m{0.32};
  double progress_m{0.0};
  double safe_len_m{0.0};
  double min_wall_clr_m{0.0};
  double min_obs_clr_m{0.0};
  double score{-1e9};
  bool hard_feasible{false};
  // 白盒控制分解（面板 HUD 用：sa/so/hd/br/di/cl/sm 严格同源）
  double cost_safe_len{0.0};
  double cost_soft{0.0};
  double cost_heading{0.0};
  double cost_branch{0.0};
  double cost_digit{0.0};
  double cost_clearance{0.0};
  double cost_smooth{0.0};
};

struct BevDwaPlanResult
{
  double linear_speed_mps{0.0};
  double yaw_rate_rps{0.0};
  double chosen_kappa{0.0};
  double chosen_kappa2{0.0};
  double chosen_s_split_m{0.32};
  double chosen_safe_len_m{0.0};
  double min_wall_clearance_m{0.0};
  double min_obs_clearance_m{0.0};
  double speed_cap_mps{0.0};

  // 1D Safe Corridor & Curve-Arc Pure Pursuit telemetry
  double road_kappa_fit{0.0};
  double lat_err_m{0.0};
  double heading_err_rad{0.0};
  double lookahead_m{0.35};
  double lookahead_x_m{0.35};
  double lookahead_y_m{0.0};
  double kappa_pp{0.0};
  double kappa_lat{0.0};
  double kappa_curv_ff{0.0};
  double kappa_digit_shift{0.0};
  int valid_slice_count{0};
  int total_slice_count{0};
  std::vector<BevCorridorSlice> corridor_slices{};

  bool has_feasible_arc{false};
  bool has_near_obstacle{false};
  bool has_no_entry_near{false};
  bool digit_target_active{false};
  int target_digit{0};
  bool fork_digit_capture_active{false};
  double nearest_obs_d_m{99.0};
  bool escape_active{false};
  int escape_retries_used{0};
  int glare_rows_clamped{0};
  bool visual_dead_end_ahead{false};
  bool is_finish_line{false};

  TopologyPhase phase{TopologyPhase::CRUISE_START};
  int committed_branch{0};     // -1 left, 0 none, +1 right
  double rel_yaw_rad{0.0};
  double goal_yaw_rad{0.0};
  bool goal_yaw_active{false};
  double measured_lane_width_m{0.43};
  double straight_free_len_m{0.0};

  int fork_left_digit{0};
  int fork_left_votes{0};
  int fork_right_digit{0};
  int fork_right_votes{0};

  std::string mode_tag{"bev_cruise"};
  std::vector<BevArcCandidate> candidates{};

  // 选中弧快照（面板白盒 HUD：控制分解 + 有效走廊统计）
  BevArcCandidate chosen_candidate{};
  int feasible_arc_count{0};
};

class BevDwaPlanner
{
public:
  BevDwaPlanner();
  explicit BevDwaPlanner(const BevDwaConfig & config);

  void set_config(const BevDwaConfig & config);
  const BevDwaConfig & config() const { return config_; }

  // Reset full lap state (preserves calibrated pre-flight gyro bias!)
  void reset(double now_sec, const VehiclePose2D & start_pose = VehiclePose2D{});

  // Reset pre-flight standstill accumulators (on node startup or stop->idle)
  void reset_preflight();

  // Coordinate conversions
  static inline bool metric_to_cell(double d_m, double y_m, int & row, int & col)
  {
    row = static_cast<int>(std::floor((d_m - kBevDMin) / kBevRes));
    col = static_cast<int>(std::floor((kBevYMax - y_m) / kBevRes));
    return row >= 0 && row < kBevRows && col >= 0 && col < kBevCols;
  }

  static inline void cell_to_metric(int row, int col, double & d_m, double & y_m)
  {
    d_m = kBevDMin + (static_cast<double>(row) + 0.5) * kBevRes;
    y_m = kBevYMax - (static_cast<double>(col) + 0.5) * kBevRes;
  }

  // Standstill 2s self-check (homography lane width + stationary gyro bias)
  void update_standstill_check(
    const std::array<uint8_t, kBevCells> & live_grid,
    const VehiclePose2D & pose);

  void update_standstill_check_from_edge(
    const EdgeLaneResult & edge_res,
    const VehiclePose2D & pose);

  const PreFlightStatus & preflight_status() const { return preflight_; }

  // Accumulate fork digit votes (both during approach and stationary yellow stop!)
  void update_fork_votes(
    const std::vector<GroundDetection> & detections,
    bool is_stationary_at_yellow);

  void clear_fork_votes();
  void decay_fork_votes(double factor = 0.35);

  // Finalize fork branch decision using net-value economics + single-side E=4.5 fallback
  int finalize_fork_decision();

  // Notify yellow stop lifecycle (dual visual+distance rearm)
  void notify_yellow_stop_triggered(double now_sec = -1e9);
  void update_yellow_visual_state(bool yellow_visible, bool yellow_dist_valid, double d_yellow_m);
  bool is_yellow_rearmed() const;

  // Check if BEV shows blue dead-end beyond a detected yellow line
  bool check_bev_dead_end_ahead(double d_yellow_m) const;

  // Main 30 Hz step: fuses live BEV grid with short-window EKF memory, updates topology
  // compass, rolls out Ackermann DWA arcs, and computes execution-compensated (v, w).
  BevDwaPlanResult step(
    const std::array<uint8_t, kBevCells> & live_grid,
    const VehiclePose2D & pose,
    const std::vector<GroundDetection> & valid_digits,
    bool yellow_ahead,
    bool yellow_dist_valid,
    double yellow_d_bumper_m,
    double yellow_speed_cap_mps,
    bool is_holding_yellow_stop,
    double now_sec);

  // First-principles Edge-Crawl + 2D Circle-Arc + Lead-Only Curvature FF step
  BevDwaPlanResult step_edge_arc(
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
    double det_age_sec = 0.0,
    bool has_new_det_packet = true);

  // Rear-axle local world: start frame timing once before updating obstacle queue
  void begin_edge_frame(const VehiclePose2D & pose, double now_sec);
  void update_ego_obstacle_queue(
    const std::vector<EdgeObstacleBox> & live_obs,
    double road_kappa_clean,
    const EdgeLaneResult & edge_res);
  std::vector<EdgeObstacleBox> active_ego_obstacles() const;

  // Expose live topology compass hints so EdgeLaneTracker can lock fork/T side cleanly
  int active_branch_bias() const;
  bool is_t_right_turn_phase() const { return phase_ == TopologyPhase::FORK_T_RIGHT_TURN; }
  void get_edge_compass_hints(
    bool & out_goal_active,
    double & out_goal_local_rad,
    bool & out_forbid_reverse,
    double & out_reverse_local_rad) const;

  // Access fused BEV grid (for live debug panel visualization)
  const std::array<uint8_t, kBevCells> & fused_grid() const { return fused_grid_; }
  double total_arc_m() const { return total_arc_m_; }
  double cmd_speed_arc_m() const { return cmd_speed_arc_m_; }
  double cum_abs_yaw_rad() const { return cum_abs_yaw_rad_; }
  double rel_yaw_rad() const { return rel_yaw_rad_; }
  int committed_branch() const { return committed_branch_; }
  TopologyPhase phase() const { return phase_; }

  static double wrap_angle_rad(double a);

private:
  std::array<uint8_t, kBevCells> clean_live_grid(
    const std::array<uint8_t, kBevCells> & live_grid) const;

  void warp_and_fuse_bev(
    const std::array<uint8_t, kBevCells> & clean_live,
    const VehiclePose2D & pose,
    double dt);

  void compute_distance_fields();
  void measure_bev_lane_geometry(
    double & out_width_m,
    double & out_center_y_m,
    double & out_visual_yaw_rad,
    bool & out_clean_straight,
    double & out_straight_free_len_m,
    bool & out_t_junction_right_open,
    bool & out_left_branch_open,
    bool & out_right_branch_open) const;

  void update_heading_and_topology(
    const VehiclePose2D & pose,
    double dt,
    double width_m,
    double visual_yaw_rad,
    bool clean_straight,
    double straight_free_len_m,
    bool t_junction_right_open,
    bool is_holding_yellow_stop);

  struct ObstacleCluster
  {
    double d_min{0.0};
    double d_max{0.0};
    double y_min{0.0};
    double y_max{0.0};
    bool is_no_entry{false};
    int cell_count{0};
  };

  void extract_safe_corridor(
    double y0,
    int branch_bias,
    double goal_yaw,
    bool goal_yaw_active,
    bool allow_glare_guard,
    std::vector<BevCorridorSlice> & out_slices) const;

  std::vector<ObstacleCluster> extract_obstacle_clusters() const;

  void carve_obstacles_into_corridor(
    const std::vector<ObstacleCluster> & clusters,
    std::vector<BevCorridorSlice> & slices);

  void apply_digit_bias_to_corridor(
    const std::vector<GroundDetection> & locked_digits,
    bool allow_digit_bonus,
    std::vector<BevCorridorSlice> & slices,
    int & out_hit_digit,
    double & out_digit_shift_m,
    double active_lookahead_m = 0.24,
    bool is_fork_capture = false) const;

  void smooth_corridor_centerline(std::vector<BevCorridorSlice> & slices) const;

  void fit_corridor_curve_arc(
    const std::vector<BevCorridorSlice> & slices,
    double x0,
    double y0,
    double th0,
    double & out_road_kappa,
    double & out_lat_err_m,
    double & out_heading_err_rad,
    double & out_corridor_len_m) const;

  void compute_geodesic_progress_field(
    int branch_bias,
    double goal_yaw,
    bool goal_yaw_active,
    bool forbid_reverse_yaw,
    double reverse_yaw);

  void evaluate_two_stage_candidate(
    double kappa_init,
    double kappa1,
    double kappa2,
    double s_split,
    double s_lag,
    bool allow_digit_bonus,
    const std::vector<GroundDetection> & straight_digits,
    bool clean_straight,
    bool forbid_reverse_yaw,
    double reverse_yaw,
    int branch_bias,
    double goal_yaw,
    bool goal_yaw_active,
    BevArcCandidate & out_cand,
    int & out_hit_digit,
    double & out_near_min_clr,
    double & out_clr_start,
    double & out_clr_near_end,
    double & out_soft_ne,
    double & out_soft_wall,
    double & out_soft_cone) const;

  void check_chosen_arc_clearance(
    double x0,
    double y0,
    double th0,
    double kappa,
    double & out_safe_len_m,
    double & out_min_wall_clr_m,
    double & out_min_obs_clr_m) const;

  double sample_dist_field(const std::array<float, kBevCells> & field, double d_m, double y_m) const;

  double compute_pose_step_dt(const VehiclePose2D & pose, double now_sec);

  void update_topology_and_finish_state(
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
    BevDwaPlanResult & io_res);

  void compute_topology_compass(
    double & goal_yaw,
    bool & goal_yaw_active,
    bool & forbid_reverse_yaw,
    double & reverse_yaw,
    int & branch_bias) const;

  bool try_anti_stall_escape(
    const VehiclePose2D & pose,
    double dt,
    bool yellow_ahead,
    bool edge_lost,
    double corridor_len_m,
    double kappa_star,
    const char * mode_tag,
    BevDwaPlanResult & io_res,
    bool compass_steer_valid = false,
    double compass_goal_err_rad = 0.0,
    bool has_near_blocking_obs = false);

  void apply_speed_slew_and_ackermann_yaw(
    const VehiclePose2D & pose,
    double dt,
    double v_target,
    double kappa_star,
    BevDwaPlanResult & io_res);

  BevDwaConfig config_{};
  PreFlightStatus preflight_{};

  // Fused BEV memory & signed/unsigned distance fields
  std::array<uint8_t, kBevCells> mem_grid_{};
  std::array<float, kBevCells> mem_age_{};
  std::array<uint8_t, kBevCells> fused_grid_{};
  std::array<float, kBevCells> dist_wall_m_{};
  std::array<float, kBevCells> dist_free_m_{};
  std::array<float, kBevCells> dist_cone_m_{};
  std::array<float, kBevCells> dist_no_entry_m_{};
  std::array<float, kBevCells> road_progress_m_{};
  std::array<uint8_t, kBevCells> blocked_branch_grid_{};

  // Task7: spatial-bucket multi-frame digit voting (replaces single global 3-frame greedy lock).
  struct DigitTrackSlot
  {
    double d_m{0.0};        // odom-reckoned longitudinal distance in current car frame
    double y_m{0.0};        // odom-reckoned lateral position in current car frame
    std::array<double, 9> votes{};  // weighted histogram over digit classes 1..8
    int obs_count{0};
    int miss_frames{0};
    int locked_digit{0};    // >0 once identity is frozen near the disc
    bool steering_locked{false};  // once committed near disc, prohibit flip on opposite flicker
    double peak_w{0.0};     // largest single vote weight ever accumulated (golden-zone evidence)
  };
  struct EgoObstacleSlot
  {
    double d_center_m{0.0};
    double y_lat_m{0.0};
    double half_len_m{0.07};
    double half_w_m{0.07};
    bool is_no_entry{false};
    int pass_side{0};
    int obs_count{1};
    int miss_frames{0};
    bool confirmed{false};
  };
  std::vector<GroundDetection> filter_and_lock_straight_digits(
    const std::vector<GroundDetection> & valid_digits,
    bool allow_digit_bonus,
    bool has_new_det_packet = true);
  std::vector<DigitTrackSlot> digit_slots_;
  std::vector<EgoObstacleSlot> ego_obstacles_{};
  double cmd_speed_arc_m_{0.0};
  bool edge_frame_begun_{false};
  double edge_frame_dt_{0.033};
  // Task7: per-frame odom increment captured in warp_and_fuse_bev (before prev_pose_ is
  // overwritten in step) so the digit tracker can dead-reckon slots across frames.
  double frame_ds_{0.0};
  double frame_dlat_{0.0};
  double frame_dyaw_{0.0};
  // Task7: speed ceiling while a disc is in the [0.22,0.60] approach window.
  double digit_slowdown_cap_mps_{1e9};
  int locked_digit_val_{0};
  double locked_digit_y_{0.0};
  double locked_digit_d_{0.0};
  int locked_digit_hits_{0};
  int locked_digit_misses_{0};
  int cand_digit_val_{0};
  int cand_digit_streak_{0};

  // Pose & self-zeroing heading compass
  bool has_prev_pose_{false};
  VehiclePose2D prev_pose_{};
  double last_step_sec_{-1e9};
  double rel_yaw_rad_{0.0};
  double cum_abs_yaw_rad_{0.0};
  double total_arc_m_{0.0};

  // Yellow dual-condition rearm
  double dist_since_yellow_m_{1e6};
  int yellow_absent_frames_{10};
  bool yellow_visual_exited_{true};
  double yellow_stop_begin_sec_{-1e9};

  // Topology state & fork votes
  TopologyPhase phase_{TopologyPhase::CRUISE_START};
  int committed_branch_{0};
  double phase_arc_m_{0.0};
  double phase_abs_yaw_rad_{0.0};
  std::array<double, 9> left_digit_votes_{};
  std::array<double, 9> right_digit_votes_{};
  std::array<int, 9> left_digit_hits_{};
  std::array<int, 9> right_digit_hits_{};
  int best_left_digit_{0};
  int best_left_votes_{0};
  int best_right_digit_{0};
  int best_right_votes_{0};
  double left_digit_d_m_{0.0};
  double left_digit_y_m_{0.0};
  bool has_left_digit_pos_{false};
  double right_digit_d_m_{0.0};
  double right_digit_y_m_{0.0};
  bool has_right_digit_pos_{false};
  bool fork_digit_capture_active_{false};
  int fork_digit_id_{0};
  double fork_digit_d_m_{0.0};
  double fork_digit_y_m_{0.0};
  double fork_digit_arc_start_{0.0};
  double last_fork_vote_arc_m_{-1e9};
  // Task6: require a genuine left+right separated dual branch for >=3 frames before auto-split
  int split_dual_branch_frames_{0};

  // Control & anti-stall state
  double prev_kappa_{0.0};
  bool has_edge_kappa_{false};
  double last_speed_cmd_{0.0};
  double stall_accum_sec_{0.0};
  double lost_accum_sec_{0.0};
  bool escape_active_{false};
  double escape_elapsed_sec_{0.0};
  int escape_clear_frames_{0};
  double escape_recovery_arc_m_{0.0};
  int escape_retries_used_{0};
  double escape_locked_rev_kappa_{0.0};

  // Hysteresis memory for primary obstacle bypass side (+1 = pass left, -1 = pass right, 0 = none)
  int prev_obs_pass_side_{0};
  double prev_obs_d_{0.0};
  double prev_obs_y_{0.0};
  int prev_obs_miss_frames_{10};

  // Standstill calibration accumulators
  double gyro_bias_sum_{0.0};
  int gyro_bias_count_{0};
};

}  // namespace line_follower
