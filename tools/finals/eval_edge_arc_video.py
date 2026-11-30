#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline real-video & real-frame verification for the C++ EdgeLaneTracker + edge_arc controller.

Loads the exact compiled C++17 `sim_brain.dll` (`eval_edge_lane_frame`), runs it on:
  1. Hard-negative / glare / cone / finish frames in `dataset_work/real_bg_v4/`
  2. Real recorded track videos in `dataset_capture/raw_videos/`

Outputs annotated contact-sheet PNGs (for direct visual review) and annotated MP4s,
plus quantitative telemetry: valid frame rate, measured lane width percentiles,
floor-tile blowout rate, curvature smoothness, and average C++ runtime per frame.
"""
from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "sim"))
import brain_bridge  # noqa: E402


class EdgeEvalOutputC(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_int32),
        ("y_road_ref", ctypes.c_int32),
        ("dark_luma_thresh", ctypes.c_int32),
        ("road_top_v", ctypes.c_int32),
        ("road_max_d_m", ctypes.c_double),
        ("measured_lane_width_m", ctypes.c_double),
        ("kappa_road", ctypes.c_double),
        ("radius_m", ctypes.c_double),
        ("lat_err_m", ctypes.c_double),
        ("heading_err_rad", ctypes.c_double),
        ("straight_free_len_m", ctypes.c_double),
        ("clean_straight", ctypes.c_int32),
        ("t_junction_right_open", ctypes.c_int32),
        ("edge_dead_end_ahead", ctypes.c_int32),
        ("black_yellow_ratio", ctypes.c_double),
        ("lookahead_x_m", ctypes.c_double),
        ("lookahead_y_m", ctypes.c_double),
        ("kappa_cmd", ctypes.c_double),
        ("v_cmd", ctypes.c_double),
        ("w_cmd", ctypes.c_double),
        ("left_px_count", ctypes.c_int32),
        ("right_px_count", ctypes.c_int32),
        ("center_count", ctypes.c_int32),
        ("elapsed_us", ctypes.c_int32),
    ]


def load_dll() -> ctypes.CDLL:
    lib = brain_bridge._load_brain_dll(auto_build=True)
    lib.eval_edge_lane_frame.restype = ctypes.c_int32
    lib.eval_edge_lane_frame.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),   # bgr_data
        ctypes.c_int32,                   # img_w
        ctypes.c_int32,                   # img_h
        ctypes.c_int32,                   # stride_bytes
        ctypes.POINTER(ctypes.c_double),  # homography_9
        ctypes.c_double,                  # roi_top_ratio
        ctypes.c_int32,                   # blue_margin
        ctypes.c_int32,                   # edge_grad_thresh
        ctypes.c_double,                  # edge_dark_ratio
        ctypes.c_int32,                   # yellow_detected
        ctypes.c_int32,                   # yel_x
        ctypes.c_int32,                   # yel_y
        ctypes.c_int32,                   # yel_w
        ctypes.c_int32,                   # yel_h
        ctypes.c_double,                  # yellow_d_bumper_m
        ctypes.POINTER(ctypes.c_double),  # obs_5
        ctypes.c_int32,                   # num_obs
        ctypes.c_int32,                   # branch_bias
        ctypes.c_int32,                   # force_right_t_turn
        ctypes.c_int32,                   # reset_tracker
        ctypes.c_double,                  # pp_lookahead_base_m
        ctypes.c_double,                  # pp_lookahead_speed_gain
        ctypes.c_double,                  # pp_curv_ff_gain
        ctypes.c_double,                  # target_speed
        ctypes.c_double,                  # max_lat_accel_mps2
        ctypes.POINTER(EdgeEvalOutputC),  # out
        ctypes.POINTER(ctypes.c_int32),   # out_left_uv
        ctypes.c_int32,                   # max_left_pts
        ctypes.POINTER(ctypes.c_int32),   # out_right_uv
        ctypes.c_int32,                   # max_right_pts
        ctypes.POINTER(ctypes.c_double),  # out_center_dy
        ctypes.POINTER(ctypes.c_int32),   # out_center_uv
        ctypes.c_int32,                   # max_center_pts
        ctypes.POINTER(ctypes.c_int32),   # out_row_spans
    ]
    return lib


def project_pixel(h9: np.ndarray, u: float, v: float) -> Optional[Tuple[float, float]]:
    den = h9[6] * u + h9[7] * v + h9[8]
    if abs(den) < 1e-9:
        return None
    d = (h9[0] * u + h9[1] * v + h9[2]) / den
    y = (h9[3] * u + h9[4] * v + h9[5]) / den
    if not (np.isfinite(d) and np.isfinite(y)):
        return None
    return float(d), float(y)


def detect_yellow_bar(frame_bgr: np.ndarray, h9: np.ndarray, cfg: dict) -> Tuple[bool, Tuple[int, int, int, int], float]:
    h, w = frame_bgr.shape[:2]
    roi_top = max(0, int(h * (1.0 - float(cfg.get("roi_top_ratio", 0.68)))))
    roi = frame_bgr[roi_top:h, :]
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        (int(cfg.get("yellow_h_low", 16)), int(cfg.get("yellow_s_min", 52)), int(cfg.get("yellow_v_min", 48))),
        (int(cfg.get("yellow_h_high", 42)), 255, 255),
    )
    b, g, r = cv2.split(blur.astype(np.int16))
    mask[(r - b < 18) | (g - b < 12)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_bot = -1
    min_w = float(cfg.get("yellow_min_width_ratio", 0.20)) * w
    min_area = float(cfg.get("yellow_min_area_px", 120.0))
    min_aspect = float(cfg.get("yellow_min_aspect_ratio", 2.5))
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh <= 0 or bw < min_w or (bw / float(bh)) < min_aspect:
            continue
        if y + bh > best_bot:
            best_bot = y + bh
            best = (x, roi_top + y, bw, bh)
    if best is None:
        return False, (0, 0, 0, 0), 0.0
    uc = best[0] + 0.5 * best[2]
    vb = best[1] + best[3] - 1
    proj = project_pixel(h9, uc, vb)
    d_yel = proj[0] if (proj is not None and 0.02 <= proj[0] <= 1.5) else 0.0
    return True, best, float(d_yel)


def detect_red_obstacles_on_road(
    frame_bgr: np.ndarray,
    row_spans: np.ndarray,
    h9: np.ndarray,
    cfg: dict,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int, bool, float, float]]]:
    h, w = frame_bgr.shape[:2]
    road_mask = np.zeros((h, w), dtype=np.uint8)
    for v in range(h):
        u0, u1 = int(row_spans[v, 0]), int(row_spans[v, 1])
        if 0 <= u0 <= u1 < w:
            road_mask[v, u0 : u1 + 1] = 255
    road_gate = cv2.dilate(road_mask, np.ones((9, 9), np.uint8))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s_min = int(cfg.get("red_s_min", 90))
    v_min = int(cfg.get("red_v_min", 70))
    m1 = cv2.inRange(hsv, (int(cfg.get("red_h_low_1", 0)), s_min, v_min), (int(cfg.get("red_h_high_1", 10)), 255, 255))
    m2 = cv2.inRange(hsv, (int(cfg.get("red_h_low_2", 160)), s_min, v_min), (int(cfg.get("red_h_high_2", 180)), 255, 255))
    red = cv2.bitwise_and(cv2.bitwise_or(m1, m2), road_gate)
    red_clean = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    red_grp = cv2.morphologyEx(red_clean, cv2.MORPH_CLOSE, np.ones((11, 9), np.uint8))
    cnts, _ = cv2.findContours(red_grp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obs_list: List[List[float]] = []
    vis_boxes: List[Tuple[int, int, int, int, bool, float, float]] = []
    for c in cnts:
        if cv2.contourArea(c) < 65.0:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 6 or bh < 6:
            continue
        fill = cv2.countNonZero(red_clean[y : y + bh, x : x + bw]) / max(1.0, float(bw * bh))
        is_cone = (bh / max(1.0, float(bw)) > 0.68 and fill > 0.30)
        proj = project_pixel(h9, x + 0.5 * bw, y + bh - 1)
        if proj is None:
            continue
        db, yb = proj
        if db < 0.02 or db > 1.20 or abs(yb) > 0.72:
            continue
        rad = 0.075 if is_cone else 0.09
        obs_list.append([db, db + 2.0 * rad, yb - rad, yb + rad, 0.0 if is_cone else 1.0])
        vis_boxes.append((x, y, bw, bh, not is_cone, db, yb))
    if not obs_list:
        return np.zeros((0, 5), dtype=np.float64), vis_boxes
    return np.asarray(obs_list, dtype=np.float64), vis_boxes


def run_single_frame(
    lib: ctypes.CDLL,
    frame_bgr: np.ndarray,
    h9: np.ndarray,
    cfg: dict,
    reset_tracker: bool,
) -> Tuple[np.ndarray, EdgeEvalOutputC]:
    h, w = frame_bgr.shape[:2]
    frame_c = np.ascontiguousarray(frame_bgr)

    yel_ok, yel_box, yel_d = detect_yellow_bar(frame_c, h9, cfg)

    max_pts = 512
    left_uv = np.zeros((max_pts, 2), dtype=np.int32)
    right_uv = np.zeros((max_pts, 2), dtype=np.int32)
    center_dy = np.zeros((max_pts, 2), dtype=np.float64)
    center_uv = np.zeros((max_pts, 2), dtype=np.int32)
    row_spans = np.full((h, 2), -1, dtype=np.int32)
    out = EdgeEvalOutputC()

    def invoke(obs_arr: np.ndarray, do_reset: bool) -> int:
        obs_ptr = (
            obs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if len(obs_arr) > 0 else ctypes.POINTER(ctypes.c_double)()
        )
        return int(lib.eval_edge_lane_frame(
            frame_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, int(frame_c.strides[0]),
            h9.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(cfg.get("roi_top_ratio", 0.68)),
            int(cfg.get("blue_margin", 22)),
            int(cfg.get("edge_grad_thresh", 28)),
            float(cfg.get("edge_dark_ratio", 0.58)),
            1 if yel_ok else 0,
            yel_box[0], yel_box[1], yel_box[2], yel_box[3],
            float(yel_d),
            obs_ptr,
            len(obs_arr),
            0, 0,
            1 if do_reset else 0,
            float(cfg.get("pp_lookahead_base_m", 0.16)),
            float(cfg.get("pp_lookahead_speed_gain", 0.22)),
            float(cfg.get("pp_curv_ff_gain", 0.25)),
            float(cfg.get("target_speed", 0.42)),
            float(cfg.get("bev_max_lat_accel_mps2", 0.26)),
            ctypes.byref(out),
            left_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_pts,
            right_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_pts,
            center_dy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            center_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_pts,
            row_spans.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ))

    ncp = invoke(np.zeros((0, 5), dtype=np.float64), reset_tracker)
    obs_arr, red_vis = detect_red_obstacles_on_road(frame_c, row_spans, h9, cfg)
    if len(obs_arr) > 0:
        ncp = invoke(obs_arr, False)

    vis = frame_c.copy()
    if out.left_px_count >= 2:
        pts_l = left_uv[: out.left_px_count].reshape((-1, 1, 2))
        cv2.polylines(vis, [pts_l], False, (240, 210, 40), 2, cv2.LINE_AA)
    if out.right_px_count >= 2:
        pts_r = right_uv[: out.right_px_count].reshape((-1, 1, 2))
        cv2.polylines(vis, [pts_r], False, (40, 165, 255), 2, cv2.LINE_AA)
    if ncp >= 2:
        pts_c = center_uv[:ncp].reshape((-1, 1, 2))
        cv2.polylines(vis, [pts_c], False, (40, 240, 90), 3, cv2.LINE_AA)
    if yel_ok:
        cv2.rectangle(vis, (yel_box[0], yel_box[1]), (yel_box[0] + yel_box[2], yel_box[1] + yel_box[3]), (0, 255, 255), 2)
    for rx, ry, rw, rh, is_ne, db, yb in red_vis:
        col = (255, 0, 255) if is_ne else (0, 60, 255)
        cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), col, 2)
        cv2.putText(vis, f"{'NE' if is_ne else 'CONE'} {db:.2f}m", (rx, max(14, ry - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    # Top-right metric inset ([-0.35, 1.25]m x [-0.80, 0.80]m)
    sz = 180
    inset = np.full((sz, sz, 3), (28, 30, 36), dtype=np.uint8)
    def to_px(dm: float, ym: float) -> Tuple[int, int]:
        px = int(round(((0.80 - ym) / 1.60) * sz))
        py = int(round((1.0 - (dm - (-0.35)) / 1.60) * sz))
        return max(0, min(sz - 1, px)), max(0, min(sz - 1, py))
    for dgrid in (0.0, 0.25, 0.50, 0.75, 1.0):
        _, gy = to_px(dgrid, 0.0)
        cv2.line(inset, (0, gy), (sz - 1, gy), (44, 46, 54), 1)
    if out.center_count >= 2:
        mpts = np.array([to_px(center_dy[i, 0], center_dy[i, 1]) for i in range(out.center_count)], dtype=np.int32)
        cv2.polylines(inset, [mpts.reshape((-1, 1, 2))], False, (40, 240, 90), 2, cv2.LINE_AA)
    for ob in obs_arr:
        p0 = to_px(ob[1], ob[3])
        p1 = to_px(ob[0], ob[2])
        cv2.rectangle(inset, p0, p1, (0, 80, 255), 2)
    if out.lookahead_x_m > 0.03:
        cv2.circle(inset, to_px(out.lookahead_x_m, out.lookahead_y_m), 4, (255, 60, 255), -1)
    cv2.rectangle(inset, to_px(0.0, 0.0955), to_px(-0.28, -0.0955), (0, 230, 255), 2)
    r_str = f"R={out.radius_m:.2f}m" if out.radius_m < 20.0 else "R=INF"
    cv2.putText(inset, f"{r_str} w={out.measured_lane_width_m:.2f}", (5, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 255, 190), 1)
    cv2.putText(inset, f"kr={out.kappa_road:+.2f} kc={out.kappa_cmd:+.2f}", (5, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    cv2.rectangle(inset, (0, 0), (sz - 1, sz - 1), (80, 240, 120), 1)
    vis[6 : 6 + sz, w - sz - 6 : w - 6] = inset

    status_col = (80, 255, 120) if out.valid else (0, 80, 255)
    cv2.putText(
        vis,
        f"EDGE valid={out.valid} w={out.measured_lane_width_m:.3f}m {r_str} v={out.v_cmd:.2f} "
        f"L={out.straight_free_len_m:.2f}m {out.elapsed_us/1000.0:.2f}ms",
        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, status_col, 2,
    )
    if yel_ok:
        cv2.putText(
            vis,
            f"YEL d={yel_d:.2f}m by_ratio={out.black_yellow_ratio:.2f} DEAD_END={out.edge_dead_end_ahead}",
            (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2,
        )
    return vis, out


def make_contact_sheet(images: List[Tuple[str, np.ndarray]], cols: int = 3) -> np.ndarray:
    if not images:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    tw, th = 480, 360
    rows = (len(images) + cols - 1) // cols
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, (label, img) in enumerate(images):
        r = idx // cols
        c = idx % cols
        tile = cv2.resize(img, (tw, th))
        cv2.putText(tile, label, (8, th - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "dataset_capture" / "debug_runs" / "edge_arc_eval"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((REPO_ROOT / "tools" / "config" / "finals_fork.yaml").read_text(encoding="utf-8"))[
        "line_follower_node"
    ]["ros__parameters"]
    h9 = np.asarray(cfg["homography_matrix"], dtype=np.float64)
    lib = load_dll()

    # 1) Hard real images in dataset_work/real_bg_v4/
    bg_dir = REPO_ROOT / "dataset_work" / "real_bg_v4"
    must_have = [
        "bg_193341_end_f0216.jpg",
        "v2_20261126_220104_hard_neg_fork_normal_f00248.jpg",
        "v2_20261126_220104_hard_neg_fork_normal_f00608.jpg",
    ]
    all_bg = sorted(bg_dir.glob("*.jpg"))
    sample_paths: List[Path] = []
    for name in must_have:
        p = bg_dir / name
        if p.is_file():
            sample_paths.append(p)
    if all_bg:
        step = max(1, len(all_bg) // 6)
        for p in all_bg[::step]:
            if p not in sample_paths and len(sample_paths) < 9:
                sample_paths.append(p)

    img_tiles: List[Tuple[str, np.ndarray]] = []
    for p in sample_paths:
        raw_bytes = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if img is None:
            continue
        vis, out = run_single_frame(lib, img, h9, cfg, reset_tracker=True)
        img_tiles.append((p.name[:34], vis))
        print(
            f"[IMG] {p.name}: valid={out.valid} w={out.measured_lane_width_m:.3f}m "
            f"R={out.radius_m:.2f}m kr={out.kappa_road:+.2f} t={out.elapsed_us/1000.0:.2f}ms"
        )
    if img_tiles:
        sheet = make_contact_sheet(img_tiles, cols=3)
        cv2.imwrite(str(out_dir / "real_bg_samples_sheet.png"), sheet)

    # 2) Real recorded track videos
    vid_names = [
        "20261128_193341_digits_normal.mp4",
        "20261128_193439_digits_normal.mp4",
    ]
    for vname in vid_names:
        vpath = REPO_ROOT / "dataset_capture" / "raw_videos" / vname
        if not vpath.is_file():
            print(f"[SKIP] Missing video: {vpath}")
            continue
        cap = cv2.VideoCapture(str(vpath))
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_mp4 = REPO_ROOT / "dataset_capture" / "debug_runs" / f"edge_arc_{vname}"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))

        widths: List[float] = []
        times_ms: List[float] = []
        kappas: List[float] = []
        valid_cnt = 0
        blowout_cnt = 0
        key_tiles: List[Tuple[str, np.ndarray]] = []
        sample_stride = max(1, total_frames // 9)

        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis, out = run_single_frame(lib, frame, h9, cfg, reset_tracker=(fidx == 0))
            writer.write(vis)
            times_ms.append(out.elapsed_us / 1000.0)
            if out.valid:
                valid_cnt += 1
                widths.append(out.measured_lane_width_m)
                kappas.append(out.kappa_road)
                if out.measured_lane_width_m > 0.65:
                    blowout_cnt += 1
            if (fidx % sample_stride == 0) and len(key_tiles) < 9:
                key_tiles.append((f"{vname[:15]} f{fidx}", vis))
            fidx += 1

        cap.release()
        writer.release()
        if key_tiles:
            cv2.imwrite(str(out_dir / f"{vpath.stem}_sheet.png"), make_contact_sheet(key_tiles, cols=3))

        w_arr = np.asarray(widths) if widths else np.asarray([0.0])
        t_arr = np.asarray(times_ms) if times_ms else np.asarray([0.0])
        dk = float(np.mean(np.abs(np.diff(kappas)))) if len(kappas) > 1 else 0.0
        print(
            f"[VID] {vname}: frames={fidx} valid={valid_cnt}/{fidx} ({100.0*valid_cnt/max(1,fidx):.1f}%) "
            f"width_p10/p50/p90={np.percentile(w_arr,10):.3f}/{np.percentile(w_arr,50):.3f}/{np.percentile(w_arr,90):.3f}m "
            f"wide>0.65={blowout_cnt} mean|dk|={dk:.3f} avg_ms={np.mean(t_arr):.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
