#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone Windows/Linux unit test suite for tools/config, tools/finals, tools/panel, tools/sim."""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "finals"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "panel"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "sim"))

import calibrate_homography as calib_mod  # noqa: E402
import extract_keyframes as kf_mod  # noqa: E402
import params_schema  # noqa: E402
import record_and_compare_cv as cv_cmp  # noqa: E402
import render as sim_render  # noqa: E402
import server as panel_server  # noqa: E402
import synth_finals_dataset as synth_mod  # noqa: E402
import train_digits8_yolo as train8_mod  # noqa: E402
import tune as sim_tune  # noqa: E402
import world_node as sim_world  # noqa: E402


class TestYamlAndSchemaParity(unittest.TestCase):
    YAML_FILES = [
        REPO_ROOT / "tools" / "config" / "finals_fork.yaml",
        REPO_ROOT / "tools" / "config" / "finals_roundabout.yaml",
        REPO_ROOT / "src" / "line_follow_ws" / "src" / "line_follower" / "config" / "line_follower_params.yaml",
    ]

    def test_legacy_yamls_removed_and_finals_yamls_parse_cleanly(self):
        for removed in ("fork.yaml", "roundabout.yaml"):
            self.assertFalse(
                (REPO_ROOT / "tools" / "config" / removed).exists(),
                f"Legacy config should be deleted: {removed}",
            )
        for p in self.YAML_FILES:
            self.assertTrue(p.is_file(), f"Missing YAML: {p}")
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, f"YAML root not dict: {p}")
            self.assertIn("line_follower_node", data, f"Missing line_follower_node in {p}")
            self.assertIn("cmd_mux_node", data, f"Missing cmd_mux_node in {p}")
            self.assertNotIn("detection_turn_controller", data, f"Legacy section left in {p}")

    def test_finals_yamls_b1_b2_b3_b5_b10_and_cleanup(self):
        removed_lf = {
            "planner_mode", "enable_red_filter", "enable_soft_red_avoidance",
            "seg1_target_speed", "seg2_start_count", "seg3_start_count",
            "seg3_start_dist_m", "seg4_start_dist_m", "yellow_permanent_count",
            "yellow_area_ratio_threshold", "red_soft_yaw",
        }
        removed_mux = {"high_topic", "high_timeout", "enable_detection_override", "session_cooldown"}

        for name in ("finals_fork.yaml", "finals_fork_extreme.yaml", "finals_roundabout.yaml"):
            data = yaml.safe_load((REPO_ROOT / "tools" / "config" / name).read_text(encoding="utf-8"))
            self.assertIn("camera_publisher_node", data)
            self.assertIn("bpu_yolov8_digit_node", data)

            lf = data["line_follower_node"]["ros__parameters"]
            mux = data["cmd_mux_node"]["ros__parameters"]
            cam = data["camera_publisher_node"]["ros__parameters"]
            yolo = data["bpu_yolov8_digit_node"]["ros__parameters"]

            self.assertEqual(lf["lane_seg_mode"], "relative_border")
            self.assertEqual(lf["yellow_detect_mode"], "geometric_cv")
            self.assertTrue(lf["enable_semantic_hole_fill"])
            self.assertTrue(lf["enable_cv_red_fallback"])
            self.assertTrue(lf["yellow_require_odom_still"])
            self.assertTrue(lf["lost_line_safe_mode"])
            self.assertEqual(len(lf["homography_matrix"]), 9)
            self.assertAlmostEqual(lf["bev_memory_ttl_sec"], 1.50)
            self.assertAlmostEqual(lf["bev_centerline_bias"], 0.60)
            for k in ("enable_cbf_shield", "enable_obstacle_memory", "bev_planner_mode",
                      "clear_preview_dist_m", "active_decel_kp", "corridor_kp_y"):
                self.assertNotIn(k, lf)

            # B1 / B3 parameters
            self.assertAlmostEqual(lf["yellow_roi_bottom_ratio"], 0.0)
            self.assertAlmostEqual(lf["rear_axle_to_bumper_m"], 0.20)

            # B10 red fallback HSV parameters
            for k in ("red_h_low_1", "red_h_high_1", "red_h_low_2", "red_h_high_2",
                      "red_s_min", "red_v_min", "red_cone_area_ratio_threshold"):
                self.assertIn(k, lf)

            # B2 camera + 8-class YOLO params
            self.assertEqual(cam["ae_awb_mode"], "auto")
            self.assertAlmostEqual(cam["exposure_lock_scale"], 1.0)
            self.assertEqual(cam["power_line_frequency"], 1)
            self.assertEqual(cam["backlight_compensation"], 0)
            self.assertTrue(cam["unlock_on_stop"])
            self.assertEqual(yolo["cls_list_path"], "")
            self.assertAlmostEqual(yolo["conf_thresh"], 0.25)
            self.assertEqual(yolo["class_conf_overrides"], "{}")

            self.assertFalse(removed_lf & set(lf.keys()), f"Legacy lf keys in {name}: {removed_lf & set(lf.keys())}")
            self.assertFalse(removed_mux & set(mux.keys()), f"Legacy mux keys in {name}: {removed_mux & set(mux.keys())}")

    def test_yaml_and_schema_keys_exist_in_cpp_and_python_declarations(self):
        lf_cpp = (
            REPO_ROOT / "src" / "line_follow_ws" / "src" / "line_follower" / "src" / "line_follower_node.cpp"
        ).read_text(encoding="utf-8")
        mux_cpp = (
            REPO_ROOT / "src" / "line_follow_ws" / "src" / "line_follower" / "src" / "cmd_mux_node.cpp"
        ).read_text(encoding="utf-8")
        cam_py = (REPO_ROOT / "src" / "camera" / "camera.py").read_text(encoding="utf-8")
        yolo_py = (REPO_ROOT / "src" / "yolov8" / "bpu_yolov8_node.py").read_text(encoding="utf-8")

        lf_declared = set(re.findall(r'declare_parameter(?:<[^>]+>)?\(\s*"([^"]+)"', lf_cpp))
        mux_declared = set(re.findall(r'declare_parameter(?:<[^>]+>)?\(\s*"([^"]+)"', mux_cpp))
        cam_declared = set(re.findall(r"declare_parameter\(\s*'([^']+)'", cam_py))
        yolo_declared = set(re.findall(r"declare_parameter\(\s*'([^']+)'", yolo_py))

        for grp in params_schema.SCHEMA:
            sec = grp["section"]
            if sec == "line_follower_node":
                for item in grp["items"]:
                    self.assertIn(item[0], lf_declared, f"Schema key '{item[0]}' not declared in line_follower_node.cpp")
            elif sec == "cmd_mux_node":
                for item in grp["items"]:
                    self.assertIn(item[0], mux_declared, f"Schema key '{item[0]}' not declared in cmd_mux_node.cpp")
            elif sec == "camera_publisher_node":
                for item in grp["items"]:
                    self.assertIn(item[0], cam_declared, f"Schema key '{item[0]}' not declared in camera.py")

        for name in ("finals_fork.yaml", "finals_fork_extreme.yaml", "finals_roundabout.yaml"):
            data = yaml.safe_load((REPO_ROOT / "tools" / "config" / name).read_text(encoding="utf-8"))
            for key in data["line_follower_node"]["ros__parameters"]:
                self.assertIn(key, lf_declared, f"YAML key '{key}' in {name} not declared in line_follower_node.cpp")
            for key in data["cmd_mux_node"]["ros__parameters"]:
                self.assertIn(key, mux_declared, f"YAML key '{key}' in {name} not declared in cmd_mux_node.cpp")
            for key in data["camera_publisher_node"]["ros__parameters"]:
                self.assertIn(key, cam_declared, f"YAML key '{key}' in {name} not declared in camera.py")
            for key in data["bpu_yolov8_digit_node"]["ros__parameters"]:
                self.assertIn(key, yolo_declared, f"YAML key '{key}' in {name} not declared in bpu_yolov8_node.py")


class TestHomographyCalibration(unittest.TestCase):
    def test_exact_pinhole_roundtrip_and_yaml_output(self):
        # Generate synthetic ground -> pixel points from CameraModel (ROS +y left => w_right = -y_lat)
        cam = sim_render.CameraModel(h_mm=110.0, alpha_deg=12.5, f_px=325.0, width=640, height=480)
        overhang_m = 0.06
        ground_pts = [
            (0.30, 0.215),
            (0.30, -0.215),
            (0.60, 0.215),
            (0.60, -0.215),
            (1.00, 0.215),
            (1.00, -0.215),
        ]
        img_pts = []
        for d_m, y_m in ground_pts:
            u, v = cam.wd_to_uv(w_mm=-y_m * 1000.0, d_mm=(d_m + overhang_m) * 1000.0)
            img_pts.append((u, v))

        res = calib_mod.solve_homography(img_pts, ground_pts)
        self.assertLess(res["mean_err_mm"], 0.5)
        self.assertLess(res["max_err_mm"], 1.0)
        self.assertLess(res["max_px_err"], 0.1)
        self.assertGreater(abs(res["det"]), 1e-12)

        # Test projection on an unseen midpoint (0.80m, 0.0m)
        u_mid, v_mid = cam.wd_to_uv(w_mm=0.0, d_mm=(0.80 + overhang_m) * 1000.0)
        d_pred, y_pred = calib_mod.pixel_to_ground(res["H"], u_mid, v_mid)
        self.assertAlmostEqual(d_pred, 0.80, places=3)
        self.assertAlmostEqual(y_pred, 0.0, places=3)

        # Test YAML snippet parsing & strict ROS2 double_array float serialization
        snippet = calib_mod.format_yaml_snippet(res["H"])
        parsed = yaml.safe_load(snippet)
        self.assertTrue(parsed["use_homography"])
        self.assertEqual(len(parsed["homography_matrix"]), 9)
        self.assertTrue(
            all(isinstance(x, float) for x in parsed["homography_matrix"]),
            f"All homography_matrix entries must parse as float for ROS2 double_array: {parsed['homography_matrix']}",
        )
        # Also test exact identity matrix (0.0 and 1.0) serializes strictly as YAML floats
        id_parsed = yaml.safe_load(calib_mod.format_yaml_snippet(np.eye(3)))
        self.assertTrue(all(isinstance(x, float) for x in id_parsed["homography_matrix"]))

    def test_load_points_json_and_csv(self):
        pts = [
            {"u": 180, "v": 420, "d_bumper_m": 0.30, "y_lat_m": 0.215},
            {"u": 460, "v": 420, "d_bumper_m": 0.30, "y_lat_m": -0.215},
            {"u": 250, "v": 270, "d_bumper_m": 1.00, "y_lat_m": 0.215},
            {"u": 390, "v": 270, "d_bumper_m": 1.00, "y_lat_m": -0.215},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            jp = Path(tmp) / "pts.json"
            jp.write_text(json.dumps(pts), encoding="utf-8")
            ip, gp = calib_mod.load_points_file(jp)
            self.assertEqual(len(ip), 4)
            self.assertEqual(gp[0], (0.30, 0.215))

            cp = Path(tmp) / "pts.csv"
            with open(cp, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["u", "v", "d_bumper_m", "y_lat_m"])
                w.writeheader()
                w.writerows(pts)
            ip2, gp2 = calib_mod.load_points_file(cp)
            self.assertEqual(ip, ip2)
            self.assertEqual(gp, gp2)

        with self.assertRaises(ValueError):
            calib_mod.solve_homography([(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, 1)])


class TestSyntheticDatasetGenerator(unittest.TestCase):
    def test_flip_strictly_forbidden_and_rotation_capped(self):
        self.assertFalse(synth_mod.ALLOW_HFLIP)
        self.assertFalse(synth_mod.ALLOW_VFLIP)
        rng = __import__("random").Random(1)
        card = synth_mod.make_digit_card_bgra("5", rng)
        with self.assertRaises(ValueError):
            synth_mod.warp_prop_bgra(card, rng, allow_flip=True)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                synth_mod.generate_dataset(tmp, num_train=1, num_val=1, max_rot_deg=25.0)

    def test_generate_11class_dataset_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = synth_mod.generate_dataset(
                out_dir=tmp, num_train=8, num_val=3, seed=123, max_rot_deg=15.0, calib_count=6
            )
            self.assertEqual(info["num_train"], 8)
            self.assertEqual(info["num_val"], 3)
            self.assertEqual(info["calib_count"], 6)
            self.assertGreater(info["total_boxes"], 0)

            ds_yaml = yaml.safe_load(Path(info["dataset_yaml"]).read_text(encoding="utf-8"))
            self.assertEqual(ds_yaml["nc"], 11)
            self.assertEqual(ds_yaml["names"][0], "1")
            self.assertEqual(ds_yaml["names"][7], "8")
            self.assertEqual(ds_yaml["names"][8], "red_cone")
            self.assertEqual(ds_yaml["names"][9], "red_no_entry")
            self.assertEqual(ds_yaml["names"][10], "yellow_stop_line")

            calib_lines = [
                ln.strip() for ln in Path(info["calib_list"]).read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            self.assertEqual(len(calib_lines), 6)
            for p in calib_lines:
                self.assertTrue(Path(p).is_file(), f"Missing calib image: {p}")

            # Verify every generated YOLO label line
            for split in ("train", "val"):
                lbl_files = list((Path(tmp) / "labels" / split).glob("*.txt"))
                self.assertGreater(len(lbl_files), 0)
                for lf in lbl_files:
                    for ln in lf.read_text(encoding="utf-8").splitlines():
                        parts = ln.split()
                        self.assertEqual(len(parts), 5)
                        cid = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:])
                        self.assertTrue(0 <= cid < 11)
                        self.assertTrue(0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0)
                        self.assertTrue(0.0 < bw <= 1.0 and 0.0 < bh <= 1.0)

    def test_generate_8class_dataset_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                synth_mod.generate_dataset(tmp, num_train=1, num_val=1, num_classes=9)

            info = synth_mod.generate_dataset(
                out_dir=tmp,
                num_train=10,
                num_val=4,
                seed=456,
                max_rot_deg=15.0,
                calib_count=5,
                num_classes=8,
                mnist_dir=None,
            )
            self.assertEqual(info["num_classes"], 8)
            self.assertGreater(info["total_boxes"], 0)
            ds_yaml = yaml.safe_load(Path(info["dataset_yaml"]).read_text(encoding="utf-8"))
            self.assertEqual(ds_yaml["nc"], 8)
            self.assertEqual([ds_yaml["names"][i] for i in range(8)], ["1", "2", "3", "4", "5", "6", "7", "8"])

            for split in ("train", "val"):
                lbl_files = list((Path(tmp) / "labels" / split).glob("*.txt"))
                self.assertEqual(len(lbl_files), 10 if split == "train" else 4)
                for lf in lbl_files:
                    for ln in lf.read_text(encoding="utf-8").splitlines():
                        parts = ln.split()
                        self.assertEqual(len(parts), 5)
                        cid = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:])
                        self.assertTrue(0 <= cid < 8, f"8-class mode leaked cid={cid}")
                        self.assertTrue(0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0)
                        self.assertTrue(0.0 < bw <= 1.0 and 0.0 < bh <= 1.0)

    def test_3d_ground_homography_ellipse_aspect_and_guards(self):
        cam = sim_render.CameraModel(h_mm=110.0, alpha_deg=12.5, f_px=325.0, width=640, height=480)
        for w_mm, d_mm in ((0.0, 450.0), (-120.0, 800.0), (150.0, 320.0)):
            u1, v1 = synth_mod.project_3d_to_uv(w_mm, d_mm, z_mm=0.0)
            u2, v2 = cam.wd_to_uv(w_mm, d_mm)
            self.assertAlmostEqual(u1, u2, places=5)
            self.assertAlmostEqual(v1, v2, places=5)

        rng = __import__("random").Random(77)
        sticker = synth_mod.make_official_sticker_bgra("6", rng, handwritten=False, glossy_pvc=True, size=160)
        canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
        box = synth_mod.project_ground_prop_bgra(
            canvas, sticker, d_m=0.45, y_m=0.0, phys_w_m=0.13, phys_h_m=0.13, rot_deg=0.0
        )
        self.assertIsNotNone(box)
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        self.assertGreater(bw, 40)
        self.assertGreater(bh, 8)
        aspect = bw / float(bh)
        self.assertGreater(aspect, 2.8, f"Expected flattened 3.5:1~5:1 ellipse, got aspect={aspect:.2f}")

        with self.assertRaises(ValueError):
            synth_mod.project_ground_prop_bgra(canvas, sticker, d_m=0.45, y_m=0.0, phys_w_m=0.13, phys_h_m=0.13, allow_flip=True)
        with self.assertRaises(ValueError):
            synth_mod.project_ground_prop_bgra(canvas, sticker, d_m=0.45, y_m=0.0, phys_w_m=0.13, phys_h_m=0.13, rot_deg=20.0)

    def test_mnist_cache_load_and_offline_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_bank = synth_mod.load_mnist_digits(tmp, allow_download=False)
            self.assertEqual(sum(len(v) for v in empty_bank.values()), 0)

            # Create fake cached mnist_1_8.npz and verify fast load + dataset generation
            fake_glyph = np.zeros((28, 28), dtype=np.uint8)
            cv2.putText(fake_glyph, "3", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 255, 2)
            np.savez_compressed(
                Path(tmp) / "mnist_1_8.npz",
                **{f"d{d}": np.repeat(fake_glyph[None, :, :], 3, axis=0) for d in synth_mod.DIGITS8_CLASSES},
            )
            loaded = synth_mod.load_mnist_digits(tmp, allow_download=False)
            for d in synth_mod.DIGITS8_CLASSES:
                self.assertEqual(loaded[d].shape, (3, 28, 28))

            out_ds = Path(tmp) / "ds"
            info = synth_mod.generate_dataset(
                out_dir=out_ds,
                num_train=4,
                num_val=2,
                seed=99,
                num_classes=8,
                mnist_dir=tmp,
                allow_mnist_download=False,
            )
            self.assertEqual(info["mnist_samples"], 24)
            self.assertEqual(info["num_classes"], 8)

    def test_train_digits8_hardcoded_no_flip_params(self):
        self.assertEqual(train8_mod.FORCED_TRAIN_AUG_KWARGS["fliplr"], 0.0)
        self.assertEqual(train8_mod.FORCED_TRAIN_AUG_KWARGS["flipud"], 0.0)
        self.assertLessEqual(train8_mod.FORCED_TRAIN_AUG_KWARGS["degrees"], 15.0)


class TestCVComparisonTool(unittest.TestCase):
    def test_compare_three_modes_on_aged_warm_track(self):
        rng = __import__("random").Random(7)
        frames = []
        for _ in range(8):
            frm = synth_mod.make_synthetic_track_bg(rng, 640, 480)
            # Simulate warm/aged yellowed mat (pushes white S > 55, challenging legacy_hsv)
            arr = frm.astype(np.float32)
            arr[:, :, 0] *= 0.72
            arr[:, :, 1] *= 0.96
            arr[:, :, 2] *= 1.04
            frames.append(np.clip(arr, 0, 255).astype(np.uint8))

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metrics.csv"
            summary = cv_cmp.compare_frames(frames, out_csv=csv_path, out_video=None)
            self.assertTrue(csv_path.is_file())
            for mode in cv_cmp.MODES:
                self.assertIn(mode, summary)
                self.assertEqual(summary[mode]["frames"], 8.0)
            # relative_border should detect the lane reliably even on yellowed mat
            self.assertLessEqual(summary["relative_border"]["dropout_rate"], 0.25)


class TestPanelAndTelemetry(unittest.TestCase):
    def test_load_params_finals_maps_only(self):
        self.assertEqual(
            panel_server.MAP_FILES,
            ("finals_fork", "finals_fork_fast", "finals_fork_extreme", "finals_roundabout", "finals_roundabout_fast"),
        )
        self.assertEqual(panel_server.DEFAULT_MAP, "finals_fork")
        with self.assertRaises(FileNotFoundError):
            panel_server.load_params("fork")

        required_keys = {
            "lane_seg_mode", "yellow_detect_mode",
            "enable_semantic_hole_fill",
            "enable_cv_red_fallback", "allow_dual_digit_cover",
            "yellow_roi_bottom_ratio", "rear_axle_to_bumper_m",
            "straight_obstacle_speed_mps", "enable_obs_realign_reverse",
            "obs_realign_trigger_dist_m", "obs_realign_lat_margin_m",
            "enable_curve_cone_tactical_reverse", "curve_cone_tactical_rev_dist_m",
            "enable_curve_cone_inner_guard", "enable_sharp_curve_agile_steer",
            "fork_manual_branch",
            "fork_digit_overshoot_m",
            "yellow_h_low", "yellow_h_high", "yellow_s_min", "yellow_v_min",
            "red_h_low_1", "red_h_high_1", "red_h_low_2", "red_h_high_2",
            "red_s_min", "red_v_min", "red_cone_area_ratio_threshold",
            "stop_timeout", "low_timeout", "watchdog_rate_hz",
        }
        for map_name in ("finals_fork", "finals_roundabout"):
            payload = panel_server.load_params(map_name)
            self.assertEqual(payload["map"], map_name)
            found = {it["key"] for g in payload["groups"] for it in g["items"]}
            missing = required_keys - found
            self.assertFalse(missing, f"Map {map_name} missing panel keys: {missing}")

    def test_save_params_enum_validation_in_temp_dir(self):
        orig_dir = panel_server.CONFIG_DIR
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(REPO_ROOT / "tools" / "config" / "finals_fork.yaml", Path(tmp) / "finals_fork.yaml")
            panel_server.CONFIG_DIR = tmp
            try:
                ok, _msg = panel_server.save_params("finals_fork", {
                    "line_follower_node": {"lane_seg_mode": "invalid_mode_xyz"}
                })
                self.assertFalse(ok)

                ok2, msg2 = panel_server.save_params("finals_fork", {
                    "line_follower_node": {"lane_seg_mode": "hybrid", "allow_dual_digit_cover": True}
                })
                self.assertTrue(ok2, msg2)
                reloaded = panel_server.load_params("finals_fork")
                kv = {it["key"]: it["value"] for g in reloaded["groups"] for it in g["items"]}
                self.assertEqual(kv["lane_seg_mode"], "hybrid")
                self.assertTrue(kv["allow_dual_digit_cover"])
            finally:
                panel_server.CONFIG_DIR = orig_dir

    def test_panel_html_has_voltage_and_finals_only_ui(self):
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        self.assertIn("voltBadge", html)
        self.assertIn("11.6", html)
        self.assertIn("finals_fork", html)
        self.assertIn("finals_roundabout", html)
        self.assertIn("it.type==='enum'", html)
        self.assertIn('data-tier="bev_core"', html)
        self.assertNotIn('data-tier="legacy_core"', html)
        self.assertIn('data-tier="calibration"', html)
        self.assertNotIn("bevTopPill", html)
        self.assertIn("bevHud", html)
        self.assertNotIn('id="estop"', html)
        self.assertNotIn("segSel", html)
        self.assertNotIn("0 / 4", html)
        self.assertNotIn('<option value="fork">', html)

    def test_panel_three_tiers_and_b10_grouping(self):
        payload = panel_server.load_params("finals_fork")
        self.assertEqual(
            [t["id"] for t in payload["tiers"]],
            ["bev_core", "calibration"],
        )

        by_tier = {"bev_core": set(), "calibration": set()}
        for g in payload["groups"]:
            self.assertIn(g["tier"], by_tier)
            for it in g["items"]:
                by_tier[g["tier"]].add(it["key"])

        for core_key in ("target_speed", "bev_max_lat_accel_mps2", "max_yaw_rate",
                         "pp_lookahead_base_m", "pp_lookahead_speed_gain", "pp_curv_ff_gain",
                         "edge_max_dk_rate", "enable_clear_path_speed", "clear_straight_speed",
                         "straight_obstacle_speed_mps", "enable_obs_realign_reverse",
                         "obs_realign_trigger_dist_m", "obs_realign_lat_margin_m",
                         "enable_fork_digit_capture", "fork_digit_overshoot_m",
                         "fork_digit_max_dist_m", "fork_digit_max_shift_m",
                         "border_margin_m", "cone_margin_m", "no_entry_margin_m",
                         "obstacle_speed_mps", "no_entry_speed_mps",
                         "yellow_bumper_margin_m", "yellow_s_min", "yellow_v_min",
                         "enable_anti_stall_escape", "finish_min_cum_yaw_rad",
                         "fork_outer_branch", "fork_outer_time_penalty_s", "fork_min_votes"):
            self.assertIn(core_key, by_tier["bev_core"], f"Missing BEV key: {core_key}")

        for cal_key in ("yellow_roi_bottom_ratio", "crc_yellow_pad_y_px", "enable_brake_adaptation",
                        "rear_axle_to_bumper_m", "bev_wheelbase_m", "bev_kappa_max_left",
                        "bev_kappa_max_right", "detection_timeout_sec"):
            self.assertIn(cal_key, by_tier["calibration"], f"Missing calibration key: {cal_key}")

        lane_seg_spec = params_schema.find("line_follower_node", "lane_seg_mode")
        self.assertEqual(lane_seg_spec[3], ["relative_border", "hybrid", "legacy_hsv"])

        # B10: 6 red HSV params + red_cone_area_ratio_threshold directly follow enable_cv_red_fallback
        switch_grp = next(
            g for g in payload["groups"]
            if any(it["key"] == "enable_cv_red_fallback" for it in g["items"])
        )
        keys = [it["key"] for it in switch_grp["items"]]
        idx = keys.index("enable_cv_red_fallback")
        self.assertEqual(
            keys[idx + 1:idx + 8],
            ["red_h_low_1", "red_h_high_1", "red_h_low_2", "red_h_high_2",
             "red_s_min", "red_v_min", "red_cone_area_ratio_threshold"],
        )

        # No deleted legacy keys or dead DWA keys remain in schema
        all_keys = by_tier["bev_core"] | by_tier["calibration"]
        for removed in ("seg1_target_speed", "seg2_start_count", "planner_mode",
                        "enable_red_filter", "enable_soft_red_avoidance",
                        "enable_detection_override", "turn_duration",
                        "yellow_area_ratio_threshold", "yellow_permanent_count",
                        "bev_planner_mode", "enable_cbf_shield", "enable_obstacle_memory",
                        "clear_preview_dist_m", "active_decel_kp", "corridor_kp_y",
                        "bev_control_latency_s", "bev_rollout_horizon_m", "bev_centerline_bias",
                        "bev_memory_ttl_sec", "forward_memory_ttl_sec", "steering_controller_mode",
                        "use_white_filter", "white_s_max", "white_v_min",
                        "bev_imu_yaw_kp", "bev_steer_launch_v_floor"):
            self.assertNotIn(removed, all_keys)

    def test_b6_explicit_final_stop_ignores_long_temp_yellow_stop(self):
        self.assertFalse(hasattr(panel_server.PanelNode, "_tick"))
        with panel_server.SH.lock:
            panel_server.reset_round_locked()

        # Pre-start final=1 must be ignored
        panel_server.apply_segment_message("mode=finals s=0.00 count=0 branch=0 final=1", now=90.0)
        with panel_server.SH.lock:
            self.assertFalse(panel_server.SH.final_stopped)
            self.assertIsNone(panel_server.SH.timer_stop)

            # Start run at t=100.0
            panel_server.SH.timer_start = 100.0
            panel_server.SH.started = True
            panel_server.SH.track_state = "yellow_line_detected"
            panel_server.SH.yellow_count = 1
            panel_server.SH.last_yellow_ts = 101.0

        # Even if temporary yellow stop lasts > 2.5s (t=104.0), final=0 must NOT stop timer
        panel_server.apply_segment_message("mode=finals s=3.20 count=1 branch=0 final=0", now=104.0)
        with panel_server.SH.lock:
            self.assertFalse(panel_server.SH.final_stopped)
            self.assertIsNone(panel_server.SH.timer_stop)

        # Explicit final=1 stops the timer cleanly
        panel_server.apply_segment_message("mode=finals s=10.80 count=3 branch=0 final=1", now=122.5)
        with panel_server.SH.lock:
            self.assertTrue(panel_server.SH.final_stopped)
            self.assertEqual(panel_server.SH.timer_stop, 122.5)
            panel_server.reset_round_locked()

    def test_panel_backend_hardening_events_params_and_logs(self):
        # 1. save_params rejects non-numeric / NaN / bool values cleanly without crashing
        orig_dir = panel_server.CONFIG_DIR
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(REPO_ROOT / "tools" / "config" / "finals_fork.yaml", Path(tmp) / "finals_fork.yaml")
            panel_server.CONFIG_DIR = tmp
            try:
                for bad_val in ("", "nan", "inf", True):
                    ok, msg = panel_server.save_params("finals_fork", {
                        "line_follower_node": {"target_speed": bad_val}
                    })
                    self.assertFalse(ok)
                    self.assertIn("target_speed", msg)
            finally:
                panel_server.CONFIG_DIR = orig_dir

        # 2. read_recent_events preserves commas inside kv and supports >10 rows
        orig_logroot = panel_server.LOGROOT
        orig_state_dir = panel_server.STATE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            run_id = "test_run_01"
            log_dir = Path(tmp) / "logs" / run_id
            state_dir = Path(tmp) / "state"
            log_dir.mkdir(parents=True, exist_ok=True)
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "status.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
            rows = ["ts,t,src,area,event,kv\n"]
            for i in range(25):
                rows.append(f"100.{i},{i}.5,follow,red,avoid_on,side=L,d=0.45\n")
            (log_dir / "events.csv").write_text("".join(rows), encoding="utf-8")
            (log_dir / "follow.log").write_text("hello log\n", encoding="utf-8")

            panel_server.LOGROOT = str(Path(tmp) / "logs")
            panel_server.STATE_DIR = str(state_dir)
            try:
                evs = panel_server.read_recent_events()
                self.assertEqual(len(evs), 25)
                self.assertEqual(evs[-1]["kv"], "side=L,d=0.45")

                # 3. _logs rejects path traversal outside ALLOWED_LOG_FILES & Handler serves assets/status
                import io
                def _invoke_get(req_path):
                    buf = io.BytesIO()
                    h = panel_server.Handler.__new__(panel_server.Handler)
                    h.path = req_path
                    h.headers = {}
                    h.wfile = buf
                    h.requestline = f"GET {req_path} HTTP/1.1"
                    h.request_version = "HTTP/1.1"
                    h.client_address = ("127.0.0.1", 12345)
                    captured = {"status": 0, "headers": {}}
                    h.send_response = lambda code, msg=None: captured.__setitem__("status", code)
                    h.send_header = lambda k, v: captured["headers"].__setitem__(k.lower(), v)
                    h.end_headers = lambda: None
                    h.do_GET()
                    return captured["status"], captured["headers"], buf.getvalue()

                st_code, _hdrs, raw = _invoke_get("/api/logs?f=../../secret&offset=bad")
                body = json.loads(raw.decode("utf-8"))
                self.assertEqual(st_code, 400)
                self.assertFalse(body["ok"])

                st_code2, _hdrs2, raw2 = _invoke_get("/api/status")
                body2 = json.loads(raw2.decode("utf-8"))
                self.assertEqual(st_code2, 200)
                self.assertTrue(body2["ok"])
                self.assertIn("frame_age", body2)
                self.assertEqual(len(body2["events"]), 25)

                for asset in ("duo_hero_day.jpg", "atelier_banner.jpg",
                              "gemini_chibi.jpg", "deepseek_chibi.jpg", "duo_standby.jpg"):
                    acode, _ahdrs, abody = _invoke_get(f"/assets/{asset}")
                    self.assertEqual(acode, 200, f"Asset failed: {asset}")
                    self.assertGreater(len(abody), 1000, f"Asset empty: {asset}")

                # 4. read_diagnostics extracts perf metrics and keeps early milestones/faults across 100 perf rows
                diag_rows = [
                    "ts,t,src,area,event,kv\n",
                    "100.0,1.2,follow,yellow,stop_begin,count=1 s=2.40 finish=0\n",
                    "101.0,2.5,follow,state,change,from=tracking to=lost\n",
                    "102.0,3.0,follow,state,change,from=lost to=tracking\n",
                ]
                for i in range(100):
                    diag_rows.append(
                        f"110.{i},{10+i}.0,camera,camera,perf,fps=15.0 read_p50=63.45ms read_p95=67.39ms fails=0\n"
                    )
                    diag_rows.append(
                        f"110.{i},{10+i}.2,yolo,yolo,perf,proc_fps=14.5 dropped=1 e2e_p95=32.17ms\n"
                    )
                diag_rows.append("210.0,115.0,follow,red_src,detect,src=cv_only d=0.12\n")
                (log_dir / "events.csv").write_text("".join(diag_rows), encoding="utf-8")

                st_code3, _hdrs3, raw3 = _invoke_get("/api/status")
                body3 = json.loads(raw3.decode("utf-8"))
                self.assertEqual(st_code3, 200)
                self.assertAlmostEqual(body3["perf"]["cam_fps"], 15.0)
                self.assertAlmostEqual(body3["perf"]["cam_read_p95"], 67.39)
                self.assertEqual(body3["perf"]["cam_fails"], 0)
                self.assertAlmostEqual(body3["perf"]["yolo_fps"], 14.5)
                self.assertEqual(body3["perf"]["yolo_dropped"], 1)
                self.assertAlmostEqual(body3["perf"]["yolo_e2e_p95"], 32.17)
                self.assertTrue(body3["red_hint"]["active"])
                self.assertEqual(body3["red_hint"]["src"], "cv_only")

                # Early yellow stop & lost state survive 200 perf rows; normal tracking & perf rows are filtered out
                m_pairs = [(m["area"], m["event"]) for m in body3["milestones"]]
                self.assertEqual(m_pairs, [("yellow", "stop_begin"), ("state", "change")])
                self.assertIn("to=lost", body3["milestones"][1]["kv"])
                self.assertFalse(body3["safety_active"])

                # 5. safety_active tracks deadman_on -> deadman_off transitions accurately
                with open(log_dir / "events.csv", "a", encoding="utf-8") as ef:
                    ef.write("220.0,120.0,safety,safety,deadman_on,reason=upstream_silence upstream_silence=0.54s\n")
                self.assertTrue(panel_server.read_diagnostics()["safety_active"])
                with open(log_dir / "events.csv", "a", encoding="utf-8") as ef:
                    ef.write("221.0,121.0,safety,safety,deadman_off,last_src=/cmd_vel_stop upstream_silence=0.02s\n")
                self.assertFalse(panel_server.read_diagnostics()["safety_active"])

                # 6. run_elapsed_sec aligns with meta.json started_iso and HTML uses run_elapsed_sec (not lap timer)
                import datetime as _dt
                (log_dir / "meta.json").write_text(
                    json.dumps({"started_iso": (_dt.datetime.now() - _dt.timedelta(seconds=25)).isoformat()}),
                    encoding="utf-8",
                )
                elapsed_val = panel_server._read_run_elapsed_sec(str(log_dir))
                self.assertIsNotNone(elapsed_val)
                self.assertGreaterEqual(elapsed_val, 20.0)
                html_txt = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
                self.assertIn("d.run_elapsed_sec", html_txt)
                self.assertNotIn("d.timer.elapsed - Number(lastDigit.t", html_txt)
                self.assertNotIn("d.timer.elapsed - Number(t1.cbf_last_t", html_txt)
                for hook in ("btnStartToggle", "topMapSwitch", "btnSwitchMap", "/api/start", "/api/map/switch"):
                    self.assertIn(hook, html_txt, f"Missing UI hook: {hook}")

                # 7. POST /api/start and POST /api/map/switch end-to-end tests
                class _FakeNode:
                    def __init__(self):
                        self.start_calls = []

                    def set_start_cmd(self, val):
                        self.start_calls.append(bool(val))

                    def estop(self):
                        self.start_calls.append(False)

                    def apply_local_start_state(self, desired):
                        self.start_calls.append(bool(desired))
                        with panel_server.SH.lock:
                            panel_server.SH.start_cmd = bool(desired)
                            panel_server.SH.started = bool(desired)
                            panel_server.SH.locked = bool(desired)

                def _invoke_post(path_str, payload):
                    import io as _io
                    raw_body = json.dumps(payload).encode("utf-8")
                    buf = _io.BytesIO()
                    h = panel_server.Handler.__new__(panel_server.Handler)
                    h.path = path_str
                    h.headers = {"Content-Length": str(len(raw_body))}
                    h.rfile = _io.BytesIO(raw_body)
                    h.wfile = buf
                    h.requestline = f"POST {path_str} HTTP/1.1"
                    h.request_version = "HTTP/1.1"
                    h.client_address = ("127.0.0.1", 12345)
                    cap = {"status": 0}
                    h.send_response = lambda code, msg=None: cap.__setitem__("status", code)
                    h.send_header = lambda k, v: None
                    h.end_headers = lambda: None
                    h.do_POST()
                    return cap["status"], json.loads(buf.getvalue().decode("utf-8"))

                orig_node = panel_server.NODE
                orig_locked = panel_server.SH.locked
                orig_start_cmd = panel_server.SH.start_cmd
                orig_restart = panel_server.SH.restart
                fake_node = _FakeNode()
                panel_server.NODE = fake_node
                panel_server.SH.locked = False
                panel_server.SH.start_cmd = False
                panel_server.SH.restart = None
                try:
                    # Switch map to finals_roundabout writes cmd.switch_map cleanly
                    sc_sw, body_sw = _invoke_post("/api/map/switch", {"map": "finals_roundabout"})
                    self.assertEqual(sc_sw, 200, body_sw)
                    self.assertTrue(body_sw["ok"])
                    self.assertEqual((state_dir / "cmd.switch_map").read_text(encoding="utf-8"), "finals_roundabout")
                    self.assertEqual(body_sw["restart"]["map"], "finals_roundabout")

                    # Invalid map rejected with 400
                    sc_bad, _ = _invoke_post("/api/map/switch", {"map": "unknown_map"})
                    self.assertEqual(sc_bad, 400)

                    # Starting while restarting is blocked (409), then allowed once ready/idle
                    sc_busy, _ = _invoke_post("/api/start", {"start": True})
                    self.assertEqual(sc_busy, 409)
                    panel_server.SH.restart = None

                    sc_go, body_go = _invoke_post("/api/start", {"start": True})
                    self.assertEqual(sc_go, 200, body_go)
                    self.assertTrue(body_go["started"])
                    self.assertEqual(fake_node.start_calls[-1], True)

                    # Locked while running blocks /api/map/switch (423), but /api/start false is always allowed
                    panel_server.SH.locked = True
                    sc_lk, _ = _invoke_post("/api/map/switch", {"map": "finals_fork"})
                    self.assertEqual(sc_lk, 423)

                    sc_stop, body_stop = _invoke_post("/api/start", {"start": False})
                    self.assertEqual(sc_stop, 200, body_stop)
                    self.assertFalse(body_stop["started"])
                    self.assertFalse(panel_server.SH.locked)
                    self.assertEqual(fake_node.start_calls[-1], False)
                finally:
                    panel_server.NODE = orig_node
                    panel_server.SH.locked = orig_locked
                    panel_server.SH.start_cmd = orig_start_cmd
                    panel_server.SH.restart = orig_restart
            finally:
                panel_server.LOGROOT = orig_logroot
                panel_server.STATE_DIR = orig_state_dir

    def test_raw_video_recorder_and_keyframe_extractor_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            cap_dir = Path(tmp) / "raw_videos"
            rec = panel_server.RawVideoRecorder(capture_dir=str(cap_dir))
            ok, fname = rec.start(scene="hard_neg!@#", lighting="dim_shadow", fps=10.0)
            self.assertTrue(ok, fname)
            self.assertIn("hard_neg", fname)
            self.assertIn("dim_shadow", fname)

            # Push 20 frames across 2.0 seconds (moving square -> distinct frames, plus static duplicates)
            t0 = 1000.0
            for i in range(20):
                img = np.full((240, 320, 3), 210, dtype=np.uint8)
                # First 10 frames move a textured box; last 10 stay static to test dedup
                x_off = (i * 22) if i < 10 else (9 * 22)
                cv2.rectangle(img, (10 + x_off, 40), (70 + x_off, 180), (20, 20, 220), -1)
                cv2.putText(img, str(i), (15 + x_off, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
                rec.push_frame(img, now=t0 + i * 0.11)

            ok_stop, info = rec.stop()
            self.assertTrue(ok_stop, info)
            self.assertGreaterEqual(info["frames"], 10)
            files = rec.list_files()
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0]["name"], info["filename"])

            # Path traversal must be rejected
            self.assertIsNone(rec.resolve_safe_path("../secret.mp4"))
            self.assertIsNotNone(rec.resolve_safe_path(info["filename"]))

            # Extract keyframes: should deduplicate static tail and auto-create empty labels for hard_neg
            out_dir = Path(tmp) / "keyframes"
            summary = kf_mod.extract_directory(
                cap_dir, out_dir, interval_sec=0.1, min_diff=4.0, min_sharpness=10.0
            )
            self.assertEqual(summary["video_count"], 1)
            self.assertGreaterEqual(summary["total_saved"], 3)
            self.assertGreater(summary["videos"][0]["skipped_dup"], 0)
            self.assertTrue(summary["videos"][0]["is_hard_neg"])
            imgs = list((out_dir / "images").glob("*.jpg"))
            lbls = list((out_dir / "labels").glob("*.txt"))
            self.assertEqual(len(imgs), summary["total_saved"])
            self.assertEqual(len(lbls), summary["total_saved"])
            self.assertTrue((out_dir / "manifest.json").is_file())

            # Delete file via recorder API
            ok_del, _ = rec.delete_file(info["filename"])
            self.assertTrue(ok_del)
            self.assertEqual(len(rec.list_files()), 0)

            # Test synchronized debug blackbox bundle (.zip with mp4 + follow_slice + events_slice + timestamps)
            dbg_dir = Path(tmp) / "debug_runs"
            fake_log_dir = Path(tmp) / "run_log"
            fake_log_dir.mkdir(parents=True, exist_ok=True)
            (fake_log_dir / "follow.log").write_text("old line\n", encoding="utf-8")
            (fake_log_dir / "events.csv").write_text("ts,t,src,area,event,kv\n", encoding="utf-8")
            (fake_log_dir / "params_snapshot.yaml").write_text("line_follower_node: {}\n", encoding="utf-8")

            rec2 = panel_server.RawVideoRecorder(capture_dir=str(cap_dir), debug_dir=str(dbg_dir))
            ok_d, dfn = rec2.start(scene="fork_test", fps=10.0, source="debug", log_dir=str(fake_log_dir))
            self.assertTrue(ok_d, dfn)
            with open(fake_log_dir / "follow.log", "a", encoding="utf-8") as fl:
                fl.write("[DEC] ctrl mode=fork_right branch=1 v=0.35 yaw=-0.80\n")
            with open(fake_log_dir / "events.csv", "a", encoding="utf-8") as ef:
                ef.write("100,1.2,follow,ctrl,log,mode=fork_right\n")
            for i in range(6):
                img = np.full((240, 320, 3), 180, dtype=np.uint8)
                rec2.push_frame(img, now=2000.0 + i * 0.12)
            ok_ds, dinfo = rec2.stop()
            self.assertTrue(ok_ds, dinfo)
            self.assertTrue(dinfo["filename"].endswith(".zip"))
            zip_fp = rec2.resolve_safe_path(dinfo["filename"])
            self.assertIsNotNone(zip_fp)
            import zipfile as _zf
            with _zf.ZipFile(zip_fp, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("frame_timestamps.csv", names)
                self.assertIn("follow_slice.log", names)
                self.assertIn("events_slice.csv", names)
                self.assertIn("params_snapshot.yaml", names)
                self.assertIn("meta.json", names)
                self.assertIn("fork_right", zf.read("follow_slice.log").decode("utf-8"))

        # Panel HTML includes recorder drawer hooks
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        self.assertIn("btnRecToggle", html)
        self.assertIn("recMode", html)
        self.assertIn("/api/record/start", html)
        self.assertIn("/api/record/stop", html)
        self.assertIn("/api/record/download/", html)

    def test_brake_speed_params_schema_streamlined_and_save(self):
        self.assertFalse(hasattr(panel_server, "SPEED_BRAKE_PRESETS"))
        self.assertFalse(hasattr(panel_server, "apply_preset"))

        expected_specs = {
            "enable_sqrt_brake_envelope": ("bool", 0, 1),
            "enable_closed_loop_brake": ("bool", 0, 1),
            "brake_damping_gain": ("float", 0.2, 2.0),
            "brake_zero_cutoff_mps": ("float", 0.005, 0.08),
            "enable_clear_path_speed": ("bool", 0, 1),
            "clear_straight_speed": ("float", 0.35, 0.95),
            "max_accel_mps2": ("float", 0.3, 2.5),
            "max_decel_mps2": ("float", 0.8, 4.0),
            "curve_expand_gain": ("float", 0.0, 0.06),
            "curve_expand_max_m": ("float", 0.0, 0.06),
            "curve_cone_ignore_margin_m": ("float", 0.0, 0.05),
            "edge_glare_blue_b_minus_r": ("int", 4, 35),
            "edge_glare_blue_b_minus_g": ("int", 2, 25),
        }
        expected_switches = [
            "enable_concentric_curve_mode",
            "enable_obs_realign_reverse",
            "enable_edge_geo_straightener",
            "enable_shadow_edge_guard",
            "enable_odom_freeze_fallback",
            "enable_curve_cone_tactical_reverse",
        ]
        expected_top9 = [
            "curve_expand_gain",
            "curve_expand_max_m",
            "curve_cone_ignore_margin_m",
            "target_speed",
            "clear_straight_speed",
            "bev_max_lat_accel_mps2",
            "obs_realign_trigger_dist_m",
            "edge_glare_blue_b_minus_r",
            "yellow_bumper_margin_m",
        ]

        for map_name in ("finals_fork", "finals_roundabout"):
            payload = panel_server.load_params(map_name)
            self.assertNotIn("presets", payload)

            bev_groups = [g for g in payload["groups"] if g["tier"] == "bev_core"]
            cal_groups = [g for g in payload["groups"] if g["tier"] == "calibration"]
            self.assertGreaterEqual(len(bev_groups), 3)

            sw_grp = bev_groups[0]
            self.assertEqual(sw_grp.get("kind"), "switch_cards")
            self.assertTrue(sw_grp.get("default_open"))
            sw_keys = [it["key"] for it in sw_grp["items"]]
            self.assertEqual(sw_keys, ["fork_manual_branch"] + expected_switches)
            for it in sw_grp["items"]:
                if it["key"] in expected_switches:
                    self.assertIn("card", it)
                    for ck in ("title", "badge", "scenario", "when_on", "when_off"):
                        self.assertTrue(it["card"].get(ck), f"Missing card.{ck} for {it['key']}")

            top9_grp = bev_groups[1]
            self.assertTrue(top9_grp.get("default_open"))
            self.assertFalse(top9_grp.get("advanced", False))
            self.assertEqual([it["key"] for it in top9_grp["items"]], expected_top9)

            for adv_g in bev_groups[2:]:
                self.assertTrue(adv_g.get("advanced", False), f"Expected advanced=True on {adv_g['group']}")
                self.assertFalse(adv_g.get("default_open", True), f"Expected default_open=False on {adv_g['group']}")
            for cg in cal_groups:
                self.assertFalse(cg.get("default_open", True), f"Expected default_open=False on {cg['group']}")

            seen_keys = []
            by_key = {}
            tier_by_key = {}
            for g in payload["groups"]:
                for it in g["items"]:
                    seen_keys.append(it["key"])
                    by_key[it["key"]] = it
                    tier_by_key[it["key"]] = g["tier"]
            self.assertEqual(len(seen_keys), len(set(seen_keys)), f"Duplicate keys in {map_name}")

            for k, (typ, lo, hi) in expected_specs.items():
                self.assertIn(k, by_key, f"Missing param '{k}' in {map_name}")
                self.assertIn(tier_by_key[k], ("calibration", "bev_core"),
                              f"'{k}' should be in calibration or bev_core, got {tier_by_key[k]}")
                it = by_key[k]
                self.assertEqual(it["type"], typ)
                if typ == "float":
                    self.assertAlmostEqual(it["min"], lo, places=6)
                    self.assertAlmostEqual(it["max"], hi, places=6)

            self.assertTrue(by_key["enable_concentric_curve_mode"]["value"])
            self.assertTrue(by_key["enable_obs_realign_reverse"]["value"])
            self.assertTrue(by_key["enable_edge_geo_straightener"]["value"])
            self.assertFalse(by_key["enable_shadow_edge_guard"]["value"])
            self.assertTrue(by_key["enable_odom_freeze_fallback"]["value"])
            self.assertFalse(by_key["enable_curve_cone_tactical_reverse"]["value"])
            self.assertEqual(by_key["edge_glare_blue_b_minus_r"]["value"], 24)
            self.assertEqual(by_key["edge_glare_blue_b_minus_g"]["value"], 12)

        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        for hook in ("sw-panel", "sw-card", "fork-inline", "adv-drawer"):
            self.assertIn(hook, html)

        fastdds_xml = REPO_ROOT / "tools" / "config" / "fastdds_shm_4mb.xml"
        self.assertTrue(fastdds_xml.exists())
        self.assertIn("4194304", fastdds_xml.read_text(encoding="utf-8"))
        start_sh = (REPO_ROOT / "tools" / "start.sh").read_text(encoding="utf-8")
        self.assertIn("FASTRTPS_DEFAULT_PROFILES_FILE", start_sh)

        # Save and range validation in temp config dir
        orig_dir = panel_server.CONFIG_DIR
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(REPO_ROOT / "tools" / "config" / "finals_fork.yaml", Path(tmp) / "finals_fork.yaml")
            panel_server.CONFIG_DIR = tmp
            try:
                for bad_kv in (
                    {"brake_damping_gain": 2.5},
                    {"brake_zero_cutoff_mps": 0.001},
                    {"clear_straight_speed": 1.20},
                    {"max_accel_mps2": 3.0},
                    {"max_decel_mps2": 0.4},
                    {"curve_expand_gain": 0.10},
                    {"curve_expand_max_m": 0.10},
                ):
                    ok_bad, _ = panel_server.save_params("finals_fork", {"line_follower_node": bad_kv})
                    self.assertFalse(ok_bad, f"Expected range rejection for {bad_kv}")

                ok_good, msg_good = panel_server.save_params("finals_fork", {
                    "line_follower_node": {
                        "enable_sqrt_brake_envelope": True,
                        "enable_closed_loop_brake": True,
                        "brake_damping_gain": 1.15,
                        "brake_zero_cutoff_mps": 0.03,
                        "enable_clear_path_speed": True,
                        "clear_straight_speed": 0.74,
                        "max_accel_mps2": 1.10,
                        "max_decel_mps2": 2.80,
                        "curve_expand_gain": 0.022,
                    }
                })
                self.assertTrue(ok_good, msg_good)
                reloaded = panel_server.load_params("finals_fork")
                kv = {it["key"]: it["value"] for g in reloaded["groups"] for it in g["items"]}
                self.assertAlmostEqual(kv["brake_damping_gain"], 1.15, places=6)
                self.assertAlmostEqual(kv["brake_zero_cutoff_mps"], 0.03, places=6)
                self.assertAlmostEqual(kv["clear_straight_speed"], 0.74, places=6)
                self.assertAlmostEqual(kv["curve_expand_gain"], 0.022, places=6)
            finally:
                panel_server.CONFIG_DIR = orig_dir

    def test_brake_speed_dec_telemetry_parsing_and_status_api(self):
        # 1. Direct [DEC] line parser covers short and canonical keys, units, and ignores invalid values
        p1 = panel_server.parse_dec_telemetry_line(
            "[INFO] [123.4] [line_follower]: [DEC] ctrl mode=straight v=0.58 "
            "v_safe_cap=0.684 clear_score=0.915 brake_cmd=-0.145 a_eff=1.782"
        )
        self.assertAlmostEqual(p1["v_safe_cap_mps"], 0.684, places=3)
        self.assertAlmostEqual(p1["clear_path_score"], 0.915, places=3)
        self.assertAlmostEqual(p1["brake_cmd_mps"], -0.145, places=3)
        self.assertAlmostEqual(p1["effective_brake_decel_mps2"], 1.782, places=3)

        p2 = panel_server.parse_dec_telemetry_line(
            "v_safe_cap_mps=0.62m/s clear_path_score=0.75 brake_cmd_mps=0.00m/s effective_brake_decel_mps2=1.90m/s2"
        )
        self.assertAlmostEqual(p2["v_safe_cap_mps"], 0.62, places=3)
        self.assertAlmostEqual(p2["clear_path_score"], 0.75, places=3)
        self.assertAlmostEqual(p2["brake_cmd_mps"], 0.0, places=3)
        self.assertAlmostEqual(p2["effective_brake_decel_mps2"], 1.9, places=3)

        # Non-[DEC] lines are skipped when require_dec_tag=True
        agg = panel_server.extract_brake_speed_telemetry([
            "plain debug line v_safe_cap=9.99 clear_score=0.11",
            "[DEC] ctrl v_safe_cap=0.65 clear_score=0.88",
            "[DEC] yellow brake_begin brake_cmd=-0.21 a_eff=1.75",
        ])
        self.assertAlmostEqual(agg["v_safe_cap_mps"], 0.65, places=3)
        self.assertAlmostEqual(agg["clear_path_score"], 0.88, places=3)
        self.assertAlmostEqual(agg["brake_cmd_mps"], -0.21, places=3)
        self.assertAlmostEqual(agg["effective_brake_decel_mps2"], 1.75, places=3)

        # Missing fields gracefully remain None
        empty_agg = panel_server.extract_brake_speed_telemetry(["[DEC] ctrl mode=straight v=0.40"])
        for k in ("v_safe_cap_mps", "clear_path_score", "brake_cmd_mps", "effective_brake_decel_mps2"):
            self.assertIsNone(empty_agg[k])

        # 2. Integration with read_diagnostics & /api/status (events.csv + follow.log)
        orig_logroot = panel_server.LOGROOT
        orig_state_dir = panel_server.STATE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            run_id = "test_bs_telem"
            log_dir = Path(tmp) / "logs" / run_id
            state_dir = Path(tmp) / "state"
            log_dir.mkdir(parents=True, exist_ok=True)
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "status.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
            (log_dir / "events.csv").write_text(
                "ts,t,src,area,event,kv\n"
                "100.1,1.0,follow,ctrl,log,mode=straight v=0.55 v_safe_cap=0.71 clear_score=0.86 a_eff=1.82\n",
                encoding="utf-8",
            )
            (log_dir / "follow.log").write_text(
                "[DEC] yellow brake_begin brake_cmd=-0.185 a_eff=1.790\n",
                encoding="utf-8",
            )
            panel_server.LOGROOT = str(Path(tmp) / "logs")
            panel_server.STATE_DIR = str(state_dir)
            try:
                diag = panel_server.read_diagnostics()
                bs = diag["brake_speed"]
                self.assertAlmostEqual(bs["v_safe_cap_mps"], 0.71, places=3)
                self.assertAlmostEqual(bs["clear_path_score"], 0.86, places=3)
                self.assertAlmostEqual(bs["brake_cmd_mps"], -0.185, places=3)
                self.assertAlmostEqual(bs["effective_brake_decel_mps2"], 1.79, places=3)
                # ctrl rows must still not pollute milestones
                self.assertEqual(diag["milestones"], [])

                import io
                buf = io.BytesIO()
                h = panel_server.Handler.__new__(panel_server.Handler)
                h.path = "/api/status"
                h.headers = {}
                h.wfile = buf
                h.requestline = "GET /api/status HTTP/1.1"
                h.request_version = "HTTP/1.1"
                h.client_address = ("127.0.0.1", 12345)
                captured = {"status": 0}
                h.send_response = lambda code, msg=None: captured.__setitem__("status", code)
                h.send_header = lambda k, v: None
                h.end_headers = lambda: None
                h.do_GET()
                self.assertEqual(captured["status"], 200)
                body = json.loads(buf.getvalue().decode("utf-8"))
                self.assertIn("brake_speed", body)
                self.assertAlmostEqual(body["brake_speed"]["v_safe_cap_mps"], 0.71, places=3)
                self.assertAlmostEqual(body["brake_speed"]["brake_cmd_mps"], -0.185, places=3)
            finally:
                panel_server.LOGROOT = orig_logroot
                panel_server.STATE_DIR = orig_state_dir

        # 3. Panel HTML surfaces the cleaned Edge-Arc HUD & removes obsolete preset/DWA UI clutter
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        for token in (
            "bevHud", "bevHudPhase", "bevHudKappa", "bevHudSafe", "bevHudCap",
            "bevHudDigits", "bevHudFlags", "bevCompassArrow", "d.bev",
        ):
            self.assertIn(token, html, f"Missing UI hook '{token}' in tools/panel/index.html")
        for removed_ui in ("presetSel", "btnApplyPreset", "bevCostBars", "bevHudArc", "两段式轨迹规划"):
            self.assertNotIn(removed_ui, html, f"Obsolete UI hook '{removed_ui}' still in index.html")


class TestSimulatorFixesAndPerturbations(unittest.TestCase):
    def test_off_track_distance_and_accumulation(self):
        centerline = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0]], dtype=np.float64)
        self.assertAlmostEqual(sim_render.point_to_polyline_distance_mm(500.0, 0.0, centerline), 0.0, places=5)
        self.assertAlmostEqual(sim_render.point_to_polyline_distance_mm(500.0, 150.0, centerline), 150.0, places=5)
        self.assertAlmostEqual(sim_render.point_to_polyline_distance_mm(1250.0, 500.0, centerline), 250.0, places=5)

        tracker = sim_world.OffTrackTracker(centerline, lane_width_mm=430.0)
        # Inside half-lane (215 mm) -> off_track stays 0
        self.assertAlmostEqual(tracker.update(500.0, 180.0, 0.1), 0.0, places=6)
        self.assertFalse(tracker.is_off_track)
        # Outside half-lane (260 mm > 215 mm) -> accumulates dt
        self.assertAlmostEqual(tracker.update(500.0, 260.0, 0.25), 0.25, places=6)
        self.assertTrue(tracker.is_off_track)
        self.assertAlmostEqual(tracker.update(500.0, 260.0, 0.50), 0.75, places=6)
        tracker.reset()
        self.assertEqual(tracker.off_track_s, 0.0)

    def test_renderer_lighting_and_finals_props(self):
        track_json = REPO_ROOT / "tools" / "sim" / "tracks" / "fork_s.json"
        renderer = sim_render.TrackRenderer(
            str(track_json), random_yellow=2, cones=2, no_entry=2, prop_seed=99
        )
        self.assertEqual(len(renderer.injected_props["random_yellow"]), 2)
        self.assertEqual(len(renderer.injected_props["cones"]), 2)
        self.assertEqual(len(renderer.injected_props["no_entry"]), 2)

        x0, y0 = renderer.meta["centerline_mm"][0]
        x1, y1 = renderer.meta["centerline_mm"][2]
        yaw = math.atan2(y1 - y0, x1 - x0)
        img_clean = renderer.render(x0, y0, yaw)
        img_pert = renderer.render(x0, y0, yaw, blur=0.8, gain=0.85, color_cast="warm", glare=0.4)
        self.assertEqual(img_clean.shape, (480, 640, 3))
        self.assertEqual(img_pert.shape, (480, 640, 3))
        self.assertEqual(img_pert.dtype, np.uint8)
        self.assertFalse(np.array_equal(img_clean, img_pert))

    def test_tune_parse_world_three_tuple_unpack(self):
        with tempfile.TemporaryDirectory() as tmp:
            wlog = Path(tmp) / "world.log"
            wlog.write_text(
                "[INFO] [100.000] [sim_world]: [sim] s=1.20 off=0.00 lat=10mm v=0.400 yaw=0.0\n"
                "[INFO] [101.000] [sim_world]: [sim] s=1.60 off=0.35 lat=240mm v=0.400 yaw=0.0\n"
                "[INFO] [102.000] [sim_world]: [sim] s=2.00 off=0.35 lat=50mm v=0.400 yaw=0.0\n",
                encoding="utf-8",
            )
            off, smax, fps = sim_tune.parse_world(wlog)
            self.assertAlmostEqual(off, 0.35, places=3)
            self.assertAlmostEqual(smax, 2.00, places=3)
            self.assertAlmostEqual(fps, 30.0, places=1)
        # Ensure tune.py source unpacks 3 values properly
        tune_src = (REPO_ROOT / "tools" / "sim" / "tune.py").read_text(encoding="utf-8")
        self.assertIn("off, smax, fps = parse_world(wlog)", tune_src)

    def test_camera_model_pinhole_identity_pitch_jitter_and_homography_roundtrip(self):
        # 1. Default pinhole CameraModel(h_mm=110.0, alpha_deg=12.5, f_px=325.0) 100% backward compatible
        cam_default = sim_render.CameraModel()
        cam_explicit = sim_render.CameraModel(
            h_mm=110.0, alpha_deg=12.5, f_px=325.0, width=640, height=480, pitch_jitter_deg=0.0
        )
        self.assertFalse(cam_default.use_homography)
        self.assertAlmostEqual(cam_default.effective_alpha_deg, 12.5, places=9)
        for w_mm, d_mm in ((0.0, 350.0), (-150.0, 600.0), (215.0, 1000.0)):
            u0, v0 = cam_default.wd_to_uv(w_mm, d_mm)
            u1, v1 = cam_explicit.wd_to_uv(w_mm, d_mm)
            self.assertAlmostEqual(u0, u1, places=9)
            self.assertAlmostEqual(v0, v1, places=9)
            w_back, d_back = cam_default.uv_to_wd(u0, v0)
            self.assertAlmostEqual(w_back, w_mm, places=5)
            self.assertAlmostEqual(d_back, d_mm, places=5)

        # 2. pitch_jitter_deg shifts projection identically to alpha_deg + pitch_jitter_deg
        cam_jit_pos = sim_render.CameraModel(pitch_jitter_deg=1.5)
        cam_alpha_pos = sim_render.CameraModel(alpha_deg=14.0)
        cam_jit_neg = sim_render.CameraModel(pitch_jitter_deg=-1.5)
        for w_mm, d_mm in ((0.0, 500.0), (180.0, 800.0)):
            u_def, v_def = cam_default.wd_to_uv(w_mm, d_mm)
            u_jp, v_jp = cam_jit_pos.wd_to_uv(w_mm, d_mm)
            u_ap, v_ap = cam_alpha_pos.wd_to_uv(w_mm, d_mm)
            _u_jn, v_jn = cam_jit_neg.wd_to_uv(w_mm, d_mm)
            self.assertAlmostEqual(u_jp, u_ap, places=9)
            self.assertAlmostEqual(v_jp, v_ap, places=9)
            # Positive downward pitch moves ground point UP in image (smaller v)
            self.assertLess(v_jp, v_def - 5.0)
            self.assertGreater(v_jn, v_def + 5.0)
        self.assertLess(cam_jit_pos.distance_at_row(300), cam_default.distance_at_row(300))
        self.assertGreater(cam_jit_neg.distance_at_row(300), cam_default.distance_at_row(300))

        # 3. CameraModel.from_homography_matrix round-trip (img_to_ground & ground_to_img + pitch_jitter_deg)
        overhang_m = 0.06
        ground_pts = [
            (0.30, 0.215), (0.30, -0.215),
            (0.60, 0.215), (0.60, -0.215),
            (1.00, 0.215), (1.00, -0.215),
        ]
        img_pts = [
            cam_default.wd_to_uv(w_mm=-y_m * 1000.0, d_mm=(d_m + overhang_m) * 1000.0)
            for d_m, y_m in ground_pts
        ]
        solved = calib_mod.solve_homography(img_pts, ground_pts)
        H_i2g = solved["H"]
        H_g2i = solved["H_inv"]

        cam_h_i2g = sim_render.CameraModel.from_homography_matrix(
            solved["H_flat"], width=640, height=480, pitch_jitter_deg=0.0, direction="img_to_ground"
        )
        cam_h_g2i = sim_render.CameraModel.from_homography_matrix(
            H_g2i, width=640, height=480, pitch_jitter_deg=0.0, direction="ground_to_img"
        )
        self.assertTrue(cam_h_i2g.use_homography)
        self.assertTrue(cam_h_g2i.use_homography)

        for d_m, y_m in ((0.35, 0.12), (0.75, -0.18), (1.10, 0.0)):
            u_ref, v_ref = cam_default.ground_to_pixel_m(d_m, y_m)
            for ch in (cam_h_i2g, cam_h_g2i):
                u_h, v_h = ch.ground_to_pixel_m(d_m, y_m)
                self.assertAlmostEqual(u_h, u_ref, places=2)
                self.assertAlmostEqual(v_h, v_ref, places=2)
                d_back, y_back = ch.pixel_to_ground_m(u_h, v_h)
                self.assertAlmostEqual(d_back, d_m, places=4)
                self.assertAlmostEqual(y_back, y_m, places=4)
                # wd_to_uv <-> uv_to_wd round-trip in mm
                w_mm = -y_m * 1000.0
                d_mm = (d_m + overhang_m) * 1000.0
                u_wd, v_wd = ch.wd_to_uv(w_mm, d_mm)
                w_rt, d_rt = ch.uv_to_wd(u_wd, v_wd)
                self.assertAlmostEqual(w_rt, w_mm, places=2)
                self.assertAlmostEqual(d_rt, d_mm, places=2)

        # Sky pixels above horizon cleanly yield inf / NaN
        self.assertEqual(cam_h_i2g.distance_at_row(50), float("inf"))
        self.assertAlmostEqual(cam_h_i2g.distance_at_row(300), cam_default.distance_at_row(300), delta=2.0)

        # Homography + pitch_jitter_deg matches true 3D GroundProjector pitch rotation to sub-pixel precision,
        # and matches pinhole vertical v-shift identically
        def _gp_pinhole_uv(d_m, y_m, pitch_deg):
            a = math.radians(pitch_deg)
            d_cam = d_m + overhang_m
            xc = -y_m
            yc = -d_cam * math.sin(a) + 0.11 * math.cos(a)
            zc = d_cam * math.cos(a) + 0.11 * math.sin(a)
            return 320.0 + 325.0 * (xc / zc), 240.0 + 325.0 * (yc / zc)

        gp_img_pts = [_gp_pinhole_uv(d_m, y_m, 12.5) for d_m, y_m in ground_pts]
        H_gp = calib_mod.solve_homography(gp_img_pts, ground_pts)["H"]
        cam_gp_jit = sim_render.CameraModel.from_homography_matrix(
            H_gp, width=640, height=480, pitch_jitter_deg=1.5
        )
        for d_m, y_m in ((0.40, 0.15), (0.80, -0.10)):
            u_true, v_true = _gp_pinhole_uv(d_m, y_m, 14.0)
            u_hj, v_hj = cam_gp_jit.ground_to_pixel_m(d_m, y_m)
            self.assertAlmostEqual(u_hj, u_true, delta=0.05)
            self.assertAlmostEqual(v_hj, v_true, delta=0.05)

        cam_h_jit = sim_render.CameraModel.from_homography_matrix(
            H_i2g, width=640, height=480, pitch_jitter_deg=1.5
        )
        for d_m, y_m in ((0.40, 0.15), (0.80, -0.10)):
            _u_pj, v_pj = cam_jit_pos.ground_to_pixel_m(d_m, y_m)
            _u_hj, v_hj = cam_h_jit.ground_to_pixel_m(d_m, y_m)
            self.assertAlmostEqual(v_hj, v_pj, delta=0.05)

        # TrackRenderer integration with homography camera and pitch jitter
        track_json = REPO_ROOT / "tools" / "sim" / "tracks" / "fork_s.json"
        r_pin = sim_render.TrackRenderer(str(track_json), cam=cam_default)
        r_hom = sim_render.TrackRenderer(str(track_json), cam=cam_h_i2g)
        r_jit = sim_render.TrackRenderer(str(track_json), pitch_jitter_deg=2.0)
        x0, y0 = r_pin.meta["centerline_mm"][0]
        x1, y1 = r_pin.meta["centerline_mm"][2]
        yaw = math.atan2(y1 - y0, x1 - x0)
        img_pin = r_pin.render(x0, y0, yaw)
        img_hom = r_hom.render(x0, y0, yaw)
        img_jit = r_jit.render(x0, y0, yaw)
        self.assertEqual(img_hom.shape, (480, 640, 3))
        self.assertLess(float(np.mean(np.abs(img_pin.astype(np.float32) - img_hom.astype(np.float32)))), 1.0)
        self.assertGreater(float(np.mean(np.abs(img_pin.astype(np.float32) - img_jit.astype(np.float32)))), 2.0)

        # Reject invalid / singular homographies cleanly
        with self.assertRaises(ValueError):
            sim_render.CameraModel.from_homography_matrix(np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            sim_render.CameraModel.from_homography_matrix([1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            sim_render.CameraModel.from_homography_matrix(H_i2g, direction="bad_dir")


class TestPanelWifi(unittest.TestCase):
    def test_ssid_and_password_validation(self):
        self.assertEqual(panel_server._wifi_clean_ssid("  Home-5G  "), "Home-5G")
        self.assertIsNone(panel_server._wifi_clean_ssid(""))
        self.assertIsNone(panel_server._wifi_clean_ssid("-evil"))
        self.assertIsNone(panel_server._wifi_clean_ssid("A" * 33))
        self.assertIsNone(panel_server._wifi_clean_ssid("bad\nname"))
        self.assertEqual(panel_server._wifi_clean_password(""), "")
        self.assertEqual(panel_server._wifi_clean_password("p@ss w0rd"), "p@ss w0rd")
        self.assertIsNone(panel_server._wifi_clean_password("x" * 64))
        self.assertIsNone(panel_server._wifi_clean_password("bad\npwd"))

    def test_parse_wifi_scan_dedupes_sorts_and_keeps_colon_in_ssid(self):
        raw = "\n".join([
            " :Home:55:WPA1 WPA2",
            "*:Home:100:WPA1 WPA2",
            " :Open Guest:80:",
            " :With:Colon:70:WPA2",
            "badline",
        ])
        nets = panel_server.parse_wifi_scan(raw, saved={"Home"})
        self.assertEqual([n["ssid"] for n in nets], ["Home", "Open Guest", "With:Colon"])
        self.assertEqual(nets[0]["signal"], 100)
        self.assertTrue(nets[0]["in_use"])
        self.assertTrue(nets[0]["saved"])
        self.assertTrue(nets[1]["open"])
        self.assertEqual(nets[2]["ssid"], "With:Colon")

    def test_wifi_request_rejects_bad_input_without_spawning(self):
        from unittest import mock
        with mock.patch.object(panel_server.threading, "Thread") as spawn:
            for args in ((None, None), ("-bad", "pw"), ("A" * 33, "pw")):
                ok, _msg, _pending = panel_server.wifi_request("connect", *args)
                self.assertFalse(ok)
            ok, _msg, _pending = panel_server.wifi_request("bogus")
            self.assertFalse(ok)
            spawn.assert_not_called()

    def test_wifi_routes(self):
        import io
        from unittest import mock

        def invoke(method, path, payload=None):
            body = json.dumps(payload).encode("utf-8") if payload is not None else b""
            buf = io.BytesIO()
            h = panel_server.Handler.__new__(panel_server.Handler)
            h.path = path
            h.headers = {"Content-Length": str(len(body))}
            h.rfile = io.BytesIO(body)
            h.wfile = buf
            h.requestline = f"{method} {path} HTTP/1.1"
            h.request_version = "HTTP/1.1"
            h.client_address = ("127.0.0.1", 12345)
            cap = {"status": 0}
            h.send_response = lambda code, msg=None: cap.__setitem__("status", code)
            h.send_header = lambda k, v: None
            h.end_headers = lambda: None
            (h.do_GET if method == "GET" else h.do_POST)()
            return cap["status"], json.loads(buf.getvalue().decode("utf-8"))

        fake_status = {
            "ok": True, "iface": "wlan0", "connected": True, "ssid": "Home",
            "ip": "192.168.1.7", "saved": ["Home"], "pending": None, "last_result": None,
        }
        with mock.patch.object(panel_server, "wifi_status", return_value=fake_status), \
                mock.patch.object(panel_server, "wifi_scan", return_value=[{"ssid": "Home"}]), \
                mock.patch.object(
                    panel_server, "wifi_request",
                    side_effect=lambda a, s="", p="": (True, "ok", {"action": a, "ssid": s}),
                ):
            code, body = invoke("GET", "/api/wifi/status")
            self.assertEqual(code, 200)
            self.assertEqual(body["ssid"], "Home")
            code, body = invoke("GET", "/api/wifi/scan?force=1")
            self.assertEqual(code, 200)
            self.assertEqual(body["networks"][0]["ssid"], "Home")
            code, body = invoke("POST", "/api/wifi/connect", {"ssid": "Home", "password": "secret"})
            self.assertEqual(code, 200)
            self.assertTrue(body["ok"])
            code, body = invoke("POST", "/api/wifi/disconnect")
            self.assertEqual(code, 200)
            self.assertTrue(body["ok"])

    def test_scan_triggers_iw_before_reading_nmcli_cache(self):
        from unittest import mock
        old_cache, old_ts = panel_server._wifi_scan_cache, panel_server._wifi_scan_ts
        panel_server._wifi_scan_cache, panel_server._wifi_scan_ts = [], 0.0
        calls = []

        def fake_cmd(argv, timeout):
            calls.append(list(argv))
            if "iw" in argv:
                return 0, "", ""
            if argv and argv[0] == "nmcli":
                return 0, "*:Home:80:WPA2\n :Guest:60:\n", ""
            return 1, "", "unexpected"

        try:
            with mock.patch.object(panel_server, "_cmd_run", side_effect=fake_cmd), \
                    mock.patch.object(panel_server, "_wifi_saved_ssids", return_value=[]):
                nets = panel_server.wifi_scan(force=True)
        finally:
            panel_server._wifi_scan_cache, panel_server._wifi_scan_ts = old_cache, old_ts

        self.assertEqual([n["ssid"] for n in nets], ["Home", "Guest"])
        iw_call = ["sudo", "-n", "iw", "dev", "wlan0", "scan"]
        self.assertIn(iw_call, calls)
        nmcli_idx = next(i for i, c in enumerate(calls) if c and c[0] == "nmcli")
        self.assertLess(calls.index(iw_call), nmcli_idx)
        nmcli_call = calls[nmcli_idx]
        self.assertEqual(nmcli_call[nmcli_call.index("--rescan") + 1], "no")

    def test_ui_hooks(self):
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        for hook in (
            'data-view="wifi"', 'id="view-wifi"', 'id="btnWifiScan"',
            'id="btnWifiConnect"', 'id="btnWifiDisconnect"',
            "/api/wifi/status", "/api/wifi/scan", "/api/wifi/connect", "/api/wifi/disconnect",
        ):
            self.assertIn(hook, html, f"Missing WiFi UI hook: {hook}")


class TestPanelStartToggleState(unittest.TestCase):
    def test_apply_local_start_state_syncs_immediately_and_guards_reentry(self):
        import tempfile
        node = panel_server.PanelNode.__new__(panel_server.PanelNode)
        node._last_started = False
        node._last_start_rx_ts = 0.0
        orig_state_dir = panel_server.STATE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            panel_server.STATE_DIR = tmp
            try:
                with panel_server.SH.lock:
                    panel_server.SH.started = False
                    panel_server.SH.start_cmd = False
                    panel_server.SH.locked = False
                    panel_server.SH.round = 1
                    panel_server.SH.timer_start = None
                node.apply_local_start_state(True)
                with panel_server.SH.lock:
                    self.assertTrue(panel_server.SH.started)
                    self.assertTrue(panel_server.SH.start_cmd)
                    self.assertTrue(panel_server.SH.locked)
                    self.assertEqual(panel_server.SH.round, 2)
                    self.assertIsNotNone(panel_server.SH.timer_start)
                self.assertTrue(node._last_started)

                # 模拟 ROS 回环重复到达：_last_started 已同步，旧逻辑会短路不重复加轮次
                with panel_server.SH.lock:
                    snapped_round = panel_server.SH.round
                node.apply_local_start_state(True)
                with panel_server.SH.lock:
                    self.assertEqual(panel_server.SH.round, snapped_round)

                node.apply_local_start_state(False)
                with panel_server.SH.lock:
                    self.assertFalse(panel_server.SH.started)
                    self.assertFalse(panel_server.SH.start_cmd)
                    self.assertFalse(panel_server.SH.locked)
            finally:
                panel_server.STATE_DIR = orig_state_dir

    def test_stale_start_echo_does_not_revert_button_state(self):
        class _Msg:
            def __init__(self, data):
                self.data = data

        import tempfile
        node = panel_server.PanelNode.__new__(panel_server.PanelNode)
        node._last_started = False
        node._last_start_rx_ts = 0.0
        node._local_start_guard_until = 0.0
        orig_state_dir = panel_server.STATE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            panel_server.STATE_DIR = tmp
            try:
                with panel_server.SH.lock:
                    panel_server.SH.started = False
                    panel_server.SH.start_cmd = False
                    panel_server.SH.locked = False
                    panel_server.SH.round = 1
                    panel_server.SH.timer_start = None

                # 面板点发车：本地状态立刻变成 true（按钮应变停止）
                node.apply_local_start_state(True)
                with panel_server.SH.lock:
                    self.assertTrue(panel_server.SH.started)
                    self.assertTrue(panel_server.SH.start_cmd)

                # start_toggle 的 10Hz timer 还有一条切换前的 false 在途：
                # 保护窗口内必须丢弃，否则会把按钮打回「发车」
                node._on_start(_Msg(False))
                with panel_server.SH.lock:
                    self.assertTrue(panel_server.SH.started)
                    self.assertTrue(panel_server.SH.start_cmd)

                # 新值 true 的回环正常接受
                node._on_start(_Msg(True))
                with panel_server.SH.lock:
                    self.assertTrue(panel_server.SH.started)
                    self.assertEqual(panel_server.SH.round, 2)

                # 保护窗口过期后，真实的停车回环才生效
                node._local_start_guard_until = 0.0
                node._on_start(_Msg(False))
                with panel_server.SH.lock:
                    self.assertFalse(panel_server.SH.started)
                    self.assertFalse(panel_server.SH.start_cmd)
            finally:
                panel_server.STATE_DIR = orig_state_dir

    def test_ui_map_pill_tracks_running_map(self):
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        self.assertIn("const activeMap = runningMap ||", html)
        self.assertIn("if(rf && !restarting) runningMap = rf", html)
        self.assertIn("runningMap = targetMap;", html)

    def test_restart_state_clears_on_ready(self):
        import tempfile
        old_dir, old_state = panel_server.LOGROOT, panel_server.STATE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            rd = Path(tmp) / 'logs' / 'run_x'
            rd.mkdir(parents=True)
            (Path(tmp) / 'state').mkdir()
            (rd / 'follow.log').write_text(
                '[DEC] proc start name=follow pid=1\n'
                '[DEC] param effective #bev bev_planner_mode=bev_dwa\n',
                encoding='utf-8',
            )
            (Path(tmp) / 'state' / 'status.json').write_text(
                json.dumps({'run_id': 'run_x', 'params_file': 'finals_fork'}),
                encoding='utf-8',
            )
            panel_server.LOGROOT = str(Path(tmp) / 'logs')
            panel_server.STATE_DIR = str(Path(tmp) / 'state')
            try:
                with panel_server.SH.lock:
                    panel_server.SH.restart = {
                        'name': 'follow', 't0': time.time() - 5.0, 'off': 0,
                    }
                rs = panel_server.restart_state()
                self.assertEqual(rs['state'], 'ready')
                with panel_server.SH.lock:
                    self.assertIsNone(panel_server.SH.restart)
            finally:
                panel_server.LOGROOT, panel_server.STATE_DIR = old_dir, old_state

    def test_ui_poll_status_keeps_state_updates_before_renders(self):
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        self.assertIn("const evPool = (d.milestones && d.milestones.length)", html)
        self.assertLess(
            html.index("syncTopActionButtons(d);\n    handleRestart(d.restart);"),
            html.index("renderMilestoneStrip(d, evPool);"),
        )
        self.assertIn("if(!rs){", html)


class TestPanelBevWhitebox(unittest.TestCase):
    SUMMARY_KV = (
        "phase=RB1_APPROACH br=-1 k=+0.38 L=0.72 score=+2.14 "
        "cost=[sa=+3.02,so=-0.41,hd=+0.18,br=+0.09,di=+0.90,cl=+0.02,sm=-0.01] "
        "goal=+90d rel=+12d cap=0.62 arc=29/18 clr=[w=+0.05,o=+0.08] "
        "dig=L7(3)R0(0) flg=9"
    )

    def test_parse_bev_kv_full_summary(self):
        p = panel_server.parse_bev_kv(self.SUMMARY_KV)
        self.assertEqual(p['phase'], 'RB1_APPROACH')
        self.assertEqual(p['branch'], -1)
        self.assertAlmostEqual(p['kappa'], 0.38)
        self.assertAlmostEqual(p['safe_len_m'], 0.72)
        self.assertEqual(p['arc_total'], 29)
        self.assertEqual(p['arc_feasible'], 18)
        self.assertAlmostEqual(p['goal_yaw_deg'], 90.0)
        self.assertAlmostEqual(p['rel_yaw_deg'], 12.0)
        self.assertAlmostEqual(p['wall_clr_m'], 0.05)
        self.assertAlmostEqual(p['obs_clr_m'], 0.08)
        self.assertEqual(p['digits'], {'left': 7, 'left_votes': 3,
                                       'right': 0, 'right_votes': 0})
        self.assertEqual(p['cost']['sa'], 3.02)
        self.assertEqual(p['cost']['sm'], -0.01)
        self.assertTrue(p['flags']['feasible'])
        self.assertTrue(p['flags']['no_entry'])
        self.assertFalse(p['flags']['escape'])

    def test_parse_bev_kv_corridor_curve_arc_summary(self):
        kv = (
            "phase=fork_S_curve br=0 k=-1.45 kr=-1.60 ey=-0.042 ld=0.34 L=0.68 score=-1.45 "
            "cost=[kr=-1.60,pp=-1.05,lt=-0.15,ff=-0.25,dg=+0.00,ey=-0.04,dk=-0.12] "
            "goal=+180d rel=+140d cap=0.40 arc=41/38 clr=[w=+0.06,o=+0.90] "
            "dig=L0(0)R0(0) flg=1"
        )
        p = panel_server.parse_bev_kv(kv)
        self.assertEqual(p['phase'], 'fork_S_curve')
        self.assertEqual(p['branch'], 0)
        self.assertAlmostEqual(p['kappa'], -1.45)
        self.assertAlmostEqual(p['road_kappa'], -1.60)
        self.assertAlmostEqual(p['lat_err_m'], -0.042)
        self.assertAlmostEqual(p['lookahead_m'], 0.34)
        self.assertEqual(p['arc_total'], 41)
        self.assertEqual(p['arc_feasible'], 38)
        self.assertAlmostEqual(p['cost']['kr'], -1.60)
        self.assertAlmostEqual(p['cost']['pp'], -1.05)
        self.assertAlmostEqual(p['cost']['ff'], -0.25)
        self.assertTrue(p['flags']['feasible'])

    def test_parse_bev_kv_two_stage_k2_age_and_ctrl_refresh(self):
        summary_kv = (
            "phase=fork_S_curve br=0 k1=-0.60 k2=-1.80 kr=-1.60 L=0.68 score=-1.45 "
            "cost=[sa=+3.02,so=-0.41,hd=+0.18,br=+0.09,di=+0.90,cl=+0.02,sm=-0.01] "
            "goal=+180d rel=+140d cap=0.42 arc=41/38 age=25ms clr=[w=+0.06,o=+0.90] "
            "dig=L0(0)R0(0) flg=1"
        )
        p = panel_server.parse_bev_kv(summary_kv)
        self.assertAlmostEqual(p['kappa'], -0.60)
        self.assertAlmostEqual(p['kappa2'], -1.80)
        self.assertEqual(p['yolo_age_ms'], 25)
        self.assertEqual(p['cost']['sa'], 3.02)
        self.assertEqual(p['arc_total'], 41)
        self.assertEqual(p['arc_feasible'], 38)

        # 高频 ctrl 行必须在 1Hz summary 之后继续刷新 k2 / age / speed / clr
        ctrl_kv = (
            "mode=bev_cruise phase=fork_S_curve branch=0 k1=-0.75 k2=-2.10 v=0.48 cap=0.45 "
            "clr=[w=+0.03,o=+0.12] age=42ms"
        )
        orig_logroot, orig_state_dir = panel_server.LOGROOT, panel_server.STATE_DIR
        with tempfile.TemporaryDirectory() as tmp:
            run_id = 'test_bev_k2_age'
            log_dir = Path(tmp) / 'logs' / run_id
            state_dir = Path(tmp) / 'state'
            log_dir.mkdir(parents=True)
            state_dir.mkdir(parents=True)
            (state_dir / 'status.json').write_text(
                json.dumps({'run_id': run_id}), encoding='utf-8'
            )
            (log_dir / 'events.csv').write_text(
                "ts,t,src,area,event,kv\n"
                f"100.1,1.0,follow,bev,summary,{summary_kv}\n"
                f"100.2,1.2,follow,ctrl,log,{ctrl_kv}\n",
                encoding='utf-8',
            )
            panel_server.LOGROOT = str(Path(tmp) / 'logs')
            panel_server.STATE_DIR = str(state_dir)
            try:
                bev = panel_server.read_diagnostics()['bev']
                self.assertAlmostEqual(bev['kappa2'], -2.10)
                self.assertEqual(bev['yolo_age_ms'], 42)
                self.assertAlmostEqual(bev['speed_mps'], 0.48)
                self.assertAlmostEqual(bev['wall_clr_m'], 0.03)
                # cost 仍来自 1Hz summary，不被 ctrl 行覆盖
                self.assertAlmostEqual(bev['cost']['sa'], 3.02)
            finally:
                panel_server.LOGROOT = orig_logroot
                panel_server.STATE_DIR = orig_state_dir

    def test_ctrl_kv_does_not_corrupt_branch_from_cost(self):
        p = panel_server.parse_bev_kv(
            'mode=bev_cruise phase=FORK_RIGHT_STEM branch=1 k=+0.20 L=0.40 '
            'v=0.42 yaw=+0.10 w_bev=0.43 s=3.20 clr=[w=+0.09,o=+0.12] obs=0'
        )
        self.assertEqual(p['branch'], 1)
        self.assertEqual(p['phase'], 'FORK_RIGHT_STEM')
        self.assertAlmostEqual(p['speed_mps'], 0.42)

    def test_preflight_and_empty_state(self):
        pf = panel_server.parse_bev_preflight(
            'ok=1 width=0.43 center=0.01 angle=0.5 gyro_bias=0.002 warn=none'
        )
        self.assertTrue(pf['checked'])
        self.assertAlmostEqual(pf['lane_width_m'], 0.43)
        self.assertAlmostEqual(pf['gyro_bias_rps'], 0.002)
        st = panel_server.empty_bev_state()
        self.assertFalse(st['available'])
        self.assertFalse(st['flags']['escape'])

    def test_status_api_exposes_bev(self):
        import io
        buf = io.BytesIO()
        h = panel_server.Handler.__new__(panel_server.Handler)
        h.path = '/api/status'
        h.headers = {}
        h.wfile = buf
        h.requestline = 'GET /api/status HTTP/1.1'
        h.request_version = 'HTTP/1.1'
        h.client_address = ('127.0.0.1', 12345)
        cap = {'status': 0}
        h.send_response = lambda code, msg=None: cap.__setitem__('status', code)
        h.send_header = lambda k, v: None
        h.end_headers = lambda: None
        h.do_GET()
        self.assertEqual(cap['status'], 200)
        body = json.loads(buf.getvalue().decode('utf-8'))
        self.assertIn('bev', body)
        self.assertIn('flags', body['bev'])
        self.assertIn('cost', body['bev'])

    def test_ui_hooks_bev_and_term(self):
        html = (REPO_ROOT / "tools" / "panel" / "index.html").read_text(encoding="utf-8")
        for hook in (
            'id="bevHud"', 'id="bevHudPhase"',
            'id="bevHudFlags"', 'id="bevCostBars"', 'id="btnLogFollowHud"',
            'id="btnRestartCam"',
            'data-lvl="bev"', 'data-tier="bev_core"',
            "applyViewLoadPolicy", "area=bev", "setStreamActive",
        ):
            self.assertIn(hook, html, f"Missing BEV/term UI hook: {hook}")
        self.assertNotIn('data-tier="legacy_core"', html)
        self.assertNotIn('id="estop"', html)

    def test_save_params_with_sections_and_multi_restart_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / "tools" / "config" / "finals_fork.yaml", cfg_dir / "finals_fork.yaml")
            orig_cfg_dir = panel_server.CONFIG_DIR
            panel_server.CONFIG_DIR = str(cfg_dir)
            try:
                ok, msg, secs = panel_server.save_params_with_sections(
                    "finals_fork",
                    {"camera_publisher_node": {"ae_awb_mode": "lock_on_start"}},
                )
                self.assertTrue(ok, msg)
                self.assertEqual(secs, ["camera_publisher_node"])

                ok2, msg2, secs2 = panel_server.save_params_with_sections(
                    "finals_fork",
                    {
                        "camera_publisher_node": {"ae_awb_mode": "auto"},
                        "line_follower_node": {"target_speed": 0.45},
                    },
                )
                self.assertTrue(ok2, msg2)
                self.assertEqual(set(secs2), {"camera_publisher_node", "line_follower_node"})
            finally:
                panel_server.CONFIG_DIR = orig_cfg_dir


if __name__ == "__main__":
    unittest.main(verbosity=2)
