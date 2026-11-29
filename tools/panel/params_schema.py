#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
面板参数表单的 schema：按“正交层级 (tier)”组织，聚焦 BEV 2D 两段式状态栅格算法。

两大层级（前端渲染为 2 个独立标签页，全部参数 100% 真实生效）：
    1. bev_core     — ★ 实车核心调参（日常只看这一页：两段曲率/净空与居中/黄线停稳/数字/硬件）
    2. calibration  — ⚙ 视觉与底层标定（视觉分割、黄线执行层、看门狗，标完即冻结）

类型约定：
    float | int | bool | enum
    - 数值/布尔项：(key, label, type, min, max, step, help)
    - 枚举下拉项：(key, label, "enum", options_list, None, None, help)

支持地图：
    finals_fork / finals_roundabout
"""

TIERS = [
    {
        "id": "bev_core",
        "label": "★ 实车核心调参",
        "subtitle": "两段式阿克曼状态栅格 + 盲区滚动局部地图：日常赛道只看这一页，所有旋钮真实生效",
    },
    {
        "id": "calibration",
        "label": "⚙ 视觉与底层标定",
        "subtitle": "视觉标定、反拖执行层与看门狗（标完即冻结）",
    },
]


SCHEMA = [
    # =====================================================================
    # TIER 1: ★ 实车核心调参（全部参数对当前两段式状态栅格 100% 生效）
    # =====================================================================
    {
        "tier": "bev_core",
        "section": "line_follower_node",
        "group": "① 速度与两段式过弯核心（最常调）",
        "desc": "唯一过弯快慢总旋钮是 bev_max_lat_accel_mps2；延迟 τ 与两段前滚视距决定入弯提前量",
        "default_open": True,
        "items": [
            ("target_speed", "巡航速度 (m/s)", "float", 0.10, 1.00, 0.01,
             "映射到 BEV 基准巡航速；弯道降速由向心加速度与两段曲率自动提前计算"),
            ("bev_max_lat_accel_mps2", "弯道向心加速度上限 (m/s²)", "float", 0.10, 1.50, 0.01,
             "★ 唯一过弯快慢总旋钮：v≤√(a/max(|κ1|,0.95|κ2|,0.85|κ_road|))；Run 1 起步 0.26，往上调线性提速"),
            ("max_yaw_rate", "最大偏航角速度 (rad/s)", "float", 0.4, 3.0, 0.05,
             "环岛建议 1.8–2.0，岔路 S 建议 1.5–1.7"),
            ("bev_control_latency_s", "底盘延迟前推补偿 τ (s)", "float", 0.00, 0.30, 0.01,
             "Smith 前推补偿 STM32 Smooth_control 舵机/电机响应滞后（实车默认 0.15）"),
            ("bev_rollout_horizon_m", "两段式轨迹前滚视距 (m)", "float", 0.40, 1.20, 0.05,
             "两段式阿克曼状态栅格的前向采样长度（默认 0.85m）"),
            ("bev_imu_yaw_kp", "IMU 陀螺仪内环增益", "float", 0.00, 1.20, 0.05,
             "补偿大角转向衰减与机械偏航（默认 0.35；0=关内环）"),
            ("enable_clear_path_speed", "启用畅通直道物理包络提速", "bool", 0, 1, 1,
             "开：畅通直道按物理包络提速至 clear_straight_speed，遇弯/障立即受安全速帽回落"),
            ("clear_straight_speed", "畅通直道提速上限 (m/s)", "float", 0.35, 0.95, 0.01,
             "Run 2 冲刺建议 0.78；与 bev_max_lat_accel_mps2 联动决定直道/弯道速度差"),
        ],
    },
    {
        "tier": "bev_core",
        "section": "line_follower_node",
        "group": "② 安全净空、居中偏好与盲区记忆（全物理实时生效）",
        "desc": "硬碰撞底线锁在精确物理车宽，此处留白均为软偏好（窄缝自动让步，绝不锁死无解）",
        "default_open": True,
        "items": [
            ("border_margin_m", "蓝边软留白偏好 (m)", "float", 0.00, 0.08, 0.005,
             "软留白偏好（窄缝自动让步，绝不锁死无解）；急弯贴内弯可上调到 0.025~0.035（默认 0.020）"),
            ("cone_margin_m", "红锥软留白偏好 (m)", "float", 0.00, 0.10, 0.005,
             "绕开 +10s 红锥的软留白偏好（窄缝自动让步，绝不锁死无解；默认 0.025m）"),
            ("no_entry_margin_m", "禁行区软留白偏好 (m)", "float", 0.00, 0.12, 0.005,
             "最高优先级绕开 +30s 红禁行区的软留白偏好（窄缝优先退让，绝不锁死无解；默认 0.035m）"),
            ("bev_centerline_bias", "弯道/通道居中偏好", "float", 0.00, 1.50, 0.05,
             "有界中线引导强度：越大越居中稳健（Run 1 推荐 0.60），越小越允许贴内弯提速（Run 2 可降到 0.25–0.35）；绝不导致窄缝无解"),
            ("obstacle_speed_mps", "红锥绕行限速 (m/s)", "float", 0.08, 0.60, 0.01,
             "BEV 栅格内出现红锥时的独立速度上限（默认 0.26）"),
            ("no_entry_speed_mps", "禁行区绕行限速 (m/s)", "float", 0.08, 0.50, 0.01,
             "绕行 +30s 红禁行区时的独立速度上限（宁慢勿碰，默认 0.22）"),
            ("bev_memory_ttl_sec", "车侧/后轮盲区地图记忆 TTL (s)", "float", 0.30, 3.00, 0.05,
             "在相机两侧与车尾盲区保留蓝墙与红障局部记忆，实时白道立即覆盖旧记忆（默认 1.50s）"),
            ("forward_memory_ttl_sec", "前向非盲区记忆 TTL (s)", "float", 0.20, 1.50, 0.05,
             "Task6：前向 d>0.30m 栅格缩短记忆，消除最近邻旋转造成的视锥边缘锯齿（默认 0.40s）"),
        ],
    },
    {
        "tier": "bev_core",
        "section": "line_follower_node",
        "group": "③ 黄线精准停稳与抗阴影检测",
        "desc": "已启用色度差抗阴影门控(R-B/G-B)，低 V 阈值也能在车体阴影下稳检黄线",
        "default_open": True,
        "items": [
            ("yellow_bumper_margin_m", "车头留白距离 (m)", "float", 0.02, 0.25, 0.01,
             "★ 唯一调停车前后位置的参数！怕车头压黄线(+15s)就调大，停太远就调小（默认 0.10m）"),
            ("yellow_pre_brake_dist_m", "黄线提前减速距离 (m)", "float", 0.25, 1.50, 0.05,
             "车头距黄线小于该距离先平滑降到爬行速，杜绝高速冲线（默认 0.85m）"),
            ("yellow_creep_speed_mps", "接近黄线爬行速 (m/s)", "float", 0.08, 0.45, 0.01,
             "进入预减速区后的平稳进线速度（默认 0.18m/s）"),
            ("yellow_stop_min_time", "最短停稳时长 (s)", "float", 0.20, 2.00, 0.05,
             "停稳后保持的最短时间；不得低于 0.30s（默认 0.55s）"),
            ("yellow_s_min", "黄线饱和度下限 S_min (0-255)", "int", 20, 180, 2,
             "反光/暗光泛白时可再调低（抗阴影默认 52）"),
            ("yellow_v_min", "黄线亮度下限 V_min (0-255)", "int", 25, 180, 2,
             "车体阴影下黄胶带 V≈55~75，靠色度门控防灰影误判（抗阴影默认 48）"),
        ],
    },
    {
        "tier": "bev_core",
        "section": "line_follower_node",
        "group": "④ 岔路与直道数字策略（拓扑罗盘选边）",
        "desc": "新增暴露 YOLO 新鲜度窗口；岔路按 5·数字 − 外道罚时自动选边，直道数字硬钳位在安全走廊内",
        "default_open": True,
        "items": [
            ("detection_timeout_sec", "YOLO 检测新鲜度窗口 (s)", "float", 0.05, 1.00, 0.01,
             "★ 真实采集时间戳 + QoS(1) 零排队后，age 超过该窗口的框直接丢弃（默认 0.22s）；现场先看 HUD 的 age"),
            ("fork_outer_branch", "外道分支 (-1左/0无/1右)", "int", -1, 1, 1,
             "岔路罚时施加在哪一侧；岔路 S 默认 -1，环岛默认 0"),
            ("fork_outer_time_penalty_s", "外道罚时 (s)", "float", 0.0, 10.0, 0.1,
             "外道分支的期望时间惩罚，直接影响选边净收益"),
            ("fork_min_votes", "岔路投票最小票数", "int", 1, 8, 1,
             "黄线停稳时票权×2；错过黄线时进入宽口也会按已有票数自动切入（默认 2）"),
            ("digit_min_conf", "YOLO 数字置信度门槛", "float", 0.20, 0.95, 0.05,
             "移动帧有效数字置信度多在 0.35~0.55（推荐 0.35；保底稳赛可拉高至 0.85）"),
            ("digit_approach_speed_mps", "数字圆片接近限速 (m/s)", "float", 0.10, 0.44, 0.02,
             "Task7：直道圆片处于 d∈[0.22,0.60]m 黄金窗口时平滑限速留出识别/变道时间（默认 0.20）"),
            ("allow_dual_digit_cover", "允许直道双数字同压", "bool", 0, 1, 1,
             "关=偏向大数字并避开同行小数字（防 19.1cm 车身同时压两个）"),
            ("max_digit_lateral_shift_m", "直道吃数字最大横移 (m)", "float", 0.00, 0.20, 0.01,
             "直道为吃数字允许偏离中线的最大距离（硬钳位在安全走廊内；0=关闭）"),
        ],
    },
    {
        "tier": "bev_core",
        "section": "line_follower_node",
        "group": "⑤ 终点、脱困与实车硬件常量（标完即冻结）",
        "desc": "实测阿克曼物理尺寸、非对称满舵曲率、加速度包络与终点/卡死脱困阈值；标定后请勿再动",
        "default_open": False,
        "items": [
            ("finish_min_cum_yaw_rad", "终点最小累计偏航 (rad)", "float", 0.5, 6.0, 0.1,
             "视觉死胡同 + 累计偏航 ≥ 此值才判终点（不依赖黄线次数，默认 2.2）"),
            ("finish_force_dist_m", "终点强判兜底里程 (m)", "float", 6.0, 18.0, 0.1,
             "累计弧长超过此值遇黄线无条件判终点"),
            ("enable_anti_stall_escape", "启用物理卡死倒车脱困", "bool", 0, 1, 1,
             "有速度命令但 odom 近零超 1.5s 时倒车反打，最多 2 次"),
            ("bev_wheelbase_m", "阿克曼轴距 (m)", "float", 0.08, 0.30, 0.002,
             "前后轴距 L（Wheeltec 实测 0.1395m，非换底盘勿改）"),
            ("bev_kappa_max_left", "左转最大曲率 (1/m)", "float", 1.0, 4.0, 0.05,
             "实车满舵左转实测曲率上限（+18.0° → 2.38）"),
            ("bev_kappa_max_right", "右转最大曲率 (1/m)", "float", 1.0, 4.0, 0.05,
             "实车满舵右转实测曲率上限（-21.4° → 2.80，非对称）"),
            ("bev_steer_launch_v_floor", "起步转向虚拟速度下限 (m/s)", "float", 0.05, 0.40, 0.01,
             "低速时保持有效舵角输出的虚拟速度下限（默认 0.16）"),
            ("car_width_m", "车体宽度 (m)", "float", 0.10, 0.30, 0.005,
             "安全走廊内缩基准半宽 r=宽/2（实测 0.191m）"),
            ("car_length_m", "车体长度 (m)", "float", 0.15, 0.45, 0.005,
             "三圆盘防撞校验与绕障后轮保持基准（实测 0.280m）"),
            ("rear_axle_to_bumper_m", "后轴到前防撞条 (m)", "float", 0.05, 0.40, 0.01,
             "BEV 记忆绕后轴旋转的几何基准（实测 0.18m）"),
            ("max_accel_mps2", "最大平滑加速度 (m/s²)", "float", 0.3, 2.5, 0.05,
             "BEV 速度包络加速度斜率上限"),
            ("max_decel_mps2", "最大平滑减速度 (m/s²)", "float", 0.8, 4.0, 0.1,
             "BEV 速度包络减速度斜率上限"),
            ("max_speed", "全局速度硬上限 (m/s)", "float", 0.1, 1.5, 0.05,
             "必须 ≥ 巡航速度（默认 0.80–0.85）"),
            ("min_speed", "全局速度硬下限 (m/s)", "float", 0.0, 0.5, 0.01,
             "通常保持 0.0"),
        ],
    },

    # =====================================================================
    # TIER 2: ⚙ 视觉与底层标定（模式开关、B1/B3 标定、B10 红障、看门狗）
    # =====================================================================
    {
        "tier": "calibration",
        "section": "line_follower_node",
        "group": "模式总开关与 B10 白道 CV 红障参数",
        "default_open": True,
        "items": [
            ("enable_brake_adaptation", "启用黄线 1 参摩擦自适应 (EMA)", "bool", 0, 1, 1,
             "仅在黄线真正停稳后反算减速度微调摩擦系数（严钳位 [0.65, 1.25]）"),
            ("brake_min_cmd_mps", "黄线反拖死区下限 (m/s)", "float", 0.00, 0.40, 0.02,
             "越过 Wheeltec 电机 ~0.09 m/s 静摩擦死区，杜绝黄线刹车 timeout 滑行（默认 0.20）"),
            ("lane_seg_mode", "车道视觉分割模式", "enum",
             ["relative_border", "hybrid", "legacy_hsv"], None, None,
             "relative_border 抗光照/泛黄/眩光（零手动标定）；hybrid 结合宽松 HSV；legacy_hsv 极端应急"),
            ("yellow_detect_mode", "黄线检测模式", "enum",
             ["geometric_cv", "yolo_cv_hybrid"], None, None,
             "geometric_cv 横向几何+底边精准测距；11类 YOLO 就绪后可切 yolo_cv_hybrid"),
            ("enable_semantic_hole_fill", "启用语义回填(防数字挖洞)", "bool", 0, 1, 1,
             "把检测到的彩色/涂鸦数字区域回填白色，防止赛道二值图断裂"),
            ("use_homography", "启用 4 点 IPM 单应矩阵", "bool", 0, 1, 1,
             "true 使用 calibrate_homography.py 标定的矩阵；false 用针孔模型回退"),
            ("yellow_require_odom_still", "黄线严格要求里程计停稳", "bool", 0, 1, 1,
             "决赛推荐 true：未停稳前不提前放行，杜绝 +15s 未停稳罚时"),
            ("lost_line_safe_mode", "丢线安全减速模式", "bool", 0, 1, 1,
             "决赛推荐 true：丢线迅速减速并短时停机，防冲出赛道触发 +15s/s"),
            ("enable_cv_red_fallback", "启用白道 CV 红障兜底 (YOLO||CV)", "bool", 0, 1, 1,
             "开：YOLO 或白道内 CV 任一检到红障即避让（8类 YOLO 期必开，11类后仍作补漏）"),
            ("red_h_low_1", "B10 红色段1 H 下限", "int", 0, 30, 1, "CV 红障兜底默认 0"),
            ("red_h_high_1", "B10 红色段1 H 上限", "int", 0, 30, 1, "CV 红障兜底默认 10"),
            ("red_h_low_2", "B10 红色段2 H 下限", "int", 140, 180, 1, "CV 红障兜底默认 160"),
            ("red_h_high_2", "B10 红色段2 H 上限", "int", 140, 180, 1, "CV 红障兜底默认 180"),
            ("red_s_min", "B10 红色 S 下限 (0-255)", "int", 0, 255, 1, "反光发白可调低至 70"),
            ("red_v_min", "B10 红色 V 下限 (0-255)", "int", 0, 255, 1, "暗场可调低至 50"),
            ("red_cone_area_ratio_threshold", "B10 红障最小面积占比", "float", 0.0, 0.01, 0.0001,
             "单个红色轮廓占白道 ROI 面积比例门槛（默认 0.0006）"),
        ],
    },
    {
        "tier": "calibration",
        "section": "line_follower_node",
        "group": "底盘与刹车标定（实测一次即冻结）",
        "desc": "由 speed_step.py / brake_probe.py 一次测准，标定后冻结",
        "default_open": False,
        "items": [
            ("odom_scale_factor", "里程计卷尺标定比例", "float", 0.70, 1.30, 0.005,
             "实测卷尺距离 / 里程计读数；修正终点门控与障碍记忆漂移"),
            ("yellow_brake_decel_mps2", "实测刹车减速度 (m/s²)", "float", 0.3, 5.0, 0.1,
             "用于物理公式 v²/(2a) 计算刹车触发距离；由 brake_probe.py 测得"),
            ("yellow_final_ramp_dist_m", "Tier 1 黄线近线斜坡减速距离 (m)", "float", 0.10, 0.80, 0.05,
             "距黄线小于该距离后线性柔降接近速度帽，压低停点误差至 0.5cm 级（默认 0.35m）"),
            ("yellow_final_creep_speed_mps", "Tier 1 黄线末段爬行速 (m/s)", "float", 0.08, 0.35, 0.01,
             "近线斜坡末段的最低接近速度帽（默认 0.18 m/s）"),
            ("voltage_decel_slope", "Tier 1 电压减速度前馈斜率 ((m/s²)/V)", "float", -1.0, 1.0, 0.02,
             "以 12V 为基准补偿电池电压波动对刹停减速度的影响；0.0 = 中性关闭"),
            ("yellow_control_latency_s", "视觉+控制总延迟 (s)", "float", 0.02, 0.35, 0.01,
             "补偿帧处理与串口延迟 v·τ（默认 0.10s）"),
            ("yellow_brake_speed", "反拖刹车速度 (m/s)", "float", 0.0, 1.5, 0.05,
             "触发停稳时发的负速度大小；0 = 关闭（滑停）。需先用 brake_probe.py 确认固件方向"),
            ("yellow_brake_release_speed", "反拖撤回阈值 (m/s)", "float", 0.0, 0.4, 0.01,
             "odom 速度降到该值以下立即撤回负速度，防止顶成倒车"),
            ("yellow_brake_max_time_s", "最长反拖时长 (s)", "float", 0.0, 3.0, 0.05,
             "反拖兜底超时，到点无条件撤回"),
            ("yellow_brake_period_s", "反拖点刹周期 (s)", "float", 0.0, 1.0, 0.02,
             "0 = 每帧连续发"),
            ("yellow_brake_pulse_s", "每周期反拖时长 (s)", "float", 0.0, 1.0, 0.02,
             "0 或 ≥周期 = 连续反拖"),
            ("crc_yellow_pad_y_px", "CRC 黄线框底外扩 (px)", "float", 0.0, 40.0, 0.5,
             "由 calibrate_crc.py 标定：向下外扩 v_bot 防止低估黄线距离（默认 0.0 中性）"),
        ],
    },
    {
        "tier": "calibration",
        "section": "line_follower_node",
        "group": "抗光照视觉微调（B1 / relative_border / geometric_cv）",
        "desc": "仅在换新场地出现明显白道漏检/蓝垫误检/黄线底边裁切问题时微调",
        "default_open": False,
        "items": [
            ("yellow_roi_bottom_ratio", "B1 黄线独立 ROI 底边裁切", "float", 0.0, 0.40, 0.01,
             "0.0=黄线检到画面最底行，完全解耦巡线 roi_bottom_ratio，确保近处黄线不断触"),
            ("blue_margin", "蓝垫色差抑制阈值", "int", 5, 80, 1,
             "B - max(R,G) > 该值判为蓝垫背景"),
            ("lab_blue_b_max", "Lab b 通道蓝垫上限", "int", 80, 130, 1,
             "Lab b < 该值判为蓝垫背景"),
            ("black_block_size", "局部黑边窗口(奇数)", "int", 11, 71, 2,
             "adaptiveThreshold 局部邻域大小"),
            ("black_c_offset", "局部黑边对比偏移", "float", 4.0, 35.0, 1.0,
             "↑只保留更深黑边；↓对浅灰/老化黑边更敏感"),
            ("lab_chroma_radius", "帧内白参考色度半径", "float", 8.0, 60.0, 1.0,
             "↑容忍严重偏黄老化地图；↓更严格排除彩色杂物"),
            ("morph_kernel", "形态学核大小", "int", 1, 15, 2, "去噪能力，奇数为宜"),
            ("morph_iterations", "闭运算次数", "int", 1, 5, 1, "修补白道小断裂"),
            ("yellow_min_aspect_ratio", "几何黄线最小宽高比", "float", 1.0, 10.0, 0.1,
             "排除小黄斑/黄色数字底误触发"),
            ("yellow_min_width_ratio", "几何黄线最小宽占比", "float", 0.05, 0.80, 0.02,
             "相对画面宽度，默认 0.20"),
        ],
    },
    {
        "tier": "calibration",
        "section": "line_follower_node",
        "group": "现场黄线与 legacy_hsv 应急覆盖（仅极端暖光/眩光时应急）",
        "default_open": False,
        "items": [
            ("use_yellow_filter", "启用黄线视觉检测", "bool", 0, 1, 1, ""),
            ("yellow_h_low", "黄线 H 下限 (0-180)", "int", 0, 180, 1, "现场偏暖光可微调至 14–18（默认 16）"),
            ("yellow_h_high", "黄线 H 上限 (0-180)", "int", 0, 180, 1, "默认 42"),
            ("yellow_clear_frames", "黄线消失确认帧数", "int", 1, 60, 1, "连续多少帧看不到才解除锁存"),
            ("use_white_filter", "启用 HSV 白色过滤 (legacy_hsv)", "bool", 0, 1, 1, "仅 lane_seg_mode=legacy_hsv 时生效"),
            ("white_s_max", "白色饱和度上限 (legacy_hsv)", "int", 0, 255, 1, "仅 legacy_hsv 用：越小越严格"),
            ("white_v_min", "白色亮度下限 (legacy_hsv)", "int", 0, 255, 1, "仅 legacy_hsv 用：暗场调低"),
        ],
    },
    {
        "tier": "calibration",
        "section": "line_follower_node",
        "group": "安全护栏（停稳判定 / 丢线保护 / 速度硬限幅）",
        "default_open": False,
        "items": [
            ("odom_still_threshold", "停稳速度阈值 (m/s)", "float", 0.0, 0.2, 0.005,
             "低于该速度记为静止（默认 0.02）"),
            ("odom_still_hold", "停稳保持时长 (s)", "float", 0.0, 1.0, 0.05,
             "连续静止超过该时间才算真正停稳"),
            ("odom_max_age_sec", "odom 新鲜度上限 (s)", "float", 0.05, 1.0, 0.05,
             "超过该时间未收到 odom 不得判为静止"),
            ("yellow_max_hold_sec", "停车最长等待兜底 (s)", "float", 0.5, 8.0, 0.1,
             "防止极端 odom 故障导致永久卡死"),
            ("lost_line_safe_speed", "安全模式丢线爬行速 (m/s)", "float", 0.0, 0.4, 0.01,
             "丢线后的低速搜索速度"),
            ("lost_line_safe_stop_time", "安全模式丢线停机时长 (s)", "float", 0.05, 2.0, 0.05,
             "丢线超该时长立即停稳，防冲出赛道"),
        ],
    },
    {
        "tier": "calibration",
        "section": "cmd_mux_node",
        "group": "速度仲裁与安全看门狗（cmd_mux_node 双通道）",
        "default_open": False,
        "items": [
            ("stop_timeout", "停车通道超时 (s)", "float", 0.0, 2.0, 0.05,
             "estop 需超过该时长才不被恢复"),
            ("low_timeout", "巡线通道超时 (s)", "float", 0.05, 2.0, 0.05,
             "超期无新指令看门狗主动发 0，防底盘锁存"),
            ("watchdog_rate_hz", "看门狗心跳频率 (Hz)", "float", 5.0, 50.0, 1.0,
             "定期发 /cmd_mux/heartbeat 与超期零速保护"),
        ],
    },
]


def find(section, key):
    for g in SCHEMA:
        if g["section"] != section:
            continue
        for item in g["items"]:
            if item[0] == key:
                return item
    return None
