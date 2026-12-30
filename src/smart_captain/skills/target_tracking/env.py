"""Target tracking skill environment (MPC trajectory tracking)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, interp1d

from smart_captain.simulation.compat import BASE_CONFIG, BaseEnvironment
from smart_captain.skills.base import SkillAdapter
from smart_captain.skills.target_tracking.config import MPC_CONFIG, TARGET_TRACKING_SPEC


class TargetTrackingEnv(BaseEnvironment, SkillAdapter):
    """基于参考轨迹与 MPC 预测时域的目标跟踪环境。"""

    spec = TARGET_TRACKING_SPEC

    def __init__(
        self,
        env_config: dict = BASE_CONFIG,
        auv=None,
        train_mode: bool = True,
        mpc_config: dict = MPC_CONFIG,
    ):
        """
        路径跟踪任务分为两种模式：
        1、测试模式，默认生成有界傅里叶曲线（或直线/圆环）用于测试跟踪精度
        2、执行模式，直接输入 path_steps 作为参考路径点
        """
        SkillAdapter.__init__(self, runtime_env=auv)
        BaseEnvironment.__init__(self, env_config, auv, train_mode)

        self.mpc_config = mpc_config
        self.N = mpc_config["horizon"]
        self.dt = mpc_config["dot_t"]
        self.v_cruise = mpc_config["v_cruise"]
        self.control_substeps = max(1, int(mpc_config.get("control_substeps", 1)))
        self.waypoint_interp_mode = str(mpc_config.get("waypoint_interp_mode", "pchip"))

        self._ref_arc = 0.0
        self._ref_step = 0
        self._lookahead = max(0.2, 0.35 * float(self.v_cruise))
        self._arc_cache = None
        self._path_cache = {}
        self.path_steps = None
        self.external_waypoints: np.ndarray | None = None
        self.trajectory_mode: str = "fourier"

        # 覆盖基类 37 维观测空间，声明真实 MPC 观测维度：12 + (N + 1) * 12
        tracking_obs_dim = int(mpc_config["obs_space"]) * (self.N + 2)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(tracking_obs_dim,),
            dtype=np.float32,
        )

    def _reset_reference_progress(self):
        """重置参考进度与弧长缓存，在环境 reset 或切换路径时调用。"""
        self._ref_arc = 0.0
        self._ref_step = 0
        self._arc_cache = None

    def set_waypoints(self, waypoints) -> None:
        """设置外部规划器或任务配置传入的 3D 航路点序列并切换至 waypoints 模式。"""
        pts = np.asarray(waypoints, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
            raise ValueError("waypoints must be an (M, 3) array with at least 2 points")
        self.external_waypoints = pts.copy()
        self.path_steps = self.external_waypoints
        self.trajectory_mode = "waypoints"
        self.external_goal = pts[-1].astype(np.float32)
        self._path_cache = {}
        self._reset_reference_progress()

    def clear_waypoints(self) -> None:
        """清除外部 waypoints，恢复默认测试曲线模式。"""
        self.external_waypoints = None
        self.path_steps = None
        if self.trajectory_mode == "waypoints":
            self.trajectory_mode = "fourier"
        self._path_cache = {}
        self._reset_reference_progress()

    def set_trajectory_mode(self, mode: str) -> None:
        """选择参考轨迹类型：'waypoints' | 'circular' | 'straight' | 'fourier'。"""
        valid = {"waypoints", "circular", "straight", "fourier"}
        if mode not in valid:
            raise ValueError(f"Unsupported trajectory_mode '{mode}', choose from {sorted(valid)}")
        self.trajectory_mode = mode
        self._path_cache = {}
        self._reset_reference_progress()

    def generate_environment(self):
        """设置目标跟踪终点：若未指定外部目标，则基于当前 AUV 位置生成合理距离的默认终点。

        避免沿用基类写死的 `[0, 0, -50]` 导致与默认起点重合（原地秒结束）或距离
        `NAV_START` 超过 `max_dist_from_goal`（首步出界失败）。
        """
        if self.external_goal is not None:
            self.goal_location = self.external_goal.copy()
        else:
            default_offset = np.array([25.0, 15.0, 0.0], dtype=np.float32)
            self.goal_location = np.asarray(self.auv_position, dtype=np.float32) + default_offset
        self.heading_goal_reached = 0.0
    
    def _generate_random_fourier_path(self, seed=42):
        """
        生成一条从 start_pos 到 goal_pos 的随机傅里叶曲线，用于测试路径跟踪
        返回可调用的曲线函数 p(s) 和其导数 dpds(s)，以及曲线总长度 L。
        """
        if seed is not None:
            np.random.seed(seed)
        
        # 随机选择谐波数量 5~10
        n_harm = np.random.randint(5, 11)
        # 频率范围 [1, 5]
        freqs = np.random.uniform(1.0, 5.0, size=n_harm)
        # 振幅范围 [0, 2] 米
        amps_x = np.random.uniform(0, 10, size=n_harm)
        amps_y = np.random.uniform(0, 10, size=n_harm)
        amps_z = np.random.uniform(0, 10, size=n_harm)
        # 正弦/余弦相位
        sin_phase_x = np.random.uniform(0, 2*np.pi, size=n_harm)
        cos_phase_x = np.random.uniform(0, 2*np.pi, size=n_harm)
        sin_phase_y = np.random.uniform(0, 2*np.pi, size=n_harm)
        cos_phase_y = np.random.uniform(0, 2*np.pi, size=n_harm)
        sin_phase_z = np.random.uniform(0, 2*np.pi, size=n_harm)
        cos_phase_z = np.random.uniform(0, 2*np.pi, size=n_harm)
        
        # 包络函数 w(s)=s*(1-s)
        def envelope(s):
            return s * (1 - s)
        
        # 定义扰动函数
        def disturbance(s):
            s_arr = np.atleast_1d(s)
            dx = np.zeros_like(s_arr)
            dy = np.zeros_like(s_arr)
            dz = np.zeros_like(s_arr)
            for i in range(n_harm):
                dx += amps_x[i] * (np.sin(2*np.pi*freqs[i]*s_arr + sin_phase_x[i]) +
                                   np.cos(2*np.pi*freqs[i]*s_arr + cos_phase_x[i]))
                dy += amps_y[i] * (np.sin(2*np.pi*freqs[i]*s_arr + sin_phase_y[i]) +
                                   np.cos(2*np.pi*freqs[i]*s_arr + cos_phase_y[i]))
                dz += amps_z[i] * (np.sin(2*np.pi*freqs[i]*s_arr + sin_phase_z[i]) +
                                   np.cos(2*np.pi*freqs[i]*s_arr + cos_phase_z[i]))
            return np.stack([dx, dy, dz], axis=-1) * envelope(s_arr)[:, np.newaxis]
        
        # 直线基线方向
        base_dir = self.goal_pos - self.start_pos
        # 完整曲线: p(s) = start_pos + base_dir * s + disturbance(s)
        def p(s):
            s_arr = np.atleast_1d(s)
            base = self.start_pos + base_dir * s_arr[:, np.newaxis]
            return base + disturbance(s_arr)
        
        # 导数 dp/ds 的解析形式（需对扰动求导）
        def dpds(s):
            s_arr = np.atleast_1d(s)
            # 基线导数
            base_deriv = base_dir  # 常数向量
            # 扰动导数：包络导数 w'(s)=1-2s，乘以扰动函数 + 扰动本身的导数 * w(s)
            w_prime = 1 - 2*s_arr
            # 计算扰动本身的导数（对s）
            d_dist = np.zeros((len(s_arr), 3))
            for i in range(n_harm):
                arg = 2*np.pi*freqs[i]*s_arr
                d_sin = 2*np.pi*freqs[i] * np.cos(arg + sin_phase_x[i])
                d_cos = -2*np.pi*freqs[i] * np.sin(arg + cos_phase_x[i])
                d_dist[:, 0] += amps_x[i] * (d_sin + d_cos)
                
                d_sin = 2*np.pi*freqs[i] * np.cos(arg + sin_phase_y[i])
                d_cos = -2*np.pi*freqs[i] * np.sin(arg + cos_phase_y[i])
                d_dist[:, 1] += amps_y[i] * (d_sin + d_cos)
                
                d_sin = 2*np.pi*freqs[i] * np.cos(arg + sin_phase_z[i])
                d_cos = -2*np.pi*freqs[i] * np.sin(arg + cos_phase_z[i])
                d_dist[:, 2] += amps_z[i] * (d_sin + d_cos)
            
            # 包络函数值
            w_val = envelope(s_arr)[:, np.newaxis]
            # 扰动值本身
            dist_val = disturbance(s_arr)
            
            deriv = base_deriv[np.newaxis, :] + d_dist * w_val + dist_val * w_prime[:, np.newaxis]
            return deriv
        
        # 计算曲线总长度 L = ∫_0^1 |dp/ds| ds
        s_samples = np.linspace(0, 1, 500)
        deriv_samples = dpds(s_samples)
        speed_s = np.linalg.norm(deriv_samples, axis=1)
        L = np.trapezoid(speed_s, s_samples)
        self.T_total = L / self.v_cruise
        return p, dpds, L
    
    def _generate_straight_path(self):

        base_dir = self.goal_pos - self.start_pos
        L = np.linalg.norm(base_dir)   # 直线长度
    
        def p(s):
            s_arr = np.atleast_1d(s)
            # 直线插值
            pos = self.start_pos + base_dir * s_arr[:, np.newaxis]
            return pos
    
        def dpds(s):
            s_arr = np.atleast_1d(s)
            # 导数为常数向量，形状 (len(s), 3)
            deriv = np.tile(base_dir, (len(s_arr), 1))
            return deriv
        self.T_total = L / self.v_cruise
        return p, dpds, L

    def _path_from_steps(self, steps, current_pos):
        # 将当前位置作为曲线起点，并自动过滤重合或过近点以防 CubicSpline 报非严格递增错误
        raw_steps = np.asarray(steps, dtype=np.float64).copy()
        start_pt = np.asarray(current_pos, dtype=np.float64).reshape(1, 3)
        if np.linalg.norm(raw_steps[0] - start_pt[0]) < 0.25:
            raw_steps[0] = start_pt[0]
            candidates = raw_steps
        else:
            candidates = np.vstack([start_pt, raw_steps])

        filtered = [candidates[0]]
        for pt in candidates[1:]:
            if float(np.linalg.norm(pt - filtered[-1])) >= 0.15:
                filtered.append(pt)
        if len(filtered) < 2:
            filtered.append(filtered[0] + np.array([2.0, 0.0, 0.0], dtype=np.float64))
        steps_clean = np.asarray(filtered, dtype=np.float64)

        diffs = np.diff(steps_clean, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        cum_len = np.concatenate(([0.0], np.cumsum(seg_lengths)))
        total_len = float(cum_len[-1])
        s_param = cum_len / max(total_len, 1e-6)

        if getattr(self, "waypoint_interp_mode", "pchip") == "cubic":
            cs_x = CubicSpline(s_param, steps_clean[:, 0], bc_type="clamped")
            cs_y = CubicSpline(s_param, steps_clean[:, 1], bc_type="clamped")
            cs_z = CubicSpline(s_param, steps_clean[:, 2], bc_type="clamped")
        else:
            # 采用保形单调三次 Hermite 插值 (PCHIP)，避免 CubicSpline 在折角与端点处产生 Runge 过冲
            cs_x = PchipInterpolator(s_param, steps_clean[:, 0])
            cs_y = PchipInterpolator(s_param, steps_clean[:, 1])
            cs_z = PchipInterpolator(s_param, steps_clean[:, 2])

        def p(s):
            s_arr = np.atleast_1d(s)
            return np.stack([cs_x(s_arr), cs_y(s_arr), cs_z(s_arr)], axis=-1)

        def dpds(s):
            s_arr = np.atleast_1d(s)
            return np.stack(
                [cs_x.derivative()(s_arr), cs_y.derivative()(s_arr), cs_z.derivative()(s_arr)],
                axis=-1,
            )

        self.T_total = total_len / self.v_cruise
        return p, dpds, total_len
    
    def _generate_circular_path(self):
        C = self.goal_pos                 # 圆心
        P = self.start_pos                # 圆上当前点
        v = P - C                         # 从圆心指向起点的向量
        R = np.linalg.norm(v)            # 圆半径
        v_unit = v / R

        # 判断是否平行于 XOY 平面
        is_parallel_to_xoy = np.abs(v[2]) < 1e-6

        if is_parallel_to_xoy:
            # 水平圆：法向量沿 Z 轴
            n = np.array([0.0, 0.0, 1.0])
        else:
            # 一般情况：需满足法向量 n ⟂ v 且 n·(v × k) = 0
            k = np.array([0.0, 0.0, 1.0])
            v_z = v[2]
            n_raw = v_z * v - R**2 * k     # n = (v·k)v - (v·v)k
            n_norm = np.linalg.norm(n_raw)
            if n_norm < 1e-6:
                # 竖直方向退化：v ≈ (0,0,±R)，此时任何包含竖直线的平面均可。
                # 我们取法向量为 (1,0,0) 对应的平面（即 x-z 平面）
                n = np.array([1.0, 0.0, 0.0])
            else:
                n = n_raw / n_norm

        # 局部坐标系：u 为径向单位向量（圆心 -> 起点），w 为切线方向，形成右手系
        u = v_unit
        w = np.cross(n, u)                # 保证 w 在圆平面内且与 u 正交

        # 圆周长
        L = 2.0 * np.pi * R

        def p(s):
            s_arr = np.atleast_1d(s)
            angle = 2.0 * np.pi * s_arr    # s∈[0,1] 对应角度 0 → 2π
            # 圆心 + 极坐标旋转
            pos = C + R * (np.cos(angle)[:, np.newaxis] * u + np.sin(angle)[:, np.newaxis] * w)
            return pos

        def dpds(s):
            s_arr = np.atleast_1d(s)
            angle = 2.0 * np.pi * s_arr
            # dp/ds = d(angle)/ds * (-R sin(angle) u + R cos(angle) w) = 2πR * ( -sin u + cos w )
            deriv = 2.0 * np.pi * R * (-np.sin(angle)[:, np.newaxis] * u + np.cos(angle)[:, np.newaxis] * w)
            return deriv

        # 设置任务总时间（若需要被 T_total 等使用）
        self.T_total = L / self.v_cruise
        return p, dpds, L

    def _find_closest_s(self, p, s_samples, current_pos):
        """
        在预采样的s点上计算曲线位置，找到离当前AUV位置最近的s值。
        p: 曲线函数，输入s数组返回位置数组 (N,3)
        s_samples: 预先计算的s采样点（例如500个等间距点）
        current_pos: 当前AUV位置 (3,)
        返回最近的s值 (float)
        """
        # 计算所有采样点对应的位置
        pos_samples = p(s_samples)  # shape (len(s_samples), 3)
        # 计算每个采样点到当前位置的欧氏距离平方
        dist2 = np.sum((pos_samples - current_pos)**2, axis=1)
        idx = np.argmin(dist2)
        return s_samples[idx]

    def _generate_ref_from_curve_pos(self, p, dpds, L, current_pos, lookahead=0.1):
        """
        基于弧长投影的参考轨迹生成，通过步进方式更新 self._ref_step 和 self._ref_arc。
        """
        # ---------- 弧长参数化缓存（与当前曲线函数绑定，切换曲线自动重建） ----------
        if self._arc_cache is None or self._arc_cache.get("curve_id") != id(p):
            s_samples = np.linspace(0, 1, 500)
            deriv_samples = dpds(s_samples)
            ds = s_samples[1] - s_samples[0]
            speed_s = np.linalg.norm(deriv_samples, axis=1)
            arc_length = np.cumsum(speed_s) * ds
            arc_length = np.concatenate(([0], arc_length[:-1]))
            total_arc = arc_length[-1]
            s_from_arc = interp1d(
                arc_length,
                s_samples,
                kind="linear",
                fill_value=(0, 1),
                bounds_error=False,
            )
            self._arc_cache = {
                "curve_id": id(p),
                "s_samples": s_samples,
                "arc_length": arc_length,
                "total_arc": total_arc,
                "s_from_arc": s_from_arc,
            }
        cache = self._arc_cache
        s_samples = cache['s_samples']
        arc_length = cache['arc_length']
        total_arc = cache['total_arc']
        s_from_arc = cache['s_from_arc']

        # ---------- 1. 计算投影弧长 ----------
        s_closest = self._find_closest_s(p, s_samples, current_pos)
        arc_proj = np.interp(s_closest, s_samples, arc_length)

        # ---------- 2. 步进式更新参考进度 ----------
        step_arc = self.v_cruise * self.dt   # 每步前进弧长

        # 若 AUV 超前，逐步增加 ref_step 直到参考弧长 >= arc_proj - lookahead
        while arc_proj > self._ref_arc + self._lookahead:
            self._ref_arc = min(self._ref_arc + step_arc, total_arc)
            self._ref_step += 1
            if self._ref_arc >= total_arc:
                break

        # 正常情况：AUV 在参考点后方一个前视距离内，则前进一步
        if arc_proj > self._ref_arc - self._lookahead:
            self._ref_arc = min(self._ref_arc + step_arc, total_arc)
            self._ref_step += 1
        # 否则（AUV落后太多），保持当前 ref_step 不变

        # ---------- 3. 生成未来 N+1 步参考状态 ----------
        arc_start = min(self._ref_arc + self._lookahead, total_arc)

        ref = np.zeros((self.N+1, 12))
        for k in range(self.N+1):
            arc = arc_start + self.v_cruise * (k * self.dt)
            at_terminal = arc >= total_arc
            if at_terminal:
                s = 1.0
            else:
                s = float(s_from_arc(arc))

            pos = p(s).flatten()
            deriv = dpds(np.array([s])).flatten()
            norm_deriv = np.linalg.norm(deriv)
            tangent = deriv / norm_deriv if norm_deriv > 1e-6 else np.array([1,0,0])

            psi = np.arctan2(tangent[1], tangent[0])
            theta = np.arctan2(tangent[2], np.sqrt(tangent[0]**2 + tangent[1]**2))
            phi = 0.0

            # 到达轨迹终点后将参考速度置零（悬停收敛），避免终点过冲震荡
            v_inertial = np.zeros(3) if at_terminal else (self.v_cruise * tangent)
            c_phi, s_phi = np.cos(phi), np.sin(phi)
            c_theta, s_theta = np.cos(theta), np.sin(theta)
            c_psi, s_psi = np.cos(psi), np.sin(psi)
            R_bi = np.array([
                [c_theta*c_psi, c_theta*s_psi, -s_theta],
                [s_phi*s_theta*c_psi - c_phi*s_psi, s_phi*s_theta*s_psi + c_phi*c_psi, s_phi*c_theta],
                [c_phi*s_theta*c_psi + s_phi*s_psi, c_phi*s_theta*s_psi - s_phi*c_psi, c_phi*c_theta]
            ])
            # R_bi 已是惯性系 -> 机体系的旋转矩阵，直接左乘惯性速度得到机体系速度
            v_body = R_bi @ v_inertial
            omega_body = np.zeros(3)

            ref[k, 0:3] = pos
            ref[k, 3:6] = [phi, theta, psi]
            ref[k, 6:9] = v_body
            ref[k, 9:12] = omega_body

        return ref
    
    def _generate_ref_from_curve_t(self, p, dpds, L, current_step):
        """给定曲线 p(s), dpds(s) 和总长度 L，生成参考状态序列。"""
    
        s_samples = np.linspace(0, 1, 500)
        deriv_samples = dpds(s_samples)
        ds = s_samples[1] - s_samples[0]
        speed_s = np.linalg.norm(deriv_samples, axis=1)
        arc_length = np.cumsum(speed_s) * ds
        arc_length = np.concatenate(([0], arc_length[:-1]))
        total_arc = arc_length[-1]
        s_from_arc = interp1d(arc_length, s_samples, kind='linear', fill_value=(0,1), bounds_error=False)
    
        ref = np.zeros((self.N+1, 12))
        for k in range(self.N+1):
            t = (current_step + k) * self.dt
            if t >= self.T_total:
                s = 1.0
            else:
                arc = self.v_cruise * t
                s = float(s_from_arc(np.clip(arc, 0, total_arc)))
        
            pos = p(s).flatten()
            deriv = dpds(np.array([s])).flatten()
            norm_deriv = np.linalg.norm(deriv)
            tangent = deriv / norm_deriv if norm_deriv > 1e-6 else np.array([1,0,0])
        
            psi = np.arctan2(tangent[1], tangent[0])
            theta = np.arctan2(tangent[2], np.sqrt(tangent[0]**2 + tangent[1]**2))
            phi = 0.0
        
            v_inertial = self.v_cruise * tangent
            c_phi, s_phi = np.cos(phi), np.sin(phi)
            c_theta, s_theta = np.cos(theta), np.sin(theta)
            c_psi, s_psi = np.cos(psi), np.sin(psi)
            R_bi = np.array([
                [c_theta*c_psi, c_theta*s_psi, -s_theta],
                [s_phi*s_theta*c_psi - c_phi*s_psi, s_phi*s_theta*s_psi + c_phi*c_psi, s_phi*c_theta],
                [c_phi*s_theta*c_psi + s_phi*s_psi, c_phi*s_theta*s_psi - s_phi*c_psi, c_phi*c_theta]
            ])
            # R_bi 已是惯性系 -> 机体系的旋转矩阵，直接左乘惯性速度得到机体系速度
            v_body = R_bi @ v_inertial
            omega_body = np.zeros(3)
        
            ref[k, 0:3] = pos
            ref[k, 3:6] = [phi, theta, psi]
            ref[k, 6:9] = v_body
            ref[k, 9:12] = omega_body
    
        return ref

    def _build_or_get_curve(self, current_pos, goal_pos, path_steps=None, use_straight_line=False):
        """根据当前轨迹模式与缓存返回 `(p, dpds, L)`。"""
        effective_steps = path_steps if path_steps is not None else self.external_waypoints
        if not hasattr(self, "_path_cache"):
            self._path_cache = {}

        if effective_steps is not None:
            cache_key = ("waypoints", tuple(np.asarray(effective_steps, dtype=np.float64).round(3).flatten()))
            if cache_key not in self._path_cache:
                self._path_cache[cache_key] = self._path_from_steps(effective_steps, current_pos)
            return self._path_cache[cache_key]

        mode = "straight" if use_straight_line else self.trajectory_mode
        cache_key = (mode, tuple(np.asarray(goal_pos, dtype=np.float64).round(3)))
        if cache_key not in self._path_cache:
            if mode == "circular":
                self._path_cache[cache_key] = self._generate_circular_path()
            elif mode == "straight":
                self._path_cache[cache_key] = self._generate_straight_path()
            else:
                self._path_cache[cache_key] = self._generate_random_fourier_path(seed=42)
        return self._path_cache[cache_key]

    def generate_reference_trajectory(self, current_pos, goal_pos, path_steps=None, use_straight_line=False):
        """根据当前模式调用对应的参考生成函数。"""
        p, dpds, L = self._build_or_get_curve(
            current_pos=current_pos,
            goal_pos=goal_pos,
            path_steps=path_steps,
            use_straight_line=use_straight_line,
        )
        return self._generate_ref_from_curve_pos(p, dpds, L, current_pos)

    #MPC修改
    def build_tracking_observation(self):
        if not hasattr(self, "goal_pos") or self.goal_pos is None:
            self.goal_pos = self.goal_location

        if not hasattr(self, "start_pos") or self.start_pos is None:
            self.start_pos = self.auv_position

        if not hasattr(self, "_path_cache"):
            self._path_cache = {}

        ref = self.generate_reference_trajectory(self.auv_position, self.goal_pos)

        states = np.zeros(12)
        states[0:3] = self.auv_position
        states[3:6] = self.auv_attitude
        states[6:9] = self.auv_relative_velocity
        states[9:12] = self.auv_angular_velocity

        self.ref = ref
        return np.concatenate([states, ref.flatten()])
    #MPC修改结束

    def reset(self, seed=None, return_info=True, options=None):
        reset_res = super().reset(seed, True, options)
        _, info_dict = reset_res

        self.goal_pos = self.goal_location
        self.start_pos = self.auv_position.copy()

        self._path_cache = {}
        self._reset_reference_progress()

        obs = self.build_tracking_observation().astype(np.float32)
        if return_info:
            return obs, info_dict
        return obs

    def is_done(self):
        """在基类终止判定基础上融合轨迹完成判定。"""
        done, cond_idx = super().is_done()
        if not self.collision_recovery_active and self.get_done():
            self.goal_reached = True
            self.episode_state.goal_reached = True
            self.terminated = True
            self.truncated = False
            self.done = True
            if self.conditions is not None and len(self.conditions) > 0:
                self.conditions[0] = True
            if 0 not in cond_idx:
                cond_idx = [0, *cond_idx]
            return True, cond_idx
        return done, cond_idx

    def _on_control_substep(self) -> bool:
        """子类（如 Search/Mapping）可覆写的每物理 tick 钩子；返回 True 时立即结束当前控制步。"""
        return False

    def step(self, action):
        substeps = self.control_substeps if getattr(self, "AUV", None) is not None else 1
        total_reward = 0.0
        total_energy = 0.0
        terminated = False
        truncated = False
        for _ in range(substeps):
            _, step_reward, terminated, truncated, _ = super().step(action)
            total_reward += float(step_reward)
            total_energy += float(self.info.get("control_energy_step", 0.0))
            if self._on_control_substep():
                terminated = True
                break
            if terminated or truncated or self.collision_recovery_active:
                break

        self.info["control_energy_step"] = total_energy
        obs = self.build_tracking_observation().astype(np.float32)
        if hasattr(self, "ref") and self.ref is not None:
            tracking_pos_error = float(np.linalg.norm(self.auv_position - self.ref[0, 0:3]))
            self.info["tracking_position_error"] = tracking_pos_error
        return obs, total_reward, terminated, truncated, self.info

    def get_done(self):
        # 当参考进度到达终点且 AUV 进入终点收敛球内即判定轨迹跟踪完成
        if self._arc_cache is None or getattr(self, "goal_pos", None) is None:
            return False
        if self._ref_arc >= self._arc_cache["total_arc"] - 0.25:
            dist_to_goal = np.linalg.norm(self.auv_position - self.goal_pos)
            if dist_to_goal < 1.5:
                return True
        return False

    def print_path(self):
        print("\nBeginning to print ref:")
        for i in range(self.N + 1):
            goal_state = self.ref[i]
            print("\ngoal state:")
            print(f"  pos: {goal_state[0:3]}")
            print(f"  att (rad): {goal_state[3:6]}")
            print(f"  vel: {goal_state[6:9]}")
            print(f"  angvel (rad/s): {goal_state[9:12]}")

    def sync_state_from(self, other):
        """从上一个技能环境同步状态，并重置参考轨迹进度。"""
        super().sync_state_from(other)
        self.goal_pos = self.goal_location.copy() if self.goal_location is not None else None
        self.start_pos = self.auv_position.copy()
        self._path_cache = {}
        self._reset_reference_progress()
    