#!/usr/bin/env python3
"""Joint-space torque tracking controller for KUKA iiwa on /effort_controller/commands.

Implements textbook control laws from Siciliano/Sciavicco Ch. 6.4:
  - feedback_linearization (Sect. 6.4.2, Eq. 6.46):
        a = ddq_d + Kp * e + Kd * de
        tau = M(q) * a + n(q, dq) = RNEA(q, dq, a)
        with Kp = diag(wn^2), Kd = diag(2 * zeta * wn)
  - inverse_dynamics (Sect. 6.4.3, Eq. 6.49):
        tau = tau_d(t) + Kp_id * e + Kd_id * de
        with tau_d(t) = RNEA(q_d, dq_d, ddq_d) precomputed offline along the trajectory.
  - adaptive (Sect. 6.4.4, Eq. 6.59 & 6.64, Fig. 6.12 — 1 parameter: payload mass):
        dq_r = dq_d + Sigma * e,  ddq_r = ddq_d + Sigma * de,  sigma = de + Sigma * e
        tau = tau_nom(q, dq, dq_r, ddq_r) + Y_p(q, dq, dq_r, ddq_r) * m_hat + Kd(q) * sigma
        m_hat[k+1] = m_hat[k] + Ts * K_rho * (Y_p^T * sigma)
  - adaptive_3p (Sect. 6.4.4, Eq. 6.59 & 6.64 — 3 parameters: [m_p, m_p*cx, m_p*cy]^T):
        tau = tau_nom + Y_p3 @ rho_hat + Kd(q) * sigma
        rho_hat[k+1] = rho_hat[k] + Ts * K_rho3 @ (Y_p3^T @ sigma)
"""

import csv
import math
import sys
from pathlib import Path
from threading import Event, Lock

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray
from std_srvs.srv import Trigger

# Allow importing sibling iiwa_dynamics.py both from lib/ and src/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from iiwa_dynamics import IiwaDynamics, JOINT_NAMES, TORQUE_LIMITS


class IiwaEffortController(Node):
    def __init__(self):
        super().__init__("iiwa_effort_controller")
        pkg_cfg = Path(get_package_share_directory("iiwa_platform_description")) / "config"
        self.control_law = self.declare_parameter("control_law", "feedback_linearization").value
        self.traj_file = self.declare_parameter(
            "trajectory_file", str(pkg_cfg / "iiwa_transfer_optimized.yaml")
        ).value
        self.model_payload_mass = float(self.declare_parameter("model_payload_mass", 0.0).value)
        self.control_rate_hz = float(self.declare_parameter("control_rate_hz", 100.0).value)
        self.wn = float(self.declare_parameter("wn", 10.0).value)
        self.zeta = float(self.declare_parameter("zeta", 1.0).value)
        self.sigma_gain = float(self.declare_parameter("sigma_gain", 10.0).value)
        self.k_rho = float(self.declare_parameter("k_rho", 0.5).value)
        self.k_rho_cx = float(self.declare_parameter("k_rho_cx", 0.02).value)
        self.k_rho_cy = float(self.declare_parameter("k_rho_cy", 0.04).value)
        self.rho_init = float(self.declare_parameter("rho_init", 0.0).value)
        self.transfer_rho_init = float(self.declare_parameter("transfer_rho_init", -1.0).value)
        self.rho_min = float(self.declare_parameter("rho_min", 0.0).value)
        self.rho_max = float(self.declare_parameter("rho_max", 20.0).value)
        self.mc_max = float(self.declare_parameter("mc_max", 3.0).value)
        self.payload_com = np.array(
            self.declare_parameter("payload_com", [0.0, 0.0, 0.05]).value, dtype=np.float64
        )
        self.auto_start_s = float(self.declare_parameter("auto_start_after_s", -1.0).value)
        self.hold_current_on_start = bool(self.declare_parameter("hold_current_on_start", False).value)
        self.initial_hold_positions = list(self.declare_parameter("initial_hold_positions", [0.0]).value)
        self.log_file = self.declare_parameter("log_file", "").value

        if self.control_law not in ("feedback_linearization", "inverse_dynamics", "adaptive", "adaptive_3p"):
            raise ValueError(f"Unsupported control_law: {self.control_law}")

        # Feedback linearization gains: Kp = diag(wn^2), Kd = diag(2*zeta*wn) (Eq. 6.46 / p. 327)
        self.kp_fl = np.full(7, self.wn ** 2, dtype=np.float64)
        self.kd_fl = np.full(7, 2.0 * self.zeta * self.wn, dtype=np.float64)

        # Direct torque PD gains for inverse_dynamics Eq. (6.49) scaled to joint torque limits
        self.kp_id = np.array([300.0, 350.0, 220.0, 220.0, 120.0, 60.0, 40.0], dtype=np.float64)
        self.kd_id = np.array([35.0, 45.0, 28.0, 28.0, 15.0, 8.0, 5.0], dtype=np.float64)

        # Adaptive control gains (Sect. 6.4.4, Eq. 6.59 & 6.64):
        # Sigma = sigma_gain * I_7, and SPD damping matrix Kd(q) = sigma_gain * M_hat(q) > 0
        # so all 7 coupled modes have exact poles at -sigma_gain (zero inertial coupling tremor)
        # while preserving V_dot = -sigma^T * Kd * sigma <= 0 (Eq. 6.63).
        self.sigma_vec = np.full(7, self.sigma_gain, dtype=np.float64)
        self.m_hat = self.rho_init
        # 3-parameter state: [m_p, m_p*cx, m_p*cy]
        self.rho3_hat = np.array([self.rho_init, 0.0, 0.0], dtype=np.float64)
        self.k_rho3 = np.array([self.k_rho, self.k_rho_cx, self.k_rho_cy], dtype=np.float64)
        self.prev_ctrl_t = None

        self.dyn = IiwaDynamics()
        self._load_trajectory(self.traj_file)

        self.group = ReentrantCallbackGroup()
        self.lock = Lock()
        self.q = None
        self.dq = None
        self.joint_stamp_s = None
        self.mode = "HOLD"      # HOLD | TRACK_P0_P1 | TRACK_ACTION
        if len(self.initial_hold_positions) == 7:
            self.q_hold = np.array(self.initial_hold_positions, dtype=np.float64)
        else:
            self.q_hold = None if self.hold_current_on_start else self.q_p0.copy()
        self.start_sim_t = None
        self.first_sim_t = None
        self.startup_checked = False
        self.done_logged = False
        self.metrics = []
        self.hold_release_t0 = None
        self.hold_release_m0 = 0.0
        self.hold_release_rho3_0 = np.zeros(3, dtype=np.float64)

        # Active FollowJointTrajectory action state
        self.act_t = None
        self.act_q = None
        self.act_dq = None
        self.act_ddq = None
        self.act_T = 0.0
        self.act_quintic = None   # (q0, q1, T) for smooth single-point moves
        self.act_done_event = None
        self.act_label = ""

        self.cmd_pub = self.create_publisher(Float64MultiArray, "/effort_controller/commands", 10)
        self.m_hat_pub = self.create_publisher(Float64, "/iiwa_effort/estimated_payload_mass", 10)
        self.rho3_pub = self.create_publisher(Float64MultiArray, "/iiwa_effort/estimated_payload_params", 10)
        self.create_subscription(
            JointState, "/joint_states", self.on_joint_state,
            qos_profile_sensor_data, callback_group=self.group,
        )
        self.create_service(
            Trigger, "/iiwa_effort/start_transfer", self.on_start_transfer,
            callback_group=self.group,
        )
        self.action_server = ActionServer(
            self,
            FollowJointTrajectory,
            "/iiwa_effort/follow_joint_trajectory",
            execute_callback=self.execute_trajectory_action,
            goal_callback=self.on_action_goal,
            cancel_callback=self.on_action_cancel,
            callback_group=self.group,
        )
        self.create_timer(1.0 / self.control_rate_hz, self.control_step, callback_group=self.group)

        self.get_logger().info(
            f"iiwa_effort_controller ready: law={self.control_law}, rate={self.control_rate_hz:.0f}Hz, "
            f"wn={self.wn}, zeta={self.zeta}, sigma={self.sigma_gain}, k_rho={self.k_rho}, "
            f"hold_current={self.hold_current_on_start}, transfer_rho_init={self.transfer_rho_init:.1f}kg, "
            f"T={self.T_total:.2f}s ({len(self.t_arr)} pts)"
        )

    def _load_trajectory(self, path):
        with open(path) as f:
            plan = yaml.safe_load(f)
        self.q_p0 = np.array(plan["p0"], dtype=np.float64)
        wps = plan["waypoints"]
        self.t_arr = np.array([w["time_from_start_s"] for w in wps], dtype=np.float64)
        self.q_arr = np.array([w["positions"] for w in wps], dtype=np.float64)
        self.dq_arr = np.array([w.get("velocities", [0.0] * 7) for w in wps], dtype=np.float64)
        # Central finite-difference acceleration along the smooth reference trajectory
        self.ddq_arr = np.gradient(self.dq_arr, self.t_arr, axis=0)
        self.T_total = float(self.t_arr[-1])
        self.q_p1 = self.q_arr[-1].copy()

        # Precompute offline feedforward torque tau_d(t) for Eq. (6.49) if needed
        self.tau_d_arr = None
        if self.control_law == "inverse_dynamics":
            self.get_logger().info("Precomputing offline feedforward torque tau_d(t) along trajectory...")
            # Subsample every 5 points (50 ms) and interpolate for fast startup
            idx = np.arange(0, len(self.t_arr), 5)
            if idx[-1] != len(self.t_arr) - 1:
                idx = np.append(idx, len(self.t_arr) - 1)
            self.t_ff = self.t_arr[idx]
            self.tau_d_arr = np.array([
                self.dyn.rnea(self.q_arr[i], self.dq_arr[i], self.ddq_arr[i],
                              payload_mass=self.model_payload_mass)
                for i in idx
            ], dtype=np.float64)

    def on_joint_state(self, msg):
        if not all(n in msg.name for n in JOINT_NAMES):
            return
        idx = [msg.name.index(n) for n in JOINT_NAMES]
        q_new = np.array([msg.position[i] for i in idx], dtype=np.float64)
        if len(msg.velocity) >= max(idx) + 1:
            dq_new = np.array([msg.velocity[i] for i in idx], dtype=np.float64)
        else:
            dq_new = np.zeros(7, dtype=np.float64)
        stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.q = q_new
            self.dq = dq_new
            if stamp_s > 0.0:
                self.joint_stamp_s = stamp_s
            if self.q_hold is None:
                self.q_hold = q_new.copy()

    def on_start_transfer(self, _req, resp):
        with self.lock:
            if self.transfer_rho_init >= 0.0:
                self.m_hat = float(np.clip(self.transfer_rho_init, self.rho_min, self.rho_max))
                self.rho3_hat = np.array([self.m_hat, 0.0, 0.0], dtype=np.float64)
            self.start_sim_t = self.now_s()
            self.mode = "TRACK_P0_P1"
            self.metrics.clear()
            self.done_logged = False
            m_init = self.m_hat
        resp.success = True
        resp.message = f"Started P0->P1 tracking ({self.control_law}, m_hat_init={m_init:.2f}kg)"
        self.get_logger().info(resp.message)
        return resp

    def on_action_goal(self, goal_request):
        traj = goal_request.trajectory
        if not traj.points or not all(n in traj.joint_names for n in JOINT_NAMES):
            return GoalResponse.REJECT
        with self.lock:
            if self.q is None or self.mode == "TRACK_ACTION":
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_action_cancel(self, _goal_handle):
        return CancelResponse.ACCEPT

    def execute_trajectory_action(self, goal_handle):
        traj = goal_handle.request.trajectory
        j_idx = [traj.joint_names.index(n) for n in JOINT_NAMES]
        pts = traj.points
        t_list = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in pts]
        q_list = [[p.positions[i] for i in j_idx] for p in pts]
        dq_list = [
            ([p.velocities[i] for i in j_idx] if len(p.velocities) >= max(j_idx) + 1 else [0.0] * 7)
            for p in pts
        ]

        done_ev = Event()
        with self.lock:
            q_start = self.q.copy()
            now = self.now_s()
            if len(pts) == 1:
                T = max(0.5, float(t_list[0]))
                self.act_quintic = (q_start, np.array(q_list[0], dtype=np.float64), T)
                self.act_t = None
                self.act_T = T
                self.act_label = f"quintic({T:.1f}s)"
            else:
                if t_list[0] > 1e-3:
                    t_list = [0.0] + t_list
                    q_list = [q_start.tolist()] + q_list
                    dq_list = [[0.0] * 7] + dq_list
                self.act_quintic = None
                self.act_t = np.array(t_list, dtype=np.float64)
                self.act_q = np.array(q_list, dtype=np.float64)
                self.act_dq = np.array(dq_list, dtype=np.float64)
                self.act_ddq = np.gradient(self.act_dq, self.act_t, axis=0)
                self.act_T = float(self.act_t[-1])
                self.act_label = f"traj({len(pts)}pts,{self.act_T:.1f}s)"
                # Apply optional payload prior at transfer start only if m_hat has not already adapted
                if self.transfer_rho_init >= 0.0 and len(pts) > 10 and self.m_hat < 0.5 * self.transfer_rho_init:
                    self.m_hat = float(np.clip(self.transfer_rho_init, self.rho_min, self.rho_max))
                    self.rho3_hat = np.array([self.m_hat, 0.0, 0.0], dtype=np.float64)

            self.start_sim_t = now
            self.mode = "TRACK_ACTION"
            self.metrics.clear()
            self.done_logged = False
            self.act_done_event = done_ev
            m_init = self.m_hat
            act_T = self.act_T
            act_label = self.act_label

        self.get_logger().info(
            f"Accepted FollowJointTrajectory [{act_label}] ({self.control_law}, m_hat={m_init:.2f}kg)"
        )

        # Wait for control_step to complete the trajectory (or cancel)
        while not done_ev.wait(timeout=0.2):
            if goal_handle.is_cancel_requested:
                with self.lock:
                    self.q_hold = self.q.copy()
                    self.mode = "HOLD"
                    self.act_done_event = None
                goal_handle.canceled()
                return FollowJointTrajectory.Result(error_code=FollowJointTrajectory.Result.SUCCESSFUL)
            if goal_handle.is_active:
                fb = FollowJointTrajectory.Feedback()
                fb.joint_names = JOINT_NAMES
                goal_handle.publish_feedback(fb)

        goal_handle.succeed()
        return FollowJointTrajectory.Result(error_code=FollowJointTrajectory.Result.SUCCESSFUL)

    def now_s(self):
        # Prefer /joint_states Gazebo sim timestamp if available (works with or without /clock bridge)
        if self.joint_stamp_s is not None and self.joint_stamp_s > 0.0:
            return self.joint_stamp_s
        return self.get_clock().now().nanoseconds * 1e-9

    def sample_reference(self, t_rel):
        if t_rel <= 0.0:
            return self.q_p0, np.zeros(7), np.zeros(7)
        if t_rel >= self.T_total:
            return self.q_p1, np.zeros(7), np.zeros(7)
        qd = np.array([np.interp(t_rel, self.t_arr, self.q_arr[:, j]) for j in range(7)])
        dqd = np.array([np.interp(t_rel, self.t_arr, self.dq_arr[:, j]) for j in range(7)])
        ddqd = np.array([np.interp(t_rel, self.t_arr, self.ddq_arr[:, j]) for j in range(7)])
        return qd, dqd, ddqd

    def sample_action_reference(self, t_rel):
        if self.act_quintic is not None:
            q0, q1, T = self.act_quintic
            u = max(0.0, min(1.0, t_rel / T))
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            ds = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / T
            dds = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (T * T)
            dq_tot = q1 - q0
            return q0 + s * dq_tot, ds * dq_tot, dds * dq_tot
        if t_rel <= 0.0:
            return self.act_q[0], np.zeros(7), np.zeros(7)
        if t_rel >= self.act_T:
            return self.act_q[-1], np.zeros(7), np.zeros(7)
        qd = np.array([np.interp(t_rel, self.act_t, self.act_q[:, j]) for j in range(7)])
        dqd = np.array([np.interp(t_rel, self.act_t, self.act_dq[:, j]) for j in range(7)])
        ddqd = np.array([np.interp(t_rel, self.act_t, self.act_ddq[:, j]) for j in range(7)])
        return qd, dqd, ddqd

    def control_step(self):
        with self.lock:
            if self.q is None or self.dq is None or self.q_hold is None:
                return
            now = self.now_s()
            if now <= 0.0:
                return
            if self.first_sim_t is None:
                self.first_sim_t = now

            # On first connected tick, if the arm drifted while effort_controller was booting,
            # smoothly ramp back to q_hold with a 4s quintic instead of slamming a step torque.
            if not self.startup_checked and self.cmd_pub.get_subscription_count() > 0:
                self.startup_checked = True
                max_err0 = float(np.max(np.abs(self.q_hold - self.q)))
                if self.mode == "HOLD" and max_err0 > 0.08:
                    T_rec = max(3.0, min(6.0, max_err0 * 3.0))
                    self.act_quintic = (self.q.copy(), self.q_hold.copy(), T_rec)
                    self.act_t = None
                    self.act_T = T_rec
                    self.act_label = f"startup_ramp({T_rec:.1f}s)"
                    self.start_sim_t = now
                    self.mode = "TRACK_ACTION"
                    self.done_logged = True  # skip telemetry overwrite for startup ramp
                    self.get_logger().info(
                        f"Smooth startup recovery to q_hold over {T_rec:.1f}s (initial drift={max_err0:.2f}rad)"
                    )

            if self.mode == "HOLD" and self.auto_start_s >= 0.0 and (now - self.first_sim_t) >= self.auto_start_s:
                self.start_sim_t = now
                self.mode = "TRACK_P0_P1"
                self.done_logged = False
                self.get_logger().info(f"Auto-starting P0->P1 tracking ({self.control_law}) at t={now:.2f}s (m_hat={self.m_hat:.2f}kg)")

            if self.mode == "HOLD":
                t_rel = 0.0
                qd, dqd, ddqd = self.q_hold, np.zeros(7), np.zeros(7)
                if self.hold_release_t0 is not None:
                    alpha = max(0.0, 1.0 - (now - self.hold_release_t0) / 0.5)
                    self.m_hat = self.hold_release_m0 * alpha
                    self.rho3_hat[:] = self.hold_release_rho3_0 * alpha
                    if alpha <= 0.0:
                        self.hold_release_t0 = None
            elif self.mode == "TRACK_P0_P1":
                t_rel = now - self.start_sim_t
                if t_rel >= self.T_total:
                    self.mode = "HOLD"
                    self.q_hold = self.q_p1.copy()
                    qd, dqd, ddqd = self.q_p1, np.zeros(7), np.zeros(7)
                    if not self.done_logged:
                        self._finish_metrics()
                    # Docked standby: smoothly ramp payload feedforward to zero over 0.5s
                    self.hold_release_t0 = now
                    self.hold_release_m0 = float(self.m_hat)
                    self.hold_release_rho3_0 = self.rho3_hat.copy()
                else:
                    qd, dqd, ddqd = self.sample_reference(t_rel)
            else:  # TRACK_ACTION
                t_rel = now - self.start_sim_t
                if t_rel >= self.act_T:
                    q_end = self.act_quintic[1] if self.act_quintic is not None else self.act_q[-1]
                    self.q_hold = q_end.copy()
                    self.mode = "HOLD"
                    qd, dqd, ddqd = self.q_hold, np.zeros(7), np.zeros(7)
                    if not self.done_logged:
                        self._finish_metrics(label=self.act_label)
                    # Docked standby: smoothly ramp payload feedforward to zero over 0.5s
                    self.hold_release_t0 = now
                    self.hold_release_m0 = float(self.m_hat)
                    self.hold_release_rho3_0 = self.rho3_hat.copy()
                    if self.act_done_event is not None:
                        self.act_done_event.set()
                        self.act_done_event = None
                else:
                    qd, dqd, ddqd = self.sample_action_reference(t_rel)

            q = self.q.copy()
            dq = self.dq.copy()
            dt = (now - self.prev_ctrl_t) if self.prev_ctrl_t is not None else (1.0 / self.control_rate_hz)
            dt = max(0.0, min(dt, 0.05))
            self.prev_ctrl_t = now
            mode_snap = self.mode

            e = qd - q
            de = dqd - dq

            if self.control_law == "feedback_linearization":
                # Eq. (6.46): tau = M(q)*(ddq_d + Kp*e + Kd*de) + n(q, dq) = RNEA(q, dq, a)
                a = ddqd + self.kp_fl * e + self.kd_fl * de
                tau = self.dyn.rnea(q, dq, a, payload_mass=self.model_payload_mass)
            elif self.control_law == "adaptive":
                # Exact Sect. 6.4.4 (Eq. 6.59 & 6.64, Fig. 6.12) — 1 parameter: m_p
                dqr = dqd + self.sigma_vec * e
                ddqr = ddqd + self.sigma_vec * de
                sigma = de + self.sigma_vec * e
                tau_nom, Y_p = self.dyn.rnea_slotine_li(
                    q, dq, dqr, ddqr,
                    payload_com=self.payload_com,
                    return_payload_regressor=True,
                )
                kd_sigma = self.dyn.rnea(
                    q, np.zeros(7), self.sigma_vec * sigma,
                    gravity_z=0.0,
                    payload_mass=self.m_hat,
                    payload_com=self.payload_com,
                )
                tau = tau_nom + Y_p * self.m_hat + kd_sigma
                if (
                    mode_snap != "HOLD"
                    and self.cmd_pub.get_subscription_count() > 0
                    and not (mode_snap == "TRACK_ACTION" and self.act_label.startswith("startup_ramp"))
                ):
                    dm_hat = self.k_rho * float(np.dot(Y_p, sigma))
                    self.m_hat = float(np.clip(self.m_hat + dt * dm_hat, self.rho_min, self.rho_max))
                self.m_hat_pub.publish(Float64(data=self.m_hat))
            elif self.control_law == "adaptive_3p":
                # Exact Sect. 6.4.4 (Eq. 6.59 & 6.64) — 3 parameters: [m_p, m_p*cx, m_p*cy]^T
                dqr = dqd + self.sigma_vec * e
                ddqr = ddqd + self.sigma_vec * de
                sigma = de + self.sigma_vec * e
                tau_nom, Y_p3 = self.dyn.rnea_slotine_li_3p(
                    q, dq, dqr, ddqr, payload_z=float(self.payload_com[2])
                )
                m_est = float(self.rho3_hat[0])
                if m_est > 0.5:
                    cx_est = float(np.clip(self.rho3_hat[1] / m_est, -0.18, 0.18))
                    cy_est = float(np.clip(self.rho3_hat[2] / m_est, -0.18, 0.18))
                else:
                    cx_est, cy_est = 0.0, 0.0
                kd_sigma = self.dyn.rnea(
                    q, np.zeros(7), self.sigma_vec * sigma,
                    gravity_z=0.0,
                    payload_mass=m_est,
                    payload_com=np.array([cx_est, cy_est, float(self.payload_com[2])]),
                )
                tau = tau_nom + Y_p3 @ self.rho3_hat + kd_sigma
                if (
                    mode_snap != "HOLD"
                    and self.cmd_pub.get_subscription_count() > 0
                    and not (mode_snap == "TRACK_ACTION" and self.act_label.startswith("startup_ramp"))
                ):
                    drho3 = self.k_rho3 * (Y_p3.T @ sigma)
                    self.rho3_hat[0] = float(np.clip(self.rho3_hat[0] + dt * drho3[0], self.rho_min, self.rho_max))
                    self.rho3_hat[1] = float(np.clip(self.rho3_hat[1] + dt * drho3[1], -self.mc_max, self.mc_max))
                    self.rho3_hat[2] = float(np.clip(self.rho3_hat[2] + dt * drho3[2], -self.mc_max, self.mc_max))
                    self.m_hat = float(self.rho3_hat[0])
                self.m_hat_pub.publish(Float64(data=self.m_hat))
                self.rho3_pub.publish(Float64MultiArray(data=[
                    float(self.rho3_hat[0]), float(self.rho3_hat[1]), float(self.rho3_hat[2]), cx_est, cy_est
                ]))
            else:
                # Eq. (6.49): tau = tau_d(t) + Kp_id*e + Kd_id*de
                if mode_snap == "TRACK_P0_P1":
                    tau_d = np.array([np.interp(t_rel, self.t_ff, self.tau_d_arr[:, j]) for j in range(7)])
                else:
                    tau_d = self.dyn.rnea(qd, dqd, ddqd, payload_mass=self.model_payload_mass)
                tau = tau_d + self.kp_id * e + self.kd_id * de

            tau = np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)
            self.cmd_pub.publish(Float64MultiArray(data=tau.tolist()))

            if mode_snap in ("TRACK_P0_P1", "TRACK_ACTION"):
                _, R_act = self.dyn.platform_pose(q)
                _, R_des = self.dyn.platform_pose(qd)
                tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R_act[2, 2])))))
                tilt_des_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R_des[2, 2])))))
                self.metrics.append((
                    t_rel,
                    float(np.linalg.norm(e)),
                    float(np.max(np.abs(e))),
                    tilt_deg,
                    abs(tilt_deg - tilt_des_deg),
                    float(np.max(np.abs(tau) / TORQUE_LIMITS)),
                    self.m_hat if self.control_law in ("adaptive", "adaptive_3p") else self.model_payload_mass,
                    float(self.rho3_hat[1]) if self.control_law == "adaptive_3p" else 0.0,
                    float(self.rho3_hat[2]) if self.control_law == "adaptive_3p" else 0.0,
                    *e.tolist(),
                    *tau.tolist(),
                ))

    def _finish_metrics(self, label=""):
        self.done_logged = True
        if not self.metrics:
            return
        arr = np.array(self.metrics, dtype=np.float64)
        trk = arr[arr[:, 0] >= 0.0]
        if len(trk) == 0:
            trk = arr
        rms_e = float(np.sqrt(np.mean(trk[:, 1] ** 2)))
        max_e = float(np.max(trk[:, 2]))
        max_tilt = float(np.max(trk[:, 3]))
        rms_tilt = float(np.sqrt(np.mean(trk[:, 3] ** 2)))
        max_tau_pct = float(np.max(trk[:, 5])) * 100.0
        m_final = float(trk[-1, 6])
        extra = ""
        if self.control_law == "adaptive_3p" and m_final > 0.5:
            cx_f = float(trk[-1, 7]) / m_final * 100.0
            cy_f = float(trk[-1, 8]) / m_final * 100.0
            extra = f", cx={cx_f:+.2f}cm, cy={cy_f:+.2f}cm"
        tag = f" {label}" if label else ""
        self.get_logger().info(
            f"TRACKING SUMMARY [{self.control_law}{tag}, m_model={self.model_payload_mass:.1f}kg, m_hat_end={m_final:.2f}kg{extra}]: "
            f"RMS||e||={rms_e:.4f} rad, max|e_i|={max_e:.4f} rad ({math.degrees(max_e):.2f} deg), "
            f"RMS tilt={rms_tilt:.2f} deg, max tilt={max_tilt:.2f} deg, max tau={max_tau_pct:.1f}% limit"
        )
        if self.log_file:
            with open(self.log_file, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "norm_e", "max_e", "tilt_deg", "tilt_err_deg", "max_tau_ratio", "m_hat", "mcx_hat", "mcy_hat"]
                           + [f"e_{i}" for i in range(1, 8)] + [f"tau_{i}" for i in range(1, 8)])
                w.writerows(self.metrics)
            self.get_logger().info(f"Saved telemetry log to {self.log_file}")


def main():
    rclpy.init()
    node = IiwaEffortController()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
