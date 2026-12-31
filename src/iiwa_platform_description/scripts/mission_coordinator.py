#!/usr/bin/env python3
"""End-to-end two-level warehouse mission coordinator for Fra2mo + KUKA iiwa.

Sequence:
  1. P0 Nav2: Green charging station -> P0 boarding wait pose facing ArUco 12
  2. P0 boarding (ArUco 12) -> iiwa transfer P0->P1 -> P1 reverse disembark
  3. P1 bridge (to_corridor via ArUco 13)
  4. P1 Nav2 + continuous 12-shelf ArUco inspection -> return facing ArUco 13
  5. P1 bridge (to_platform via ArUco 13 -> ArUco 12)
  6. iiwa transfer P1->P0 -> P0 reverse disembark (ArUco 12)
  7. P0 Nav2: P0 disembark pose -> return to green charging station
"""

import json
import math
import os
import signal
import subprocess
import sys
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectoryPoint

JOINTS = [f"joint_a{i}" for i in range(1, 8)]
RAISED_IDLE_POS = [0.5, -0.7854, 0.0, 1.3962, 0.0, 0.6109, 0.0]


def banner(stage, title):
    print(f"\n{'=' * 64}\n[MISSION STAGE {stage}] {title}\n{'=' * 64}", flush=True)


def stop_process_group(proc, label):
    if proc is None or proc.poll() is not None:
        return
    print(f"[coordinator] Stopping {label}...", flush=True)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=8.0)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=3.0)
        except Exception:
            pass
    time.sleep(2.0)


def wait_nav2_active(timeout_s=45.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            s1 = subprocess.check_output(["ros2", "lifecycle", "get", "/amcl"], text=True, timeout=3).strip()
            s2 = subprocess.check_output(["ros2", "lifecycle", "get", "/bt_navigator"], text=True, timeout=3).strip()
            if s1.startswith("active") and s2.startswith("active"):
                print(f"[coordinator] Nav2 ready: amcl=[{s1}] bt_navigator=[{s2}]", flush=True)
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def run_cmd(label, args, timeout_s=240.0):
    print(f"[coordinator] Running {label}: {' '.join(args)}", flush=True)
    t0 = time.monotonic()
    res = subprocess.run(args, timeout=timeout_s)
    dt = time.monotonic() - t0
    print(f"[coordinator] {label} exited with code {res.returncode} in {dt:.1f}s", flush=True)
    return res.returncode == 0


def move_arm_to(label, positions, duration_s=8.0, trajectory_action="/iiwa_arm_trajectory_controller/follow_joint_trajectory"):
    rclpy.init()
    node = rclpy.create_node("mission_arm_mover")
    try:
        client = ActionClient(
            node, FollowJointTrajectory, trajectory_action,
        )
        if not client.wait_for_server(timeout_sec=20.0):
            print(f"[coordinator] Arm trajectory server unavailable for {label}", flush=True)
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.velocities = [0.0] * len(JOINTS)
        pt.time_from_start.sec = int(duration_s)
        pt.time_from_start.nanosec = int((duration_s - int(duration_s)) * 1e9)
        goal.trajectory.points.append(pt)
        print(f"[coordinator] Moving iiwa arm [{label}] over {duration_s:.1f}s...", flush=True)
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=10.0)
        gh = fut.result()
        if not gh or not gh.accepted:
            print(f"[coordinator] Arm move [{label}] rejected", flush=True)
            return False
        res_fut = gh.get_result_async()
        rclpy.spin_until_future_complete(node, res_fut, timeout_sec=duration_s + 20.0)
        res = res_fut.result()
        ok = res is not None and res.status == 4 and res.result.error_code == 0
        print(f"[coordinator] Arm move [{label}] finished ok={ok}", flush=True)
        return ok
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def wait_dual_authorization(timeout_s=45.0):
    """Activate markerless vision and wait for BoardingAllowed = VisualGreen AND IiwaPermission."""
    rclpy.init()
    node = rclpy.create_node("dual_auth_gate")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    active_pub = node.create_publisher(Bool, "/gate_vision/active", latched)
    visual_state = ["UNKNOWN"]
    perm_allowed = [False]
    perm_stamp = [0.0]

    def on_vis(msg):
        visual_state[0] = msg.data

    def on_perm(msg):
        try:
            data = json.loads(msg.data)
            perm_allowed[0] = bool(data.get("allowed", False))
            perm_stamp[0] = time.monotonic()
        except Exception:
            perm_allowed[0] = False

    node.create_subscription(String, "/gate_vision/state", on_vis, latched)
    node.create_subscription(String, "/iiwa/boarding_permission", on_perm, 10)
    try:
        active_pub.publish(Bool(data=True))
        deadline = time.monotonic() + timeout_s
        last_log = 0.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            perm_fresh = perm_allowed[0] and (time.monotonic() - perm_stamp[0] <= 1.5)
            vis_green = (visual_state[0] == "GREEN")
            if time.monotonic() - last_log > 2.0:
                print(f"[coordinator] DualAuth: Visual={visual_state[0]} IiwaPermission={perm_fresh}", flush=True)
                last_log = time.monotonic()
            if vis_green and perm_fresh:
                print("[coordinator] BoardingAllowed = TRUE (VisualGreen AND IiwaPermission)", flush=True)
                return True
        print(f"[coordinator] DualAuth timed out: Visual={visual_state[0]} IiwaPermission={perm_allowed[0]}", flush=True)
        return False
    finally:
        active_pub.publish(Bool(data=False))
        rclpy.spin_once(node, timeout_sec=0.1)
        node.destroy_node()
        rclpy.try_shutdown()


def navigate_p0(label, gx, gy, gyaw, initial_pose=None, timeout_s=120.0):
    rclpy.init()
    node = rclpy.create_node("p0_mission_nav")
    try:
        if initial_pose is not None:
            ix, iy, iyaw = initial_pose
            pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = "map"
            msg.pose.pose.position.x = float(ix)
            msg.pose.pose.position.y = float(iy)
            msg.pose.pose.orientation.z = math.sin(iyaw / 2.0)
            msg.pose.pose.orientation.w = math.cos(iyaw / 2.0)
            msg.pose.covariance[0] = 0.04
            msg.pose.covariance[7] = 0.04
            msg.pose.covariance[35] = 0.04
            for _ in range(4):
                msg.header.stamp = node.get_clock().now().to_msg()
                pub.publish(msg)
                rclpy.spin_once(node, timeout_sec=0.25)
                time.sleep(0.25)
            print(f"[coordinator] Published /initialpose ({ix:.2f}, {iy:.2f}, yaw={math.degrees(iyaw):.0f}deg)", flush=True)

        client = ActionClient(node, NavigateToPose, "navigate_to_pose")
        if not client.wait_for_server(timeout_sec=25.0):
            print("[coordinator] navigate_to_pose server unavailable", flush=True)
            return False

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(gx)
        goal.pose.pose.position.y = float(gy)
        goal.pose.pose.orientation.z = math.sin(gyaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(gyaw / 2.0)

        print(f"[coordinator] Sending Nav2 goal [{label}]: ({gx:.2f}, {gy:.2f}, yaw={math.degrees(gyaw):.0f}deg)", flush=True)
        t0 = time.monotonic()
        gh = None
        for attempt in range(1, 4):
            goal.pose.header.stamp = node.get_clock().now().to_msg()
            fut = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, fut, timeout_sec=15.0)
            gh = fut.result()
            if gh and gh.accepted:
                break
            print(f"[coordinator] Goal [{label}] attempt {attempt}/3 not accepted yet, retrying in 3s...", flush=True)
            time.sleep(3.0)
        if not gh or not gh.accepted:
            print(f"[coordinator] Goal [{label}] rejected", flush=True)
            return False
        res_fut = gh.get_result_async()
        rclpy.spin_until_future_complete(node, res_fut, timeout_sec=timeout_s)
        res = res_fut.result()
        status = res.status if res else -1
        dt = time.monotonic() - t0
        print(f"[coordinator] Goal [{label}] finished status={status} (4=SUCCEEDED) in {dt:.1f}s", flush=True)
        return status == 4
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    use_effort = "--effort" in sys.argv
    arm_action = (
        "/iiwa_effort/follow_joint_trajectory"
        if use_effort
        else "/iiwa_arm_trajectory_controller/follow_joint_trajectory"
    )
    t_mission = time.monotonic()
    effort_proc = None
    transfer_proc = None
    vision_proc = None
    nav_proc = None

    try:
        # Start iiwa effort controller (when --effort), transfer server, and idle markerless vision node.
        banner(0, f"Starting iiwa_transfer_server ({'effort/adaptive_3p' if use_effort else 'position'}) and gate_stripe_vision")
        traj_file = os.path.join(
            get_package_share_directory("iiwa_platform_description"),
            "config", "iiwa_transfer_optimized.yaml",
        )
        with open(traj_file) as f:
            p0_arm_pos = yaml.safe_load(f)["p0"]
        if use_effort:
            actions_out = subprocess.check_output(["ros2", "action", "list"], text=True, timeout=5)
            if "/iiwa_effort/follow_joint_trajectory" in actions_out:
                print("[coordinator] iiwa_effort_controller already running from launch.", flush=True)
            else:
                effort_log = open("/tmp/mission_effort_controller.log", "w")
                effort_proc = subprocess.Popen(
                    [
                        "ros2", "run", "iiwa_platform_description", "iiwa_effort_controller.py",
                        "--ros-args",
                        "-p", "control_law:=adaptive_3p",
                        "-p", "hold_current_on_start:=true",
                        "-p", "transfer_rho_init:=7.0",
                        "-p", f"trajectory_file:={traj_file}",
                        "-p", "log_file:=/tmp/mission_effort_last.csv",
                    ],
                    stdout=effort_log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                time.sleep(3.0)
        transfer_log = open("/tmp/mission_transfer_server.log", "w")
        transfer_proc = subprocess.Popen(
            [
                "ros2", "run", "iiwa_platform_description", "iiwa_transfer_server.py",
                "--ros-args",
                "-p", f"trajectory_file:={traj_file}",
                "-p", f"trajectory_action:={arm_action}",
            ],
            stdout=transfer_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        vision_log = open("/tmp/mission_gate_vision.log", "w")
        vision_proc = subprocess.Popen(
            ["ros2", "run", "iiwa_platform_description", "gate_stripe_vision.py"],
            stdout=vision_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        time.sleep(5.0)

        # Stage 1: P0 outbound navigation to external waiting pose outside the fenced gate
        banner(1, "P0 Outbound: Green Station -> External Waiting Pose (arm raised, keepout active)")
        p0_log1 = open("/tmp/mission_p0_out.log", "w")
        nav_proc = subprocess.Popen(
            ["ros2", "launch", "iiwa_platform_description", "fra2mo_lower_floor.launch.py"],
            stdout=p0_log1, stderr=subprocess.STDOUT, start_new_session=True,
        )
        if not wait_nav2_active():
            raise RuntimeError("P0 Nav2 (outbound) did not become active")
        time.sleep(2.0)
        if not navigate_p0("P0_external_wait", 0.71, -2.16, 3.09, timeout_s=120.0):
            raise RuntimeError("P0 outbound navigation failed")
        stop_process_group(nav_proc, "P0 Nav2 (outbound)")
        nav_proc = None

        # Lower platform to P0 -> transfer server sets stripe GREEN & publishes IiwaPermission=True.
        banner("1b", "Deploying iiwa platform down to P0 & waiting for Dual Authorization")
        if not move_arm_to("lower_to_P0", p0_arm_pos, duration_s=8.0, trajectory_action=arm_action):
            raise RuntimeError("Failed to lower iiwa platform to P0")
        time.sleep(1.5)
        if not wait_dual_authorization(timeout_s=45.0):
            raise RuntimeError("Dual authorization (VisualGreen AND IiwaPermission) not satisfied")

        # Stage 2: Exclusive handoff to ArUco boarding -> Transfer P0->P1 -> Disembark at P1
        banner(2, "Cross Gate & Board at P0 -> iiwa Transfer P0->P1 -> Disembark at P1")
        if not run_cmd(
            "fra2mo_boarding (P0->P1)",
            [
                "ros2", "run", "iiwa_platform_description", "fra2mo_boarding.py",
                "--ros-args",
                "-p", "require_permission:=true",
                "-p", "transfer_on_board:=true",
                "-p", "disembark_at_p1:=true",
            ],
            timeout_s=360.0,
        ):
            raise RuntimeError("P0 boarding / P0->P1 transfer / P1 disembark failed")

        # Stage 3: P1 bridge into east corridor via ArUco 13
        banner(3, "P1 Bridge: Landing -> East Corridor (ArUco 13)")
        if not run_cmd(
            "fra2mo_p1_bridge (to_corridor)",
            [
                "ros2", "run", "iiwa_platform_description", "fra2mo_p1_bridge.py",
                "--ros-args", "-p", "mode:=to_corridor",
            ],
            timeout_s=120.0,
        ):
            raise RuntimeError("P1 bridge to_corridor failed")

        # Stage 4: P1 Nav2 + 12-shelf continuous inspection
        banner(4, "P1 Inspection: 12 Shelves Inventory Loop")
        p1_log = open("/tmp/mission_p1_nav.log", "w")
        nav_proc = subprocess.Popen(
            ["ros2", "launch", "iiwa_platform_description", "fra2mo_upper_floor.launch.py", "mode:=inspection"],
            stdout=p1_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        if not wait_nav2_active():
            raise RuntimeError("P1 Nav2 did not become active")
        time.sleep(3.0)
        if not run_cmd(
            "fra2mo_inspection",
            ["ros2", "run", "iiwa_platform_description", "fra2mo_inspection.py"],
            timeout_s=360.0,
        ):
            raise RuntimeError("P1 12-shelf inspection failed")
        stop_process_group(nav_proc, "P1 Nav2")
        nav_proc = None

        # Stage 5: P1 bridge back onto P1 landing facing ArUco 12, then board with fra2mo_boarding.py
        banner(5, "P1 Bridge: East Corridor -> P1 Landing -> Board Platform (fra2mo_boarding)")
        if not run_cmd(
            "fra2mo_p1_bridge (to_platform)",
            [
                "ros2", "run", "iiwa_platform_description", "fra2mo_p1_bridge.py",
                "--ros-args", "-p", "mode:=to_platform",
            ],
            timeout_s=120.0,
        ):
            raise RuntimeError("P1 bridge to_platform failed")
        if not run_cmd(
            "fra2mo_boarding (P1 re-board)",
            ["ros2", "run", "iiwa_platform_description", "fra2mo_boarding.py"],
            timeout_s=150.0,
        ):
            raise RuntimeError("P1 platform re-boarding failed")

        # Stage 6: Descent P1->P0 -> Reverse disembark at P0
        banner(6, "iiwa Transfer P1->P0 -> Reverse Disembark at P0 (ArUco 12)")
        if not run_cmd(
            "fra2mo_boarding (P1->P0)",
            [
                "ros2", "run", "iiwa_platform_description", "fra2mo_boarding.py",
                "--ros-args",
                "-p", "transfer_p1_to_p0:=true",
                "-p", "disembark_at_p0:=true",
                "-p", "exit_clearance_m:=0.55",
            ],
            timeout_s=300.0,
        ):
            raise RuntimeError("P1->P0 transfer / P0 disembark failed")

        # Raise platform back to idle pose so P0 return path is clear for LiDAR/Nav2.
        banner("6b", "Raising iiwa platform to idle pose")
        if not move_arm_to("raise_to_idle", RAISED_IDLE_POS, duration_s=8.0, trajectory_action=arm_action):
            raise RuntimeError("Failed to raise iiwa platform to idle pose")
        time.sleep(1.0)

        # Stage 7: P0 return navigation back to green charging station
        banner(7, "P0 Return: P0 Disembark -> Green Charging Station")
        p0_log2 = open("/tmp/mission_p0_ret.log", "w")
        nav_proc = subprocess.Popen(
            ["ros2", "launch", "iiwa_platform_description", "fra2mo_lower_floor.launch.py"],
            stdout=p0_log2, stderr=subprocess.STDOUT, start_new_session=True,
        )
        if not wait_nav2_active():
            raise RuntimeError("P0 Nav2 (return) did not become active")
        time.sleep(2.0)
        if not navigate_p0(
            "Green_charging_station", -0.01, 0.07, -0.05,
            initial_pose=(0.71, -2.16, 3.09), timeout_s=120.0,
        ):
            raise RuntimeError("P0 return navigation to green station failed")
        stop_process_group(nav_proc, "P0 Nav2 (return)")
        nav_proc = None

        total = time.monotonic() - t_mission
        banner("DONE", f"FULL END-TO-END MISSION COMPLETED SUCCESSFULLY in {total:.1f}s!")
        return 0

    except Exception as exc:
        print(f"\n[MISSION FAILED] {exc}", flush=True)
        return 1
    finally:
        stop_process_group(nav_proc, "Nav2 stack")
        stop_process_group(vision_proc, "gate_stripe_vision")
        stop_process_group(transfer_proc, "iiwa_transfer_server")
        stop_process_group(effort_proc, "iiwa_effort_controller")


if __name__ == "__main__":
    sys.exit(main())
