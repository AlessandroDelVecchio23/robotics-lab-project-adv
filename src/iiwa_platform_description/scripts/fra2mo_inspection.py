#!/usr/bin/env python3
"""Localize Fra2mo at P1, patrol the upper-floor loop while continuously detecting ArUco markers
and asynchronously classifying each shelf's status light via Grounding DINO-Tiny, then return to ArUco 13.
"""

import json
import os
import queue
import subprocess
import threading
from math import cos, hypot, sin
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class Inspection(Node):
    def __init__(self):
        super().__init__("fra2mo_inspection")
        default = Path(get_package_share_directory("iiwa_platform_description")) / "config/p1_inspection.yaml"
        filename = self.declare_parameter("inspection_file", str(default)).value
        self.enable_dino_lights = bool(self.declare_parameter("enable_dino_lights", True).value)
        self.light_prompt = self.declare_parameter("light_prompt", "green light. red light.").value
        self.show_camera_window = bool(self.declare_parameter("show_camera_window", False).value)
        plan = yaml.safe_load(Path(filename).read_text())
        self.initial = plan["initial_pose"]
        self.stations = plan.get("stations") or []
        self.return_pose = plan.get("return_pose")
        self.expected_markers = set(plan.get("expected_markers") or [])
        if not self.initial or not self.stations:
            raise ValueError("P1 initial pose and patrol waypoints must be configured")
        self.action = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.amcl_state = self.create_client(GetState, "/amcl/get_state")
        self.smoother_state = self.create_client(GetState, "/velocity_smoother/get_state")
        self.mask_state = self.create_client(GetState, "/filter_mask_server/get_state")
        self.filter_info_state = self.create_client(GetState, "/costmap_filter_info_server/get_state")
        self.initial_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.drive = self.create_publisher(Twist, "/fra2mo/cmd_vel", 10)
        self.annot_pub = self.create_publisher(Image, "/fra2mo/inspection/image_annotated", qos_profile_sensor_data)
        self.localized = None
        self.navigating = False
        self.detecting = False
        self.marker_counts = {}
        self.confirmed_markers = set()
        self.enqueued_shelves = set()
        self.shelf_status = {}
        self.snapshot_queue = queue.Queue()
        self.worker = None
        self.worker_thread = None
        self.stop_worker = threading.Event()
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.DetectorParameters_create()
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_localized, 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_velocity, 10)
        self.create_subscription(Image, "/fra2mo/camera/image_raw", self.on_image, qos_profile_sensor_data)

        if self.enable_dino_lights:
            self._start_dino_worker()

    def _start_dino_worker(self):
        venv_python = os.environ.get("GDINO_VENV", "/opt/gdino_venv") + "/bin/python"
        worker_script = str(Path(get_package_prefix("iiwa_platform_description"))
                            / "lib" / "iiwa_platform_description" / "gdino_worker.py")
        if not Path(venv_python).exists() or not Path(worker_script).exists():
            self.get_logger().warning("gdino_worker unavailable; disabling shelf light classification")
            self.enable_dino_lights = False
            return
        env = os.environ.copy()
        env["GDINO_PROMPT"] = self.light_prompt
        self.worker = subprocess.Popen(
            [venv_python, worker_script],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        ready_line = self.worker.stdout.readline().strip()
        info = json.loads(ready_line) if ready_line else {}
        if not info.get("ready"):
            err = self.worker.stderr.read() if self.worker.stderr else ""
            raise RuntimeError(f"gdino_worker failed to start: {ready_line} {err}")
        self.get_logger().info(
            f"Async Grounding DINO shelf-light worker ready in {info.get('load_s')}s (prompt='{self.light_prompt}')"
        )
        self.worker_thread = threading.Thread(target=self._dino_loop, daemon=True)
        self.worker_thread.start()

    def _dino_loop(self):
        while not self.stop_worker.is_set():
            try:
                item = self.snapshot_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                self.snapshot_queue.task_done()
                break
            mid, crop_path, ann_path = item
            req = json.dumps({
                "image_path": crop_path,
                "annotate_path": ann_path,
                "mode": "shelf_light",
                "prompt": self.light_prompt,
            })
            try:
                self.worker.stdin.write(req + "\n")
                self.worker.stdin.flush()
                out_line = self.worker.stdout.readline().strip()
                res = json.loads(out_line) if out_line else {"state": "UNKNOWN"}
            except Exception as exc:
                self.get_logger().error(f"DINO shelf {mid:02d} error: {exc}")
                res = {"state": "UNKNOWN"}
            state = res.get("state", "UNKNOWN")
            label = "OK" if state == "GREEN" else ("ALERT" if state == "RED" else "UNKNOWN")
            self.shelf_status[mid] = {
                "state": state,
                "status": label,
                "best_red": res.get("best_red", 0.0),
                "best_green": res.get("best_green", 0.0),
                "latency_ms": res.get("latency_ms", 0.0),
                "annotated_image": ann_path,
            }
            self.get_logger().info(
                f"Shelf {mid:02d} light -> {state} ({label}) "
                f"[G={res.get('best_green', 0.0):.2f}, R={res.get('best_red', 0.0):.2f}, {res.get('latency_ms', 0.0):.0f}ms]"
            )
            self.snapshot_queue.task_done()

    def shutdown_worker(self):
        self.stop_worker.set()
        if self.worker_thread is not None:
            self.snapshot_queue.put(None)
            self.worker_thread.join(timeout=5.0)
        if self.worker is not None and self.worker.poll() is None:
            try:
                self.worker.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.worker.stdin.flush()
                self.worker.wait(timeout=3.0)
            except Exception:
                self.worker.kill()

    def wait_for(self, condition, timeout):
        deadline = monotonic() + timeout
        while rclpy.ok() and monotonic() < deadline:
            if condition():
                return True
            rclpy.spin_once(self, timeout_sec=0.1)
        return False

    def on_localized(self, message):
        if message.header.frame_id == "map":
            self.localized = message.pose.pose.position

    def on_velocity(self, command):
        if self.navigating:
            self.drive.publish(command)

    def on_image(self, image):
        if image.encoding not in ("rgb8", "bgr8"):
            return
        data = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
        pixels = data[:, :image.width * 3].reshape(image.height, image.width, 3)
        bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if image.encoding == "rgb8" else pixels.copy()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.detector)
        h, w = bgr.shape[:2]

        if self.detecting and ids is not None:
            for idx, mid in enumerate(ids.flatten().tolist()):
                if self.expected_markers and mid not in self.expected_markers:
                    continue
                self.marker_counts[mid] = self.marker_counts.get(mid, 0) + 1
                if self.marker_counts[mid] == 2 and mid not in self.confirmed_markers:
                    self.confirmed_markers.add(mid)
                    self.get_logger().info(f"Detected ArUco {mid} along the route ({len(self.confirmed_markers)}/{len(self.expected_markers)})")
                if self.enable_dino_lights and mid in self.confirmed_markers and mid not in self.enqueued_shelves:
                    pts = corners[idx].reshape(4, 2)
                    x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
                    x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
                    mw = max(1.0, x_max - x_min)
                    mh = max(1.0, y_max - y_min)
                    # Ensure marker is large enough and the adjacent status light (to the right in image) fits cleanly
                    pad_left = 1.5 * mw
                    pad_right = 3.6 * mw
                    pad_y = 2.0 * mh
                    if mw >= 12.0 and (x_min - 0.5 * mw) >= 0 and (x_max + 2.6 * mw) <= w:
                        cx1 = max(0, int(x_min - pad_left))
                        cx2 = min(w, int(x_max + pad_right))
                        cy1 = max(0, int(y_min - pad_y))
                        cy2 = min(h, int(y_max + pad_y))
                        crop = bgr[cy1:cy2, cx1:cx2]
                        if crop.shape[0] >= 40 and crop.shape[1] >= 60:
                            crop_path = f"/tmp/shelf_{mid:02d}_crop.png"
                            ann_path = f"/tmp/shelf_{mid:02d}_dino.png"
                            cv2.imwrite(crop_path, crop)
                            self.enqueued_shelves.add(mid)
                            self.snapshot_queue.put((mid, crop_path, ann_path))

        # Publish / display live annotated camera view with real-time ArUco boxes and async DINO HUD
        if self.show_camera_window or self.annot_pub.get_subscription_count() > 0:
            vis = bgr.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                for idx, mid in enumerate(ids.flatten().tolist()):
                    pts = corners[idx].reshape(4, 2)
                    tx, ty = int(pts[:, 0].min()), max(22, int(pts[:, 1].min()) - 8)
                    info = self.shelf_status.get(mid)
                    if info is not None:
                        st = info["status"]
                        col = (0, 220, 0) if st == "OK" else ((0, 0, 255) if st == "ALERT" else (0, 200, 255))
                        tag = f"ID {mid:02d}: {st}"
                    elif mid in self.confirmed_markers:
                        col = (0, 255, 255)
                        tag = f"ID {mid:02d}: SCANNING..."
                    else:
                        col = (255, 200, 0)
                        tag = f"ID {mid:02d}"
                    cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

            # Top status HUD bar
            cv2.rectangle(vis, (0, 0), (w, 34), (25, 25, 25), -1)
            ok_n = sum(1 for r in self.shelf_status.values() if r["status"] == "OK")
            al_n = sum(1 for r in self.shelf_status.values() if r["status"] == "ALERT")
            q_n = self.snapshot_queue.qsize()
            hud = f"ArUco: {len(self.confirmed_markers)}/{len(self.expected_markers)} | DINO Lights -> OK:{ok_n} ALERT:{al_n} (queue:{q_n})"
            cv2.putText(vis, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

            if self.annot_pub.get_subscription_count() > 0:
                out_msg = Image()
                out_msg.header = image.header
                out_msg.height = h
                out_msg.width = w
                out_msg.encoding = "bgr8"
                out_msg.step = w * 3
                out_msg.data = vis.tobytes()
                self.annot_pub.publish(out_msg)
            if self.show_camera_window:
                cv2.imshow("Fra2mo P1 Inspection Camera (ArUco + Async DINO)", vis)
                cv2.waitKey(1)

    def set_pose(self, header, pose, values):
        header.frame_id = "map"
        header.stamp = self.get_clock().now().to_msg()
        pose.position.x = float(values["x"])
        pose.position.y = float(values["y"])
        yaw = float(values["yaw"])
        pose.orientation.z = sin(yaw / 2)
        pose.orientation.w = cos(yaw / 2)

    def wait_active(self, client, name):
        if not client.wait_for_service(timeout_sec=15):
            raise RuntimeError(f"{name} lifecycle service unavailable")
        deadline = monotonic() + 35
        while monotonic() < deadline:
            state = client.call_async(GetState.Request())
            if not self.wait_for(state.done, 3):
                raise RuntimeError(f"{name} lifecycle request timed out")
            if state.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
                return
            rclpy.spin_once(self, timeout_sec=0.1)
        raise RuntimeError(f"{name} did not activate")

    def localize(self):
        self.wait_active(self.amcl_state, "AMCL")
        self.wait_for(lambda: self.get_clock().now().nanoseconds > 0 and self.initial_pub.get_subscription_count() > 0, 10)
        initial = PoseWithCovarianceStamped()
        self.set_pose(initial.header, initial.pose.pose, self.initial)
        initial.pose.covariance[0] = initial.pose.covariance[7] = 0.01
        initial.pose.covariance[35] = 0.03
        point = initial.pose.pose.position
        self.localized = None
        self.initial_pub.publish(initial)
        if not self.wait_for(lambda: self.localized is not None
                             and hypot(self.localized.x - point.x, self.localized.y - point.y) < 0.20, 20):
            raise RuntimeError("AMCL did not confirm the starting pose")
        self.get_logger().info(f"AMCL pose confirmed at ({self.localized.x:.3f}, {self.localized.y:.3f})")

    def navigate(self, target, label="goal", timeout=75):
        self.wait_active(self.smoother_state, "Nav2 velocity smoother")
        if not self.action.wait_for_server(timeout_sec=20):
            raise RuntimeError("NavigateToPose unavailable")
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        self.set_pose(goal.pose.header, goal.pose.pose, target)
        self.navigating = True
        try:
            response = self.action.send_goal_async(goal)
            if not self.wait_for(response.done, 10) or not response.result().accepted:
                self.get_logger().warning(f"Nav2 rejected goal '{label}'")
                return False
            handle = response.result()
            result = handle.get_result_async()
            if not self.wait_for(result.done, timeout):
                cancel = handle.cancel_goal_async()
                self.wait_for(cancel.done, 3)
                self.get_logger().warning(f"Navigation timed out for '{label}'")
                return False
            if result.result().status != GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().warning(
                    f"Navigation failed for '{label}' with status {result.result().status}"
                )
                return False
            self.get_logger().info(f"Reached waypoint '{label}'")
            return True
        finally:
            self.navigating = False
            self.drive.publish(Twist())

    def run(self):
        self.wait_active(self.mask_state, "Keepout mask server")
        self.wait_active(self.filter_info_state, "Costmap filter info server")
        self.localize()
        self.detecting = True
        try:
            for station in self.stations:
                name = station.get("name", "waypoint")
                self.navigate(station, label=name)
            if self.return_pose is not None:
                if not self.navigate(self.return_pose, label="return_pose"):
                    raise RuntimeError("Failed to return to P1 waiting pose")
                self.get_logger().info("Returned to P1 corridor in front of ArUco 13")
        finally:
            self.detecting = False

        confirmed = sorted(self.confirmed_markers)
        missed = sorted(self.expected_markers - self.confirmed_markers)
        if self.enable_dino_lights:
            # Wait briefly for any remaining queued shelf snapshots to finish classifying
            deadline = monotonic() + 25.0
            while not self.snapshot_queue.empty() and monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)
            self.snapshot_queue.join()
            ok_ids = sorted(m for m, r in self.shelf_status.items() if r["status"] == "OK")
            alert_ids = sorted(m for m, r in self.shelf_status.items() if r["status"] == "ALERT")
            unk_ids = sorted(m for m in confirmed if self.shelf_status.get(m, {}).get("status", "UNKNOWN") == "UNKNOWN")
            self.get_logger().info(
                f"Shelf-light inventory (Grounding DINO): OK(GREEN)={ok_ids}, ALERT(RED)={alert_ids}, UNKNOWN={unk_ids}"
            )
            Path("/tmp/p1_inventory_report.json").write_text(json.dumps({
                "confirmed_markers": confirmed,
                "missed_markers": missed,
                "ok_shelves": ok_ids,
                "alert_shelves": alert_ids,
                "unknown_shelves": unk_ids,
                "details": {str(k): v for k, v in sorted(self.shelf_status.items())},
            }, indent=2))
        self.get_logger().info(
            f"Inspection summary: {len(confirmed)}/{len(self.expected_markers)} markers detected: {confirmed}"
        )
        if missed:
            self.get_logger().warning(f"Missed markers: {missed}")


def main():
    cv2.setNumThreads(1)
    rclpy.init()
    node = None
    try:
        node = Inspection()
        node.run()
        return 0
    except (RuntimeError, ValueError) as error:
        if node is None:
            print(error)
        else:
            node.get_logger().error(str(error))
        return 1
    finally:
        if node is not None:
            node.shutdown_worker()
            node.drive.publish(Twist())
            if node.show_camera_window:
                cv2.destroyAllWindows()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
