#!/usr/bin/env python3
"""Asynchronous markerless gate-stripe vision node powered by Grounding DINO-Tiny.

Strictly isolated from iiwa ROS state and Gazebo privileged state: receives ONLY
Fra2mo D435 RGB images and an activation flag (/gate_vision/active), and publishes
temporally filtered RED / GREEN / UNKNOWN on /gate_vision/state.
"""

import json
import os
import subprocess
import threading
from collections import deque
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String


class GateStripeVision(Node):
    def __init__(self):
        super().__init__("gate_stripe_vision")
        self.prompt = self.declare_parameter("prompt", "red floor marking. green floor marking.").value
        self.consistency_n = int(self.declare_parameter("consistency_frames", 2).value)
        self.stale_timeout_s = float(self.declare_parameter("stale_timeout_s", 15.0).value)
        self.min_period_s = float(self.declare_parameter("min_period_s", 0.5).value)
        self.active = bool(self.declare_parameter("start_active", False).value)

        self.lock = threading.Lock()
        self.latest_bgr = None
        self.latest_img_stamp = 0.0
        self.history = deque(maxlen=self.consistency_n)
        self.current_state = "UNKNOWN"
        self.last_infer_stamp = 0.0
        self.stop_event = threading.Event()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, "/gate_vision/state", latched)
        self.debug_pub = self.create_publisher(String, "/gate_vision/debug", 10)
        self.state_pub.publish(String(data="UNKNOWN"))

        self.create_subscription(Image, "/fra2mo/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Bool, "/gate_vision/active", self.on_active, latched)
        self.create_timer(0.5, self.check_stale)

        # Spawn persistent Grounding DINO-Tiny worker inside /opt/gdino_venv (loaded once).
        venv_python = os.environ.get("GDINO_VENV", "/opt/gdino_venv") + "/bin/python"
        worker_script = str(Path(get_package_prefix("iiwa_platform_description"))
                            / "lib" / "iiwa_platform_description" / "gdino_worker.py")
        env = os.environ.copy()
        env["GDINO_PROMPT"] = self.prompt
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
            f"Grounding DINO-Tiny ready in {info.get('load_s')}s (prompt='{self.prompt}', active={self.active})"
        )

        self.thread = threading.Thread(target=self.infer_loop, daemon=True)
        self.thread.start()

    def on_active(self, msg):
        with self.lock:
            self.active = bool(msg.data)
            self.history.clear()
            if not self.active:
                self._publish_state("UNKNOWN")
        self.get_logger().info(f"Gate vision active={self.active}")

    def on_image(self, msg):
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        frame = data[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else frame.copy()
        with self.lock:
            self.latest_bgr = bgr
            self.latest_img_stamp = monotonic()

    def _publish_state(self, state):
        if state != self.current_state:
            self.current_state = state
            self.get_logger().info(f"Gate visual state -> {state}")
        self.state_pub.publish(String(data=self.current_state))

    def check_stale(self):
        with self.lock:
            if not self.active:
                return
            now = monotonic()
            if self.last_infer_stamp > 0.0 and (now - self.last_infer_stamp > self.stale_timeout_s
                                                or now - self.latest_img_stamp > self.stale_timeout_s):
                self.history.clear()
                self._publish_state("UNKNOWN")

    def infer_loop(self):
        tmp_in = "/tmp/gdino_live_in.png"
        tmp_ann = "/tmp/gdino_live_latest.png"
        while not self.stop_event.is_set() and rclpy.ok():
            with self.lock:
                active = self.active
                frame = None if self.latest_bgr is None else self.latest_bgr.copy()
                age = monotonic() - self.latest_img_stamp if self.latest_img_stamp > 0 else 999.0
            if not active or frame is None or age > self.stale_timeout_s:
                sleep(0.15)
                continue

            t0 = monotonic()
            cv2.imwrite(tmp_in, frame)
            req = json.dumps({"image_path": tmp_in, "annotate_path": tmp_ann, "prompt": self.prompt})
            try:
                self.worker.stdin.write(req + "\n")
                self.worker.stdin.flush()
                out_line = self.worker.stdout.readline().strip()
                res = json.loads(out_line) if out_line else {"state": "UNKNOWN"}
            except Exception as exc:
                self.get_logger().error(f"Worker error: {exc}")
                res = {"state": "UNKNOWN"}

            raw_state = res.get("state", "UNKNOWN")
            with self.lock:
                if not self.active:
                    continue
                self.last_infer_stamp = monotonic()
                if raw_state in ("RED", "GREEN"):
                    self.history.append(raw_state)
                else:
                    self.history.clear()
                if len(self.history) == self.consistency_n and len(set(self.history)) == 1:
                    filtered = self.history[0]
                else:
                    filtered = "UNKNOWN"
                self._publish_state(filtered)

            res["filtered_state"] = filtered
            self.debug_pub.publish(String(data=json.dumps(res)))
            elapsed = monotonic() - t0
            if elapsed < self.min_period_s:
                sleep(self.min_period_s - elapsed)

    def shutdown_worker(self):
        self.stop_event.set()
        if self.worker and self.worker.poll() is None:
            try:
                self.worker.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.worker.stdin.flush()
                self.worker.wait(timeout=3.0)
            except Exception:
                self.worker.kill()


def main():
    cv2.setNumThreads(1)
    rclpy.init()
    node = GateStripeVision()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_worker()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
