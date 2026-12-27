#!/usr/bin/env python3
"""Align a rover already near P0 and board using the pose of the docking marker."""

from collections import deque
from math import atan2, cos, sin
from time import monotonic

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from iiwa_platform_description.action import TransferLevel
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String


class Boarding(Node):
    def __init__(self):
        super().__init__("fra2mo_boarding")
        defaults = (
            ("marker_id", 12), ("marker_size_m", 0.045),
            ("marker_to_center_m", 0.234), ("camera_x_m", 0.114),
            ("max_speed_mps", 0.035), ("max_yaw_rate_radps", 0.22),
            ("forward_tolerance_m", 0.009), ("lateral_tolerance_m", 0.020),
            ("heading_tolerance_rad", 0.105), ("image_timeout_s", 0.6),
            ("lost_timeout_s", 10.0), ("run_timeout_s", 130.0),
        )
        self.settings = {key: self.declare_parameter(key, value).value for key, value in defaults}
        half = self.settings["marker_size_m"] / 2
        self.square = np.array([[-half, half, 0], [half, half, 0],
                                [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        self.dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.DetectorParameters_create()
        self.detector.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector.adaptiveThreshConstant = 4
        self.calibration = None
        self.estimates = deque(maxlen=5)
        self.last_seen = None
        self.started = monotonic()
        self.in_goal = 0
        self.result = None
        self.drive = self.create_publisher(Twist, "/fra2mo/cmd_vel", 10)
        self.create_subscription(CameraInfo, "/fra2mo/camera/camera_info", self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, "/fra2mo/camera/image_raw", self.on_image,
                                 qos_profile_sensor_data)
        self.create_timer(0.1, self.check_timeouts)
        self.transfer_on_board = self.declare_parameter("transfer_on_board", False).value
        if self.transfer_on_board:
            self.platform_state = "UNKNOWN"
            self.stopped_since = None
            self.last_odom = None
            self.transfer = ActionClient(self, TransferLevel, "/iiwa/transfer_level")
            self.create_subscription(
                String, "/iiwa/platform_state", self.on_platform_state,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            self.create_subscription(Odometry, "/fra2mo/odom", self.on_odom,
                                     qos_profile_sensor_data)


    def on_platform_state(self, message):
        self.platform_state = message.data

    def on_odom(self, message):
        now = monotonic()
        twist = message.twist.twist
        if self.last_odom is None or now - self.last_odom > 1.5:
            self.stopped_since = None
        self.last_odom = now
        if max(abs(twist.linear.x), abs(twist.angular.z)) > 0.008:
            self.stopped_since = None
        elif self.stopped_since is None:
            self.stopped_since = now

    def hold_until(self, ready, timeout):
        deadline = monotonic() + timeout
        while rclpy.ok() and monotonic() < deadline:
            self.drive.publish(Twist())
            rclpy.spin_once(self, timeout_sec=0.1)
            if ready():
                return True
        return False

    def wait_for_p0(self):
        return self.hold_until(
            lambda: self.platform_state == "AT_P0" and self.transfer.server_is_ready(), 12
        )

    def request_transfer(self):
        def ready():
            now = monotonic()
            return (self.platform_state == "AT_P0" and self.stopped_since is not None
                    and now - self.stopped_since >= 0.5 and now - self.last_odom < 1.5)

        if not self.hold_until(ready, 12):
            self.get_logger().error("P0 or stationary rover could not be confirmed")
            return False
        goal = TransferLevel.Goal(source_level="P0", target_level="P1")
        self.get_logger().info("Rover stopped on board; requesting P0 to P1")
        future = self.transfer.send_goal_async(goal)
        if not self.hold_until(future.done, 8) or not future.result().accepted:
            self.get_logger().error("iiwa did not accept the transfer")
            return False
        future = future.result().get_result_async()
        if not self.hold_until(future.done, 195):
            self.get_logger().error("Transfer did not finish in time")
            return False
        result = future.result()
        if result.status == GoalStatus.STATUS_SUCCEEDED and result.result.platform_state == "AT_P1":
            self.get_logger().info("P1 reached; rover remains stopped on the platform")
            return True
        self.get_logger().error(result.result.message)
        return False

    def on_info(self, message):
        if message.k[0] > 0 and message.k[4] > 0:
            self.calibration = np.reshape(message.k, (3, 3)), np.array(message.d)

    def estimate(self, gray):
        for threshold in (4, 10):
            self.detector.adaptiveThreshConstant = threshold
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary,
                                                       parameters=self.detector)
            if ids is None or self.settings["marker_id"] not in ids:
                continue
            index = list(ids.ravel()).index(self.settings["marker_id"])
            image_points = corners[index].reshape(4, 2).astype(np.float64)
            camera, distortion = self.calibration
            ok, rotation, translation = cv2.solvePnP(
                self.square, image_points, camera, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or translation[2, 0] <= 0:
                continue
            projected, _ = cv2.projectPoints(self.square, rotation, translation, camera, distortion)
            if np.linalg.norm(projected.reshape(4, 2) - image_points, axis=1).max() > 2.5:
                continue

            # Optical (right, down, forward) to base (forward, left, up).
            tx, _, tz = translation.ravel()
            normal = cv2.Rodrigues(rotation)[0][:, 2]
            if normal[2] > -0.5:
                continue
            heading = atan2(normal[0], -normal[2])
            stand_off = self.settings["marker_to_center_m"]
            return np.array([self.settings["camera_x_m"] + tz - stand_off * cos(heading),
                             -tx - stand_off * sin(heading), heading])
        return None

    def on_image(self, message):
        if self.result is not None or self.calibration is None:
            return
        if message.encoding not in ("rgb8", "bgr8"):
            self.finish(False, f"Unsupported encoding {message.encoding}")
            return
        data = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
        frame = data[:, :message.width * 3].reshape(message.height, message.width, 3)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY if message.encoding == "rgb8"
                            else cv2.COLOR_BGR2GRAY)
        estimate = self.estimate(gray)
        if estimate is None:
            self.in_goal = 0
            self.drive.publish(Twist())
            return
        now = monotonic()
        if self.last_seen is None or now - self.last_seen > self.settings["image_timeout_s"]:
            self.estimates.clear()
        if self.last_seen is None:
            self.get_logger().info("Docking marker acquired")
        self.last_seen = now
        self.estimates.append(estimate)
        if len(self.estimates) < 3:
            return
        self.control(*np.median(self.estimates, axis=0))

    def control(self, forward, lateral, heading):
        settings = self.settings
        centered = (abs(forward) <= settings["forward_tolerance_m"]
                    and abs(lateral) <= settings["lateral_tolerance_m"]
                    and abs(heading) <= settings["heading_tolerance_rad"])
        if centered:
            self.drive.publish(Twist())
            self.in_goal += 1
            if self.in_goal >= 5:
                self.finish(True, f"Center reached visually (x={forward:.3f}, y={lateral:.3f} m)")
            return
        self.in_goal = 0
        if forward < -0.018:
            self.finish(False, "Visual target passed")
            return

        command = Twist()
        bearing = atan2(lateral, max(forward, 0.12))
        command.angular.z = float(np.clip(1.6 * bearing + 0.25 * heading,
                                         -settings["max_yaw_rate_radps"], settings["max_yaw_rate_radps"]))
        if abs(bearing) < 0.28 and abs(heading) < 0.30:
            command.linear.x = min(settings["max_speed_mps"], max(0.007, 0.4 * forward))
        self.drive.publish(command)

    def check_timeouts(self):
        if self.result is not None:
            return
        now = monotonic()
        age = now - (self.last_seen if self.last_seen is not None else self.started)
        if age > self.settings["image_timeout_s"]:
            self.drive.publish(Twist())
        if age > self.settings["lost_timeout_s"]:
            self.finish(False, "Docking marker lost")
        elif now - self.started > self.settings["run_timeout_s"]:
            self.finish(False, "Boarding timed out")

    def finish(self, success, message):
        self.drive.publish(Twist())
        self.result = success
        (self.get_logger().info if success else self.get_logger().error)(message)


def main():
    cv2.setNumThreads(1)
    rclpy.init()
    node = Boarding()
    try:
        if node.transfer_on_board and not node.wait_for_p0():
            node.finish(False, "Platform at P0 not confirmed")
        node.started = monotonic()
        while rclpy.ok() and node.result is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        if node.result and node.transfer_on_board:
            node.result = node.request_transfer()
    finally:
        if rclpy.ok():
            node.drive.publish(Twist())
            rclpy.spin_once(node, timeout_sec=0.1)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0 if node.result else 1


if __name__ == "__main__":
    raise SystemExit(main())
