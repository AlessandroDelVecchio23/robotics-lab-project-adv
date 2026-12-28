#!/usr/bin/env python3
"""Localize Fra2mo at P1, patrol the upper-floor loop while continuously detecting ArUco markers, and return to ArUco 13."""

from math import cos, hypot, sin
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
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
        self.localized = None
        self.navigating = False
        self.detecting = False
        self.marker_counts = {}
        self.confirmed_markers = set()
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.DetectorParameters_create()
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self.on_localized, 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_velocity, 10)
        self.create_subscription(Image, "/fra2mo/camera/image_raw", self.on_image, qos_profile_sensor_data)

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
        if not self.detecting or image.encoding not in ("rgb8", "bgr8"):
            return
        data = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
        pixels = data[:, :image.width * 3].reshape(image.height, image.width, 3)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY if image.encoding == "rgb8"
                            else cv2.COLOR_BGR2GRAY)
        _, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.detector)
        if ids is None:
            return
        for mid in ids.flatten().tolist():
            if self.expected_markers and mid not in self.expected_markers:
                continue
            self.marker_counts[mid] = self.marker_counts.get(mid, 0) + 1
            if self.marker_counts[mid] == 2 and mid not in self.confirmed_markers:
                self.confirmed_markers.add(mid)
                self.get_logger().info(f"Detected ArUco {mid} along the route ({len(self.confirmed_markers)}/{len(self.expected_markers)})")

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
            node.drive.publish(Twist())
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
