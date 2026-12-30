#!/usr/bin/env python3
"""Vision-guided P1 bridge: transition between P1 platform and east corridor via ArUco 13 and ArUco 12."""

from collections import deque
from math import atan2, cos, sin
from time import monotonic

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


def wrap(angle):
    return atan2(sin(angle), cos(angle))


class P1Bridge(Node):
    def __init__(self):
        super().__init__("fra2mo_p1_bridge")
        self.mode = self.declare_parameter("mode", "to_corridor").value
        if self.mode not in ("to_corridor", "to_platform"):
            raise ValueError(f"Unsupported mode '{self.mode}'; use 'to_corridor' or 'to_platform'")

        # ArUco 13 (east wall) and ArUco 12 (iiwa platform bracket)
        self.wall_id = int(self.declare_parameter("wall_marker_id", 13).value)
        self.wall_size = float(self.declare_parameter("wall_marker_size_m", 0.054).value)
        self.platform_id = int(self.declare_parameter("platform_marker_id", 12).value)
        self.platform_size = float(self.declare_parameter("platform_marker_size_m", 0.045).value)

        # Target camera-to-marker distances (camera is +0.114 m ahead of base_footprint)
        # Wall marker at x=0.4215 -> base at x=0.00 -> camera at x=0.114 -> dist = 0.3075 m
        self.corridor_dist = float(self.declare_parameter("corridor_wall_dist_m", 0.308).value)
        # Backing off east wall (x_room=+0.423) onto P1 platform center axis (x_room=-0.640):
        # camera is +0.114 m ahead of base_footprint -> exact tz = 0.423 - (-0.640 + 0.114) = 0.949 m.
        self.landing_back_dist = float(self.declare_parameter("landing_wall_dist_m", 0.94).value)
        # Platform boarding target (same as fra2mo_boarding: marker_to_center 0.234 - camera_x 0.114 = 0.120 m)
        self.platform_dist = float(self.declare_parameter("platform_target_dist_m", 0.120).value)

        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.DetectorParameters_create()
        self.detector.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector.adaptiveThreshConstant = 4

        self.calibration = None
        self.rover_yaw = None
        self.latest_markers = {}  # id -> (stamp_mono, tx_right, tz_forward, heading_rad)
        self.drive = self.create_publisher(Twist, "/fra2mo/cmd_vel", 10)
        self.create_subscription(CameraInfo, "/fra2mo/camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/fra2mo/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/fra2mo/odom", self.on_odom, qos_profile_sensor_data)

    def on_info(self, msg):
        if msg.k[0] > 0 and msg.k[4] > 0:
            self.calibration = (np.reshape(msg.k, (3, 3)), np.array(msg.d))

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        self.rover_yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def on_image(self, image):
        if self.calibration is None or image.encoding not in ("rgb8", "bgr8"):
            return
        data = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
        pixels = data[:, :image.width * 3].reshape(image.height, image.width, 3)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY if image.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.detector)
        if ids is None:
            return
        now = monotonic()
        cam_k, cam_d = self.calibration
        for idx, mid in enumerate(ids.flatten().tolist()):
            if mid == self.wall_id:
                half = self.wall_size / 2.0
            elif mid == self.platform_id:
                half = self.platform_size / 2.0
            else:
                continue
            obj_pts = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj_pts, corners[idx][0].astype(np.float64), cam_k, cam_d, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok and tvec[2, 0] > 0.03:
                normal = cv2.Rodrigues(rvec)[0][:, 2]
                heading = atan2(float(normal[0]), float(-normal[2])) if normal[2] < -0.5 else 0.0
                self.latest_markers[mid] = (now, float(tvec[0, 0]), float(tvec[2, 0]), heading)

    def get_marker(self, marker_id, max_age=0.5):
        item = self.latest_markers.get(marker_id)
        if item is None or monotonic() - item[0] > max_age:
            return None
        return item[1], item[2]  # tx_right, tz_forward

    def get_marker_pose(self, marker_id, max_age=0.5):
        item = self.latest_markers.get(marker_id)
        if item is None or monotonic() - item[0] > max_age:
            return None
        return item[1], item[2], item[3]  # tx_right, tz_forward, heading_rad

    def stop(self):
        for _ in range(5):
            self.drive.publish(Twist())
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_ready(self, timeout=15.0):
        deadline = monotonic() + timeout
        while rclpy.ok() and monotonic() < deadline:
            if self.calibration is not None and self.rover_yaw is not None:
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        raise RuntimeError("Camera calibration or odometry unavailable")

    def rotate_until_marker(self, marker_id, angular_vel=0.45, timeout=35.0):
        self.get_logger().info(f"Rotating to acquire ArUco {marker_id}...")
        seen_frames = 0
        deadline = monotonic() + timeout
        while rclpy.ok() and monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            obs = self.get_marker(marker_id, max_age=0.3)
            if obs is not None:
                tx, tz = obs
                seen_frames += 1
                # Center marker horizontally before exiting spin
                if seen_frames >= 3 and abs(tx) < 0.05 * max(tz, 0.3):
                    self.stop()
                    self.get_logger().info(f"Acquired ArUco {marker_id} at z={tz:.3f} m, tx={tx:+.3f} m")
                    return
                cmd = Twist()
                cmd.angular.z = max(-0.30, min(0.30, -1.8 * atan2(tx, tz)))
                self.drive.publish(cmd)
            else:
                seen_frames = 0
                cmd = Twist()
                cmd.angular.z = angular_vel
                self.drive.publish(cmd)
        self.stop()
        raise RuntimeError(f"Timed out rotating to acquire ArUco {marker_id}")

    def approach_marker(self, marker_id, target_dist, max_speed=0.06, tol=0.012, timeout=60.0):
        self.get_logger().info(f"Approaching ArUco {marker_id} to z={target_dist:.3f} m...")
        in_goal = 0
        lost_since = None
        deadline = monotonic() + timeout
        while rclpy.ok() and monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            obs = self.get_marker(marker_id, max_age=0.5)
            if obs is None:
                self.drive.publish(Twist())
                if lost_since is None:
                    lost_since = monotonic()
                elif monotonic() - lost_since > 6.0:
                    self.stop()
                    raise RuntimeError(f"Lost ArUco {marker_id} during approach")
                continue
            lost_since = None
            tx, tz = obs
            err_z = tz - target_dist
            bearing = atan2(tx, tz)
            if abs(err_z) <= tol and abs(tx) <= 0.025:
                in_goal += 1
                self.drive.publish(Twist())
                if in_goal >= 5:
                    self.stop()
                    self.get_logger().info(f"Reached ArUco {marker_id} target: z={tz:.3f} m, tx={tx:+.3f} m")
                    return
                continue
            in_goal = 0
            cmd = Twist()
            cmd.linear.x = max(-0.025, min(max_speed, 0.45 * err_z))
            cmd.angular.z = max(-0.28, min(0.28, -1.6 * bearing))
            self.drive.publish(cmd)
        self.stop()
        raise RuntimeError(f"Timed out approaching ArUco {marker_id}")

    def reverse_from_marker(self, marker_id, target_dist, speed=0.06, timeout=45.0):
        self.get_logger().info(f"Reversing from ArUco {marker_id} to z={target_dist:.3f} m...")
        hold_yaw = None
        in_goal = 0
        lost_since = None
        deadline = monotonic() + timeout
        while rclpy.ok() and monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            obs = self.get_marker_pose(marker_id, max_age=0.5)
            if obs is None:
                self.drive.publish(Twist())
                if lost_since is None:
                    lost_since = monotonic()
                elif monotonic() - lost_since > 6.0:
                    self.stop()
                    raise RuntimeError(f"Lost ArUco {marker_id} while reversing")
                continue
            lost_since = None
            tx, tz, heading = obs
            if hold_yaw is None:
                # Lock wall-perpendicular yaw from ArUco 3D normal so we reverse strictly straight
                hold_yaw = wrap(self.rover_yaw + heading)
                self.get_logger().info(f"Locked wall-normal yaw (heading offset={heading:+.3f} rad)")
            if tz >= target_dist:
                in_goal += 1
                self.drive.publish(Twist())
                if in_goal >= 5:
                    self.stop()
                    self.get_logger().info(f"Reversed to P1 landing: z={tz:.3f} m from ArUco {marker_id}")
                    return
                continue
            in_goal = 0
            cmd = Twist()
            cmd.linear.x = -min(speed, max(0.025, 0.4 * (target_dist - tz)))
            yaw_err = wrap(hold_yaw - self.rover_yaw)
            cmd.angular.z = max(-0.22, min(0.22, 1.8 * yaw_err))
            self.drive.publish(cmd)
        self.stop()
        raise RuntimeError(f"Timed out reversing from ArUco {marker_id}")

    def run(self):
        self.wait_ready()
        if self.mode == "to_corridor":
            # After reverse disembark at P1 (facing platform), spin clockwise 90 deg to ArUco 13 and approach east wall
            self.rotate_until_marker(self.wall_id, angular_vel=-0.45)
            self.approach_marker(self.wall_id, self.corridor_dist, max_speed=0.07, tol=0.015)
            self.get_logger().info("P1 -> corridor transition complete (facing ArUco 13)")
        else:
            # From return_pose facing ArUco 13, back onto P1 landing and spin to face ArUco 12.
            # Final 3D normal-aligned boarding onto the platform is handled by fra2mo_boarding.py.
            if self.get_marker(self.wall_id, max_age=1.0) is None:
                self.rotate_until_marker(self.wall_id)
            self.reverse_from_marker(self.wall_id, self.landing_back_dist, speed=0.06)
            self.rotate_until_marker(self.platform_id)
            self.get_logger().info("Corridor -> P1 landing aligned with ArUco 12 (ready for fra2mo_boarding)")


def main():
    cv2.setNumThreads(1)
    rclpy.init()
    node = None
    try:
        node = P1Bridge()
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
            node.stop()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
