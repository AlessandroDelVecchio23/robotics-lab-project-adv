#!/usr/bin/env python3
"""Transfer a stationary rover from P0 to P1 using the iiwa trajectory action."""

import json
import math
import subprocess
from pathlib import Path
from threading import Event, Lock
from time import monotonic, sleep

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from iiwa_platform_description.action import TransferLevel
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient, ActionServer, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint

STRIPE_WORLD_X = -0.137690
STRIPE_WORLD_Y = -0.781067
STRIPE_WORLD_YAW = 0.600000
STRIPE_Z_VISIBLE = 0.002
STRIPE_Z_HIDDEN = -0.020


JOINTS = [f"joint_a{index}" for index in range(1, 8)]


class TransferServer(Node):
    def __init__(self):
        super().__init__("iiwa_transfer_server")
        config = Path(get_package_share_directory("iiwa_platform_description")) / "config"
        filename = self.declare_parameter(
            "trajectory_file", str(config / "iiwa_transfer_trajectory.yaml")
        ).value
        with Path(filename).open() as stream:
            self.plan = yaml.safe_load(stream)
        self.group = ReentrantCallbackGroup()
        self.lock = Lock()
        self.arm = None
        self.rover = None
        self.busy = False
        self.state = "UNKNOWN"
        self.dock_miss_count = 0
        self.boarding_authorized = bool(self.declare_parameter("auto_authorize_at_p0", True).value)
        self.sync_stripe_to_state = bool(self.declare_parameter("sync_stripe_to_state", True).value)
        self.stripe_color = None
        self.state_pub = self.create_publisher(
            String, "/iiwa/platform_state",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.permission_pub = self.create_publisher(String, "/iiwa/boarding_permission", 10)
        self.auth_srv = self.create_service(
            SetBool, "/iiwa/set_boarding_authorization", self.on_set_auth,
            callback_group=self.group,
        )
        self.create_subscription(JointState, "/joint_states", self.on_arm,
                                 qos_profile_sensor_data, callback_group=self.group)
        self.create_subscription(Odometry, "/fra2mo/odom", self.on_rover,
                                 qos_profile_sensor_data, callback_group=self.group)
        trajectory_action = self.declare_parameter(
            "trajectory_action", "/iiwa_arm_trajectory_controller/follow_joint_trajectory"
        ).value
        self.drive_arm = ActionClient(
            self, FollowJointTrajectory, trajectory_action,
            callback_group=self.group,
        )
        self.server = ActionServer(
            self, TransferLevel, "/iiwa/transfer_level", self.execute,
            goal_callback=self.accept, callback_group=self.group,
        )
        self.create_timer(0.2, self.refresh_dock, callback_group=self.group)
        self.state_pub.publish(String(data=self.state))
        if self.sync_stripe_to_state:
            self.set_gazebo_stripe("RED")

    @staticmethod
    def _set_model_z(name, z):
        qz, qw = math.sin(STRIPE_WORLD_YAW / 2.0), math.cos(STRIPE_WORLD_YAW / 2.0)
        req = (f'name: "{name}" position: {{x: {STRIPE_WORLD_X:.6f} y: {STRIPE_WORLD_Y:.6f} z: {z:.6f}}} '
               f'orientation: {{x: 0 y: 0 z: {qz:.6f} w: {qw:.6f}}}')
        subprocess.run(
            ["ign", "service", "-s", "/world/two_level_test/set_pose",
             "--reqtype", "ignition.msgs.Pose", "--reptype", "ignition.msgs.Boolean",
             "--timeout", "1500", "--req", req],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )

    def set_gazebo_stripe(self, color):
        if color == self.stripe_color:
            return
        if color == "GREEN":
            self._set_model_z("gate_stripe_red", STRIPE_Z_HIDDEN)
            self._set_model_z("gate_stripe_green", STRIPE_Z_VISIBLE)
        else:
            self._set_model_z("gate_stripe_green", STRIPE_Z_HIDDEN)
            self._set_model_z("gate_stripe_red", STRIPE_Z_VISIBLE)
        self.stripe_color = color
        self.get_logger().info(f"Gate floor stripe -> {color}")

    def on_set_auth(self, request, response):
        with self.lock:
            self.boarding_authorized = bool(request.data)
            allowed = (not self.busy) and (self.state == "AT_P0") and self.boarding_authorized
        if self.sync_stripe_to_state:
            self.set_gazebo_stripe("GREEN" if allowed else "RED")
        response.success = True
        response.message = f"boarding_authorized={self.boarding_authorized}, allowed={allowed}"
        self.get_logger().info(response.message)
        return response

    def on_arm(self, message):
        if not all(name in message.name for name in JOINTS):
            return
        index = [message.name.index(name) for name in JOINTS]
        with self.lock:
            self.arm = ([message.position[i] for i in index],
                        [message.velocity[i] for i in index], monotonic())

    def on_rover(self, message):
        twist = message.twist.twist
        with self.lock:
            self.rover = (abs(twist.linear.x), abs(twist.angular.z), monotonic())

    def at(self, target, pos_tol=0.055, vel_tol=0.150):
        if self.arm is None:
            return False
        positions, velocities, stamp = self.arm
        return (monotonic() - stamp < 1.5
                and max(abs(actual - desired) for actual, desired in zip(positions, target)) < pos_tol
                and max(map(abs, velocities)) < vel_tol)

    def publish_state(self, state):
        if self.state != state:
            self.state = state
            self.state_pub.publish(String(data=state))

    def refresh_dock(self):
        with self.lock:
            if not self.busy and self.state != "ERROR":
                # Use wider hold hysteresis once docked so 10 kg boarding/disembarking shifts
                # in effort mode do not falsely revoke AT_P0 / AT_P1.
                p0_pos, p0_vel = (0.18, 2.0) if self.state == "AT_P0" else (0.055, 0.150)
                p1_pos, p1_vel = (0.18, 2.0) if self.state == "AT_P1" else (0.055, 0.150)
                if self.at(self.plan["p0"], p0_pos, p0_vel):
                    self.dock_miss_count = 0
                    self.publish_state("AT_P0")
                elif self.at(self.plan["waypoints"][-1]["positions"], p1_pos, p1_vel):
                    self.dock_miss_count = 0
                    self.publish_state("AT_P1")
                elif self.state in ("AT_P0", "AT_P1") and self.dock_miss_count < 2:
                    self.dock_miss_count += 1
                else:
                    self.dock_miss_count = 0
                    self.publish_state("UNKNOWN")
            allowed = (not self.busy) and (self.state == "AT_P0") and self.boarding_authorized
            cur_state = self.state
        self.permission_pub.publish(String(data=json.dumps({
            "allowed": allowed,
            "platform_state": cur_state,
            "stamp": monotonic(),
        })))
        if self.sync_stripe_to_state:
            self.set_gazebo_stripe("GREEN" if allowed else "RED")

    def accept(self, request):
        with self.lock:
            direction = (request.source_level, request.target_level)
            if self.busy or direction not in (("P0", "P1"), ("P1", "P0")):
                return GoalResponse.REJECT
            start_pos = (self.plan["p0"] if direction == ("P0", "P1")
                         else self.plan["waypoints"][-1]["positions"])
            if (not self.at(start_pos) or self.rover is None
                    or monotonic() - self.rover[2] > 1.5
                    or max(self.rover[:2]) > 0.012 or not self.drive_arm.server_is_ready()):
                return GoalResponse.REJECT
            self.busy = True
            return GoalResponse.ACCEPT

    def build_waypoints(self, direction):
        if direction == ("P0", "P1"):
            return self.plan["waypoints"], self.plan["waypoints"][-1]["positions"], "AT_P1"
        wps = self.plan["waypoints"]
        total_time = wps[-1]["time_from_start_s"]
        full = []
        if not wps or wps[0]["time_from_start_s"] > 0.0:
            full.append({
                "positions": self.plan["p0"],
                "velocities": [0.0] * len(JOINTS),
                "time_from_start_s": 0.0,
            })
        full.extend(wps)
        reversed_wps = []
        for wp in reversed(full[:-1]):
            reversed_wps.append({
                "positions": wp["positions"],
                "velocities": [-v for v in wp.get("velocities", [0.0] * len(JOINTS))],
                "time_from_start_s": total_time - wp["time_from_start_s"],
            })
        return reversed_wps, self.plan["p0"], "AT_P0"

    @staticmethod
    def wait_result(future, timeout):
        ready = Event()
        future.add_done_callback(lambda _: ready.set())
        if not ready.wait(timeout):
            raise TimeoutError("iiwa controller response timed out")
        return future.result()

    def execute(self, handle):
        arm_goal = None
        direction = (handle.request.source_level, handle.request.target_level)
        waypoints, target, expected_state = self.build_waypoints(direction)
        final_state = "ERROR"
        message = ""
        try:
            with self.lock:
                self.publish_state("IN_TRANSIT")
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = JOINTS
            for waypoint in waypoints:
                point = JointTrajectoryPoint()
                point.positions = waypoint["positions"]
                point.velocities = waypoint.get("velocities", [0.0] * len(JOINTS))
                timestamp_ns = round(waypoint["time_from_start_s"] * 1_000_000_000)
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(
                    timestamp_ns, 1_000_000_000
                )
                goal.trajectory.points.append(point)

            def feedback(_):
                if handle.is_active:
                    handle.publish_feedback(TransferLevel.Feedback(platform_state="IN_TRANSIT"))

            arm_goal = self.wait_result(self.drive_arm.send_goal_async(goal, feedback_callback=feedback), 8)
            if not arm_goal.accepted:
                raise RuntimeError("The iiwa controller rejected the trajectory")
            outcome = self.wait_result(arm_goal.get_result_async(), 260)
            if outcome.status != GoalStatus.STATUS_SUCCEEDED or outcome.result.error_code:
                raise RuntimeError("The iiwa trajectory did not complete successfully")
            deadline = monotonic() + 5.0
            while True:
                with self.lock:
                    settled = self.at(target)
                if settled:
                    break
                if monotonic() >= deadline:
                    raise RuntimeError(f"The iiwa has not settled at {direction[1]}")
                sleep(0.05)
            final_state = expected_state
            message = f"Transfer {direction[0]} to {direction[1]} complete"
        except (RuntimeError, TimeoutError) as error:
            message = str(error)
            if arm_goal is not None and arm_goal.accepted:
                arm_goal.cancel_goal_async()
        finally:
            with self.lock:
                self.publish_state(final_state)
                self.busy = False

        if final_state == expected_state:
            handle.succeed()
        else:
            handle.abort()
            self.get_logger().error(message)
        return TransferLevel.Result(platform_state=final_state, message=message)


def main():
    rclpy.init()
    node = TransferServer()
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
    main()
