#!/usr/bin/env python3
"""Cyclic motion for the two auxiliary P0 warehouse AGVs with proximity safety-stop."""

import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock


class AuxAgvPatrol(Node):
    # Fra2mo spawn in room frame: (-0.620, -1.010), facing -X_room (yaw_room = pi).
    FRA2MO_SPAWN_ROOM_X = -0.620
    FRA2MO_SPAWN_ROOM_Y = -1.010

    def __init__(self):
        super().__init__("aux_agv_patrol")
        self.pub1 = self.create_publisher(Twist, "/aux_agv_1/cmd_vel", 10)
        self.pub2 = self.create_publisher(Twist, "/aux_agv_2/cmd_vel", 10)

        # Safety proximity thresholds (hysteresis) in meters: each AGV pauses when
        # Fra2mo enters its safety zone and resumes from the exact same point once clear.
        self.stop_dist = float(self.declare_parameter("safety_stop_dist_m", 0.55).value)
        self.resume_dist = float(self.declare_parameter("safety_resume_dist_m", 0.65).value)

        # Private clock topic bridged from Gazebo so cycle timing is exact in sim time
        # without colliding with Nav2/SLAM /clock.
        self.last_sim_time = None
        self.create_subscription(Clock, "/aux_agv/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/fra2mo/odom", self.on_fra2mo_odom, qos_profile_sensor_data)
        self.create_timer(0.05, self.step)

        self.fra2mo_room = (self.FRA2MO_SPAWN_ROOM_X, self.FRA2MO_SPAWN_ROOM_Y)

        # AGV 1 (amber): L-shaped patrol between yellow station (-1.85, -1.01) and p1_landing (-1.25, -0.15)
        # Body +X points along room +Y; body -Y points along room +X (toward p1_landing).
        self.agv1_speed = 0.110
        self.agv1_leg1 = 0.86 / self.agv1_speed   # (-1.85, -1.01) -> (-1.85, -0.15)
        self.agv1_leg2 = 0.60 / self.agv1_speed   # (-1.85, -0.15) -> (-1.25, -0.15)
        self.agv1_pause = 1.5
        self.agv1_elapsed = 0.0
        self.agv1_paused = False

        # AGV 2 (blue): straight patrol along bottom wall x=-3.00 from y=-1.01 to y=+1.70 (2.71 m)
        self.agv2_speed = 0.110
        self.agv2_move = 2.71 / self.agv2_speed
        self.agv2_pause = 1.5
        self.agv2_elapsed = 0.0
        self.agv2_paused = False

    def on_fra2mo_odom(self, msg):
        ox = msg.pose.pose.position.x
        oy = msg.pose.pose.position.y
        self.fra2mo_room = (self.FRA2MO_SPAWN_ROOM_X - ox, self.FRA2MO_SPAWN_ROOM_Y - oy)

    def on_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if self.last_sim_time is None:
            self.last_sim_time = t
            return
        dt = max(0.0, min(0.25, t - self.last_sim_time))
        self.last_sim_time = t
        if not self.agv1_paused:
            self.agv1_elapsed += dt
        if not self.agv2_paused:
            self.agv2_elapsed += dt

    def agv1_pose_and_vel(self, elapsed):
        s, l1, l2, pause = self.agv1_speed, self.agv1_leg1, self.agv1_leg2, self.agv1_pause
        period = 2.0 * (l1 + l2 + pause)
        p = elapsed % period
        if p < l1:
            return (-1.85, -1.01 + s * p), (s, 0.0)
        p -= l1
        if p < l2:
            return (-1.85 + s * p, -0.15), (0.0, -s)
        p -= l2
        if p < pause:
            return (-1.25, -0.15), (0.0, 0.0)
        p -= pause
        if p < l2:
            return (-1.25 - s * p, -0.15), (0.0, s)
        p -= l2
        if p < l1:
            return (-1.85, -0.15 - s * p), (-s, 0.0)
        return (-1.85, -1.01), (0.0, 0.0)

    def agv2_pose_and_vel(self, elapsed):
        s, m, pause = self.agv2_speed, self.agv2_move, self.agv2_pause
        period = 2.0 * (m + pause)
        p = elapsed % period
        if p < m:
            return (-3.00, -1.01 + s * p), s
        p -= m
        if p < pause:
            return (-3.00, 1.70), 0.0
        p -= pause
        if p < m:
            return (-3.00, 1.70 - s * p), -s
        return (-3.00, -1.01), 0.0

    def update_safety(self, paused, agv_xy, name):
        dist = math.hypot(self.fra2mo_room[0] - agv_xy[0], self.fra2mo_room[1] - agv_xy[1])
        if not paused and dist < self.stop_dist:
            self.get_logger().info(f"{name} safety-stop (fra2mo dist={dist:.2f} m)")
            return True
        if paused and dist > self.resume_dist:
            self.get_logger().info(f"{name} resuming patrol (fra2mo dist={dist:.2f} m)")
            return False
        return paused

    def step(self):
        if self.last_sim_time is None:
            return

        pos1, (vx1, vy1) = self.agv1_pose_and_vel(self.agv1_elapsed)
        self.agv1_paused = self.update_safety(self.agv1_paused, pos1, "aux_agv_1")
        t1 = Twist()
        if not self.agv1_paused:
            t1.linear.x = vx1
            t1.linear.y = vy1
        self.pub1.publish(t1)

        pos2, vx2 = self.agv2_pose_and_vel(self.agv2_elapsed)
        self.agv2_paused = self.update_safety(self.agv2_paused, pos2, "aux_agv_2")
        t2 = Twist()
        if not self.agv2_paused:
            t2.linear.x = vx2
        self.pub2.publish(t2)


def main():
    rclpy.init()
    node = AuxAgvPatrol()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub1.publish(Twist())
        node.pub2.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
