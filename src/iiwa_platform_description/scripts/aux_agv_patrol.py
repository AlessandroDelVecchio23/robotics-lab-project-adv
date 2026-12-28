#!/usr/bin/env python3
"""Simple cyclic back-and-forth motion for the two auxiliary P0 warehouse AGVs."""

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock


class AuxAgvPatrol(Node):
    def __init__(self):
        super().__init__("aux_agv_patrol")
        self.pub1 = self.create_publisher(Twist, "/aux_agv_1/cmd_vel", 10)
        self.pub2 = self.create_publisher(Twist, "/aux_agv_2/cmd_vel", 10)
        # Private clock topic bridged from Gazebo so cycle timing is exact in sim time
        # without colliding with Nav2/SLAM /clock.
        self.sim_time = None
        self.t0 = None
        self.create_subscription(Clock, "/aux_agv/clock", self.on_clock, qos_profile_sensor_data)
        self.create_timer(0.05, self.step)

        # AGV 1 (amber): L-shaped patrol between yellow station (-1.85, -1.01) and p1_landing (-1.25, -0.15)
        # Body +X points along room +Y; body -Y points along room +X (toward p1_landing).
        self.agv1_speed = 0.150
        self.agv1_leg1 = 5.73   # 0.86 m along room +Y: (-1.85, -1.01) -> (-1.85, -0.15)
        self.agv1_leg2 = 4.00   # 0.60 m along room +X: (-1.85, -0.15) -> (-1.25, -0.15)
        self.agv1_pause = 1.5

        # AGV 2 (blue): straight patrol along bottom wall x=-3.00 from y=-1.01 to y=+1.70 (2.71 m @ 0.17 m/s = 15.94 s)
        self.agv2_speed = 0.170
        self.agv2_move = 15.94
        self.agv2_pause = 1.5

    def on_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        self.sim_time = t
        if self.t0 is None:
            self.t0 = t

    @staticmethod
    def cyclic_vel(elapsed, speed, move_dur, pause_dur):
        period = 2.0 * (move_dur + pause_dur)
        phase = elapsed % period
        if phase < move_dur:
            return speed
        if phase < move_dur + pause_dur:
            return 0.0
        if phase < 2.0 * move_dur + pause_dur:
            return -speed
        return 0.0

    @staticmethod
    def cyclic_l_vel(elapsed, speed, leg1, leg2, pause):
        period = 2.0 * (leg1 + leg2 + pause)
        p = elapsed % period
        if p < leg1:
            return speed, 0.0
        p -= leg1
        if p < leg2:
            return 0.0, -speed
        p -= leg2
        if p < pause:
            return 0.0, 0.0
        p -= pause
        if p < leg2:
            return 0.0, speed
        p -= leg2
        if p < leg1:
            return -speed, 0.0
        return 0.0, 0.0

    def step(self):
        if self.sim_time is None or self.t0 is None:
            return
        elapsed = self.sim_time - self.t0
        t1 = Twist()
        t1.linear.x, t1.linear.y = self.cyclic_l_vel(
            elapsed, self.agv1_speed, self.agv1_leg1, self.agv1_leg2, self.agv1_pause
        )
        self.pub1.publish(t1)

        t2 = Twist()
        t2.linear.x = self.cyclic_vel(elapsed, self.agv2_speed, self.agv2_move, self.agv2_pause)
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
