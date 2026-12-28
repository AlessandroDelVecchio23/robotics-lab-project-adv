#!/usr/bin/env python3
"""Generate the P0–P1 transfer by differential IK and offline null-space optimization."""

import argparse
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from scipy.spatial.transform import Rotation


DT = 0.01
ALPHA = 1600
CLIK_GAIN = 10
EPSILON = 1e-5
MARGIN = 0.05
LIMITS = np.array([320, 320, 176, 176, 110, 40, 40])
JOINT_NAMES = [f"joint_a{i}" for i in range(1, 8)]
BRANCH_HINT = np.array([1.036, -1.998, -1.594, .829, .857, .505, -.579])
IDENTITY = np.eye(7)


def xyz(text):
    return np.fromstring(text, sep=" ")


def origin(element):
    return (xyz(element.get("xyz", "0 0 0")),
            Rotation.from_euler("xyz", xyz(element.get("rpy", "0 0 0"))).as_matrix())


class Model:
    def __init__(self, urdf):
        self.robot = ET.fromstring(urdf)
        self.links = {link.get("name"): link for link in self.robot.findall("link")}
        self.by_child = {j.find("child").get("link"): j for j in self.robot.findall("joint")}
        self.chain = []
        child = "platform_center"
        while child in self.by_child:
            joint = self.by_child[child]
            self.chain.append((child, joint))
            child = joint.find("parent").get("link")
        self.base = child
        self.chain.reverse()
        actuated = [j for _, j in self.chain if j.get("type") == "revolute"]
        if [j.get("name") for j in actuated] != JOINT_NAMES:
            raise ValueError("Expected the seven iiwa revolute joints")
        self.axes = np.array([xyz(j.find("axis").get("xyz")) for j in actuated])
        self.steps = [(child, *origin(j.find("origin")), j.get("type") == "revolute")
                      for child, j in self.chain]
        limits = [j.find("limit") for j in actuated]
        self.lower = np.array([float(l.get("lower")) for l in limits])
        self.upper = np.array([float(l.get("upper")) for l in limits])
        self.velocity = np.array([float(l.get("velocity")) for l in limits])
        self.inertials = []
        for child, _ in self.chain:
            inertial = self.links[child].find("inertial")
            if inertial is not None:
                com, _ = origin(inertial.find("origin"))
                self.inertials.append((child, com, float(inertial.find("mass").get("value"))))

    def frames(self, q):
        position = np.zeros(3)
        rotation = np.eye(3)
        rotations = Rotation.from_rotvec(self.axes * q[:, None]).as_matrix()
        axes = []
        pivots = []
        frames = {self.base: (position, rotation, 0)}
        for child, offset, fixed_rotation, moves in self.steps:
            position = position + rotation @ offset
            rotation = rotation @ fixed_rotation
            if moves:
                index = len(axes)
                pivots.append(position)
                axes.append(rotation @ self.axes[index])
                rotation = rotation @ rotations[index]
            frames[child] = (position, rotation, len(axes))
        return frames, np.array(axes), np.array(pivots)

    def kinematics(self, q):
        frames, axes, pivots = self.frames(q)
        position, rotation, _ = frames["platform_center"]
        jacobian = np.vstack((np.cross(axes, position - pivots).T, axes.T))
        return position, rotation, jacobian

    def gravity(self, q, payload_mass, payload_com=None):
        frames, axes, pivots = self.frames(q)
        torque = np.zeros(7)
        com = np.zeros(3) if payload_com is None else payload_com
        for link, com, mass in [*self.inertials, ("platform_center", com, payload_mass)]:
            position, rotation, count = frames[link]
            lever = position + rotation @ com - pivots[:count]
            torque[:count] += 9.81 * mass * np.cross(axes[:count], lever)[:, 2]
        return torque


def pose_error(target, actual):
    return np.r_[target[0] - actual[0],
                 Rotation.from_matrix(target[1] @ actual[1].T).as_rotvec()]


def decomposition(jacobian):
    u, singular, vh = np.linalg.svd(jacobian)
    if singular[-1] < 1e-5:
        raise ValueError(f"Near-singular Jacobian: σmin={singular[-1]:.3g}")
    return (vh[:6].T / singular) @ u.T, vh[-1], singular[-1]


def project_pose(model, q, target):
    for _ in range(10):
        actual = model.kinematics(q)
        error = pose_error(target, actual)
        if np.linalg.norm(error) < 1e-12:
            return q
        q = q + decomposition(actual[2])[0] @ error
    raise ValueError("Could not project the initial point onto the P0 pose")


def initial_configuration(model, original):
    target = model.kinematics(original)
    q = original.copy()
    direction = BRANCH_HINT - original
    # Follow the known branch only. Reproject each 0.01 rad tangent step.
    for _ in range(220):
        _, tangent, _ = decomposition(model.kinematics(q)[2])
        direction = tangent if np.dot(tangent, direction) > 0 else -tangent
        q = project_pose(model, q + DT * direction, target)
    if np.linalg.norm(q - BRANCH_HINT) > 0.02:
        raise ValueError(f"Initial point did not reach the documented branch: {q}")
    return q


def objective(model, q, payload_com=None):
    _, rotation, jacobian = model.kinematics(q)
    vertical_jacobian = jacobian[2]
    if payload_com is not None:
        lever = rotation @ payload_com
        vertical_jacobian = vertical_jacobian + np.cross(jacobian[3:].T, lever)[:, 2]
    load_sensitivity = vertical_jacobian / LIMITS
    return 0.5 * (load_sensitivity @ load_sensitivity)


def null_interval(model, q, primary, tangent):
    lower, upper = -np.inf, np.inf
    minimum = (model.lower + MARGIN - q) / DT - primary
    maximum = (model.upper - MARGIN - q) / DT - primary
    for direction, lo, hi in zip(tangent, minimum, maximum):
        if abs(direction) < 1e-10:
            if lo > 0 or hi < 0:
                raise ValueError("The primary task violates the joint margin")
        else:
            bounds = sorted((lo / direction, hi / direction))
            lower, upper = max(lower, bounds[0]), min(upper, bounds[1])
    if lower > upper:
        raise ValueError("No feasible null-space velocity within joint limits")
    return lower, upper


def desired_samples(model, original):
    points = np.array([original["p0"], *[p["positions"] for p in original["waypoints"]]])
    times = np.array([0, *[p["time_from_start_s"] for p in original["waypoints"]]])
    samples = np.linspace(0, times[-1], round(times[-1] / DT) + 1)
    result = []
    for t in samples:
        segment = min(np.searchsorted(times, t, side="right") - 1, len(times) - 2)
        duration = times[segment + 1] - times[segment]
        phase = (t - times[segment]) / duration
        delta = points[segment + 1] - points[segment]
        original_q = points[segment] + delta * (3 * phase**2 - 2 * phase**3)
        original_dq = delta * (6 * phase * (1 - phase) / duration)
        target = model.kinematics(original_q)
        result.append((t, target, target[2] @ original_dq))
    return result


def generate(model, original, payload_mass, *, seed=None, references=None, validate=None,
             report=True, payload_com=None):
    references = desired_samples(model, original) if references is None else references
    q = initial_configuration(model, np.array(original["p0"])) if seed is None else seed.copy()
    rows = []
    min_singular = np.inf
    for index, (t, target, twist) in enumerate(references):
        if validate is not None:
            validate(t, q)
        actual = model.kinematics(q)
        inverse, tangent, singular = decomposition(actual[2])
        min_singular = min(min_singular, singular)
        error = pose_error(target, actual)
        primary = inverse @ (twist + CLIK_GAIN * error)
        gradient = np.array([(objective(model, q + EPSILON * d, payload_com)
                              - objective(model, q - EPSILON * d, payload_com)) / (2 * EPSILON)
                             for d in IDENTITY])
        coefficient = -ALPHA * (tangent @ gradient)
        if index < len(references) - 1:
            coefficient = np.clip(coefficient, *null_interval(model, q, primary, tangent))
        velocity = primary + tangent * coefficient
        if np.any(np.abs(velocity) > model.velocity):
            raise ValueError(f"{t:.2f} s: joint velocity limit")
        if np.any(q < model.lower + MARGIN - 1e-8) or np.any(q > model.upper - MARGIN + 1e-8):
            raise ValueError(f"{t:.2f} s: joint position margin")
        tilt = np.degrees(np.arccos(np.clip(actual[1][2, 2], -1, 1)))
        rows.append(np.r_[t, q, velocity, model.gravity(q, payload_mass, payload_com),
                          objective(model, q, payload_com),
                          np.linalg.norm(error[:3]), np.linalg.norm(error[3:]), tilt])
        if index < len(references) - 1:
            q = q + DT * velocity
    data = np.array(rows)
    margin = np.minimum(data[:, 1:8] - model.lower, model.upper - data[:, 1:8]).min()
    speed = np.max(np.abs(data[:, 8:15]), axis=0)
    if margin < MARGIN - 1e-8 or np.any(speed > model.velocity):
        raise ValueError("Joint position or velocity bounds violated")
    if report:
        print(f"{len(data)} samples, joint margin {margin:.6f} rad, "
              f"max velocity {speed.max():.6f} rad/s, σmin {min_singular:.6f}")
        print(f"Cartesian errors: {data[:, 23].max()*1000:.6f} mm, "
              f"{np.degrees(data[:, 24].max()):.6f} deg")
        torque = np.max(np.abs(data[:, 15:22]), axis=0)
        print("Peak gravity torque (N m):", np.round(torque, 3),
              f"max utilization {np.max(torque / LIMITS)*100:.2f}%")
        print("Endpoint joint speeds (rad/s):", np.abs(data[[0, -1], 8:15]).max(axis=1))
    return data


def package_urdf(package):
    course = Path(get_package_share_directory("iiwa_description"))
    return subprocess.check_output([
        "xacro", str(package / "urdf/iiwa_with_platform.urdf.xacro"), "use_sim:=true",
        f"base_frame_file:={course / 'config/base_frame.yaml'}",
        f"initial_positions_file:={course / 'config/initial_positions.yaml'}",
    ], text=True)


def save_trajectory(data, output, initial_positions):
    waypoints = [{"time_from_start_s": round(row[0], 2), "positions": row[1:8].tolist(),
                  "velocities": row[8:15].tolist()} for row in data]
    # Keep one sample per line to make this dense trajectory easy to inspect and diff.
    with output.open("w") as stream:
        stream.write("# Generated offline by generate_iiwa_transfer.py\n")
        stream.write(f"p0: {waypoints[0]['positions']}\nwaypoints:\n")
        for point in waypoints:
            stream.write(f"  - {{time_from_start_s: {point['time_from_start_s']:.2f}, "
                         f"positions: {point['positions']}, velocities: {point['velocities']}}}\n")
    initial_positions.write_text(yaml.safe_dump({
        "initial_positions": dict(zip(JOINT_NAMES, waypoints[0]["positions"]))
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--urdf", type=Path, help="Expanded iiwa URDF; defaults to the project Xacro")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-positions", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--payload-mass", type=float, default=10.1,
                        help="Centered payload mass for static validation only")
    args = parser.parse_args()
    package = Path(get_package_share_directory("iiwa_platform_description"))
    source = args.source or package / "config/iiwa_transfer_trajectory.yaml"
    model = Model(args.urdf.read_text() if args.urdf else package_urdf(package))
    data = generate(model, yaml.safe_load(source.read_text()), args.payload_mass)

    save_trajectory(data, args.output, args.initial_positions)
    if args.diagnostics:
        header = ",".join(["t", *[f"q{i}" for i in range(1, 8)], *[f"dq{i}" for i in range(1, 8)],
                           *[f"tau{i}" for i in range(1, 8)],
                           "G", "position_error", "orientation_error", "tilt_deg"])
        np.savetxt(args.diagnostics, data, delimiter=",", header=header, comments="")
    if args.reference_csv:
        reference = np.loadtxt(args.reference_csv, delimiter=",", skiprows=1)
        if reference.shape != data.shape or not np.allclose(reference[:, 0], data[:, 0]):
            raise ValueError("The reference CSV uses a different time grid")
        difference = data[:, 1:8] - reference[:, 1:8]
        print(f"CSV comparison (all samples): max |Δq| {np.max(abs(difference)):.8g} rad; "
              f"RMS Δq {np.sqrt(np.mean(difference**2)):.8g} rad; "
              f"max |Δdq| {np.max(abs(data[:, 8:15] - reference[:, 8:15])):.8g} rad/s")


if __name__ == "__main__":
    main()
