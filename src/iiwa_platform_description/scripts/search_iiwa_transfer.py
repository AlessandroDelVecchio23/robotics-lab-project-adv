#!/usr/bin/env python3
"""Search the P0 redundancy branches and verify the loaded transfer before selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import ctypes
import csv
import itertools
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from ament_index_python.packages import get_package_share_directory
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from generate_iiwa_transfer import (
    BRANCH_HINT, DT, LIMITS, MARGIN, Model, decomposition, desired_samples,
    generate, origin, package_urdf, project_pose, save_trajectory, xyz,
)


CORNERS = np.array(list(itertools.product((-.5, .5), repeat=3)))
RING = np.linspace(0, 2 * np.pi, 24, endpoint=False)
IDENTITY = np.eye(3)


def vertices(geometry):
    box = geometry.find("box")
    if box is not None:
        return CORNERS * xyz(box.get("size") or box.findtext("size"))
    sphere = geometry.find("sphere")
    if sphere is not None:
        radius = float(sphere.get("radius") or sphere.findtext("radius"))
        rings = np.linspace(-np.pi / 2, np.pi / 2, 13)
        sphere = [[np.cos(p)*np.cos(a), np.cos(p)*np.sin(a), np.sin(p)] for p in rings for a in RING]
        # Circumscribed sampling of the analytic sphere.
        return np.array(sphere) * radius / np.cos(np.pi / 24)**2
    cylinder = geometry.find("cylinder")
    if cylinder is not None:
        radius = float(cylinder.get("radius") or cylinder.findtext("radius")) / np.cos(np.pi / 24)
        half = float(cylinder.get("length") or cylinder.findtext("length")) / 2
        return np.concatenate([np.c_[radius*np.cos(RING), radius*np.sin(RING),
                                     np.full(len(RING), z)] for z in (-half, half)])
    mesh = geometry.find("mesh")
    if mesh is None:
        raise ValueError(f"Unknown collision geometry {ET.tostring(geometry)}")
    data = Path(mesh.get("filename").removeprefix("file://")).read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) == 84 + 50*count:
        points = np.array([struct.unpack_from("<9f", data, 96+50*i)
                           for i in range(count)]).reshape(-1, 3)
    else:
        points = np.array([xyz(line.strip()[7:]) for line in data.decode().splitlines()
                           if line.strip().startswith("vertex ")])
    points *= xyz(mesh.get("scale", "1 1 1"))
    return points[ConvexHull(points).vertices]


def compose(parent, child):
    p, r = parent
    cp, cr = child
    return p + r @ cp, r @ cr


def sdf_pose(element):
    value = xyz(element.findtext("pose", "0 0 0 0 0 0"))
    return value[:3], Rotation.from_euler("xyz", value[3:]).as_matrix()


def urdf_pose(element):
    pose = element.find("origin")
    return origin(pose) if pose is not None else (np.zeros(3), IDENTITY)


def rover_model(forward_offset):
    package = Path(get_package_share_directory("ros2_fra2mo"))
    robot = ET.fromstring(subprocess.check_output(
        ["xacro", str(package / "urdf/fra2mo.urdf.xacro"), "load_lidar_sensors_system:=false"],
        text=True,
    ))
    mounts = {j.find("child").get("link"): j for j in robot.findall("joint")}
    # Centered rover, facing across the short dimension as in the loaded test.
    at_deck = (np.array([0., forward_offset, 0.]), Rotation.from_euler("z", np.pi / 2).as_matrix())
    poses = {"base_footprint": at_deck}

    def pose(name):
        if name not in poses:
            joint = mounts[name]
            poses[name] = compose(pose(joint.find("parent").get("link")), urdf_pose(joint))
        return poses[name]

    shapes = []
    mass = 0.0
    first_moment = np.zeros(3)
    for link in robot.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if inertial is not None:
            link_mass = float(inertial.find("mass").get("value"))
            center, _ = compose(pose(name), urdf_pose(inertial))
            mass += link_mass
            first_moment += link_mass * center
        for i, shape in enumerate(link.findall("collision")):
            shapes.append((name, str(i), compose(pose(name), urdf_pose(shape)),
                           vertices(shape.find("geometry"))))
    return shapes, mass, first_moment / mass


class CollisionCheck:
    def __init__(self, model, world, forward_offset=0.):
        self.model = model
        self.temp = tempfile.TemporaryDirectory(prefix="iiwa-collision-")
        library = Path(self.temp.name) / "transfer_collision.so"
        source = Path(__file__).with_name("transfer_collision_check.cpp")
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        "-I/usr/include/bullet", str(source), "-lBulletCollision", "-lLinearMath",
                        "-o", str(library)], check=True)
        self.lib = ctypes.CDLL(str(library))
        floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        self.lib.make_bodies.argtypes = [floats, ints, ctypes.c_int]
        self.lib.make_bodies.restype = ctypes.c_void_p
        self.lib.free_bodies.argtypes = [ctypes.c_void_p]
        self.lib.minimum_distance.argtypes = [
            ctypes.c_void_p, floats, ints, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
        ]
        self.items = []
        arm_names = {f"link_{i}" for i in range(8)}
        for name, link in model.links.items():
            if name in arm_names or name == "platform_center":
                for i, shape in enumerate(link.findall("collision")):
                    self.items.append(("robot", name, shape.get("name", str(i)),
                                       urdf_pose(shape), vertices(shape.find("geometry"))))
        rover_shapes, self.payload_mass, self.payload_com = rover_model(forward_offset)
        for name, label, pose, points in rover_shapes:
            self.items.append(("rover", name, label, pose, points))
        for m in ET.parse(world).find("world").findall("model"):
            for link in m.findall("link"):
                for shape in link.findall("collision"):
                    geom = shape.find("geometry")
                    if geom.find("plane") is not None:
                        # The infinite level plane replaces only the floor for preflight.
                        dim = xyz(geom.findtext("plane/size"))
                        points = CORNERS * np.r_[dim, .2]
                        pose = compose(sdf_pose(m), (np.array([0, 0, -.1]), IDENTITY))
                    else:
                        points = vertices(geom)
                        pose = compose(compose(sdf_pose(m), sdf_pose(link)), sdf_pose(shape))
                    self.items.append(("world", m.get("name"), link.get("name"), pose, points))
        arrays = [item[-1] for item in self.items]
        self.bodies = self.lib.make_bodies(np.concatenate(arrays),
                     np.r_[0, np.cumsum([len(x) for x in arrays])].astype(np.int32), len(arrays))
        pairs = []
        for i,j in itertools.combinations(range(len(self.items)),2):
            a,x,ax,*_ = self.items[i]
            b,y,by,*_ = self.items[j]
            if a==b and a in ("rover","world"):
                continue
            if a==b=="robot":
                if x==y:
                    continue
                if x.startswith("link_") and y.startswith("link_") and abs(int(x[-1])-int(y[-1]))<=1:
                    continue
                if {x,y}=={"link_7","platform_center"} and "bracket_flange" in (ax,by):
                    continue
            if {a,b}=={"rover","robot"}:
                robot_link,label=(x,ax) if a=="robot" else (y,by)
                if robot_link=="platform_center" and label in ("deck","ramp_a","ramp_b"):
                    continue
            if b=="world" and y=="ground_plane" and a=="robot" and x=="link_0":
                continue
            # Close clearance at the two docking surfaces is part of the task.
            docking = b=="world" and (
                (y=="ground_plane" and (a=="rover" or x=="platform_center"))
                or (y=="upper_floor" and by=="p1_landing" and x=="platform_center"))
            pairs.append((i,j,int(not docking)))
        self.pairs=np.array(pairs,dtype=np.int32)
        self.empty_pairs=np.array([p for p in pairs if all(self.items[i][0]!="rover" for i in p[:2])],
                                  dtype=np.int32)
        self.margin=np.inf
        self.nearest=""

    def close(self):
        self.lib.free_bodies(self.bodies)
        self.temp.cleanup()

    def check(self,t,q,loaded=True):
        frames,_,_=self.model.frames(q)
        transforms=[]
        for kind,name,_,local,_ in self.items:
            if kind=="robot":
                pose=compose(frames[name][:2],local)
            elif kind=="rover":
                pose=compose(frames["platform_center"][:2],local)
            else:
                pose=local
            transforms.append(np.r_[pose[0],pose[1].ravel()])
        result=ctypes.c_double(self.margin)
        closest=ctypes.c_int()
        pairs=self.pairs if loaded else self.empty_pairs
        self.lib.minimum_distance(self.bodies,np.array(transforms),pairs,len(pairs),
                                  ctypes.byref(result),ctypes.byref(closest))
        if closest.value<0:
            return
        i,j,_=pairs[closest.value]
        description=" / ".join(":".join(self.items[k][:3]) for k in (i,j))
        if result.value<-.00005:
            raise ValueError(f"{t:.2f} s: {description} ({result.value*1000:.2f} mm)")
        if result.value<self.margin:
            self.margin=result.value
            self.nearest=description


def branches(model, original):
    target=model.kinematics(original)
    paths={0:original}
    for sign in (-1,1):
        q=original.copy()
        direction=sign*(BRANCH_HINT-original)
        for step in range(1,1501):
            try:
                _,tangent,_=decomposition(model.kinematics(q)[2])
                direction=tangent if tangent@direction>0 else -tangent
                q=project_pose(model,q+DT*direction,target)
            except ValueError:
                break
            if np.any(q<model.lower) or np.any(q>model.upper):
                break
            paths[sign*step]=q
    return paths


def evaluate_candidate(key):
    model, original, refs, seeds, check = SEARCH
    check.margin = np.inf
    check.nearest = ""
    start = seeds[key]
    try:
        if np.any(start < model.lower + MARGIN) or np.any(start > model.upper - MARGIN):
            raise ValueError("P0: joint margin")
        check.check(0, start)
        values = generate(model, original, check.payload_mass, seed=start, references=refs,
                          validate=check.check, report=False, payload_com=check.payload_com)
        utilization = float((abs(values[:, 15:22]) / LIMITS).max())
        margin = float(check.margin)
        score = (margin < .010, utilization, -margin)
        row = ["feasible", margin*1000, utilization*100, abs(values[:, 20]).max(),
               values[:, 23].max()*1000, np.degrees(values[:, 24].max()), check.nearest]
        return key, score, row, values
    except ValueError as exc:
        return key, None, ["rejected", "", "", "", "", "", str(exc)], None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--initial-positions",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--diagnostics",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--seed-center", type=float, help="Focus on this signed branch distance in radians")
    parser.add_argument("--rover-offset", type=float, default=0.,
                        help="Forward distance from the deck center in metres")
    parser.add_argument("--baseline", type=Path, help="Existing trajectory for static comparison")
    args=parser.parse_args()
    source=Path(__file__).resolve().parents[1]
    if not (source/"urdf").exists():
        source=Path(get_package_share_directory("iiwa_platform_description"))
    original=yaml.safe_load((source/"config/iiwa_transfer_trajectory.yaml").read_text())
    model=Model(package_urdf(source))
    check=CollisionCheck(model,source/"worlds/two_level_test.sdf",args.rover_offset)
    print(f"Payload {check.payload_mass:.4f} kg, deck-frame CoM {check.payload_com}",flush=True)
    if args.baseline:
        baseline = yaml.safe_load(args.baseline.read_text())
        torque = np.array([model.gravity(np.array(point["positions"]), check.payload_mass,
                                         check.payload_com) for point in baseline["waypoints"]])
        print(f"Baseline static utilization {(abs(torque)/LIMITS).max()*100:.3f}%, "
              f"J6 {abs(torque[:,5]).max():.4f} Nm",flush=True)
    seeds=branches(model,np.array(original["p0"]))
    refs=desired_samples(model,original)
    print(f"Branch limits: {min(seeds)/100:.2f}, +{max(seeds)/100:.2f} rad",flush=True)
    tried={}
    best=None

    global SEARCH
    SEARCH = (model, original, refs, seeds, check)

    def evaluate_batch(keys, stage, writer, stream, pool):
        nonlocal best
        pending = {key for key in keys if key not in tried and key in seeds}
        futures = [pool.submit(evaluate_candidate, key) for key in sorted(pending)]
        for future in as_completed(futures):
            key, score, row, values = future.result()
            tried[key] = score
            writer.writerow([stage, key/100, *row])
            stream.flush()
            if score is not None and (best is None or score < best[0]):
                best = (score, key, values)
                print(f"Best: seed {key/100:+.2f}, use {score[1]*100:.2f}%, "
                      f"clearance {-score[2]*1000:.2f} mm", flush=True)

    try:
        with (args.report.open("w", newline="") as stream,
              ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("fork")) as pool):
            writer = csv.writer(stream)
            writer.writerow(["stage", "seed_rad", "status", "clearance_mm", "peak_utilization_percent",
                             "peak_j6_Nm", "error_mm", "error_deg", "limiting_pair_or_rejection"])
            center = None if args.seed_center is None else round(args.seed_center*100)
            coarse = (range((min(seeds)//25)*25,max(seeds)+1,25) if center is None
                      else range(center-10,center+11,10))
            evaluate_batch(coarse, "coarse", writer, stream, pool)
            candidates = sorted((score,key) for key,score in tried.items() if score is not None)
            print(f"Coarse: {len(candidates)}/{len(tried)} feasible", flush=True)
            keys = [key for _,key in candidates[:3]]
            fine = ({k+d for k in keys for d in range(-20,21,5)} if keys
                    else set(range((min(seeds)//5)*5,max(seeds)+1,5)))
            if center is not None:
                anchor = best[1] if best is not None else center
                fine = range(anchor-5,anchor+6,5)
            evaluate_batch(fine, "fine", writer, stream, pool)
            if best is not None:
                radius = 3 if center is not None else 4
                anchor = best[1]
                evaluate_batch(range(anchor-radius,anchor+radius+1), "fine_0.01", writer, stream, pool)
                if center is not None and abs(best[1] - anchor) == radius:
                    direction = 1 if best[1] > anchor else -1
                    evaluate_batch([best[1] + direction], "fine_0.01", writer, stream, pool)
        if best is None:
            raise SystemExit("No feasible transfer found; trajectory files were not replaced")
        score,key,data=best
        print(f"Selected {key/100:+.2f} rad: utilization {score[1]*100:.2f}%, clearance {-score[2]*1000:.2f} mm.",flush=True)
        save_trajectory(data,args.output,args.initial_positions)
        if args.diagnostics:
            np.savetxt(args.diagnostics,data,delimiter=",")
    finally:
        check.close()


if __name__=="__main__":
    main()
