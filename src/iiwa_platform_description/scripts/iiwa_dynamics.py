#!/usr/bin/env python3
"""Exact Recursive Newton-Euler Algorithm (RNEA, Sect. 5.7.2) for KUKA iiwa + platform.

Loads kinematic chain, link masses, centers of mass, and inertia tensors directly
from the expanded URDF (iiwa_with_platform.urdf.xacro) with zero extra dependencies
beyond numpy and scipy.
"""

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory
from scipy.spatial.transform import Rotation

JOINT_NAMES = [f"joint_a{i}" for i in range(1, 8)]
TORQUE_LIMITS = np.array([320.0, 320.0, 176.0, 176.0, 110.0, 40.0, 40.0])


def _xyz(text):
    return np.fromstring(text, sep=" ", dtype=np.float64)


def _rot_axis(ax, angle):
    """Exact Rodrigues rotation matrix about unit axis ax by angle (rad)."""
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1.0 - c
    x, y, z = ax[0], ax[1], ax[2]
    return np.array([
        [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def _origin(element):
    if element is None:
        return np.zeros(3), np.eye(3)
    p = _xyz(element.get("xyz", "0 0 0"))
    r = Rotation.from_euler("xyz", _xyz(element.get("rpy", "0 0 0"))).as_matrix()
    return p, r


def _inertia_matrix(inertial_el, r_inert):
    el = inertial_el.find("inertia")
    if el is None:
        return np.zeros((3, 3))
    ixx = float(el.get("ixx", 0.0))
    ixy = float(el.get("ixy", 0.0))
    ixz = float(el.get("ixz", 0.0))
    iyy = float(el.get("iyy", 0.0))
    iyz = float(el.get("iyz", 0.0))
    izz = float(el.get("izz", 0.0))
    mat = np.array([
        [ixx, ixy, ixz],
        [ixy, iyy, iyz],
        [ixz, iyz, izz],
    ], dtype=np.float64)
    # Express inertia tensor in the link frame (about CoM)
    return r_inert @ mat @ r_inert.T


def expand_iiwa_urdf():
    pkg = Path(get_package_share_directory("iiwa_platform_description"))
    xacro_file = pkg / "urdf" / "iiwa_with_platform.urdf.xacro"
    return subprocess.check_output(["xacro", str(xacro_file)], text=True)


class IiwaDynamics:
    """Serial-chain kinematics and exact RNEA inverse dynamics for iiwa + platform."""

    def __init__(self, urdf_xml=None):
        if urdf_xml is None:
            urdf_xml = expand_iiwa_urdf()
        root = ET.fromstring(urdf_xml)
        links = {el.get("name"): el for el in root.findall("link")}
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}

        # Walk chain from platform_center back to root
        chain = []
        child = "platform_center"
        while child in by_child:
            j = by_child[child]
            chain.append((child, j))
            child = j.find("parent").get("link")
        chain.reverse()
        self.base_link = child

        # Build step list (each step is either a fixed joint or one of the 7 revolute joints)
        self.steps = []
        rev_idx = 0
        for link_name, joint in chain:
            p, r_fix = _origin(joint.find("origin"))
            is_rev = joint.get("type") == "revolute"
            axis = _xyz(joint.find("axis").get("xyz")) if is_rev else np.zeros(3)
            if is_rev:
                if joint.get("name") != JOINT_NAMES[rev_idx]:
                    raise ValueError(f"Unexpected joint order: {joint.get('name')}")
                j_idx = rev_idx
                rev_idx += 1
            else:
                j_idx = -1

            inertial = links[link_name].find("inertial")
            if inertial is not None:
                mass = float(inertial.find("mass").get("value"))
                com, r_in = _origin(inertial.find("origin"))
                I_com = _inertia_matrix(inertial, r_in)
            else:
                mass = 0.0
                com = np.zeros(3)
                I_com = np.zeros((3, 3))

            self.steps.append({
                "name": link_name,
                "p": p,
                "R_fix": r_fix,
                "is_rev": is_rev,
                "j_idx": j_idx,
                "axis": axis,
                "mass": mass,
                "com": com,
                "I_com": I_com,
            })

        if rev_idx != 7:
            raise ValueError(f"Expected 7 revolute joints, found {rev_idx}")

    def rnea(self, q, dq, ddq, gravity_z=-9.81, payload_mass=0.0, payload_com=None):
        """Compute tau = M(q)*ddq + C(q,dq)*dq + g(q) via Recursive Newton-Euler (Sect. 5.7.2).

        All link velocities, accelerations, forces, and moments are expressed in each
        link's own local frame (standard Luh-Walker-Paul / Siciliano formulation).
        """
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        ddq = np.asarray(ddq, dtype=np.float64)

        n_steps = len(self.steps)
        R_list = [None] * n_steps      # rotation from parent frame to link i frame (R_{i-1,i})
        w_list = [None] * n_steps      # angular velocity in frame i
        dw_list = [None] * n_steps     # angular acceleration in frame i
        a_list = [None] * n_steps      # linear acceleration of origin i in frame i
        ac_list = [None] * n_steps     # linear acceleration of CoM i in frame i

        # Base frame (world/base) initial conditions: upward fictitious acceleration -g_0
        w_prev = np.zeros(3)
        dw_prev = np.zeros(3)
        a_prev = np.array([0.0, 0.0, -gravity_z], dtype=np.float64)

        # ---- Forward recursion ----
        for i, st in enumerate(self.steps):
            p = st["p"]
            if st["is_rev"]:
                k = st["j_idx"]
                ax = st["axis"]
                R_q = _rot_axis(ax, q[k])
                R = st["R_fix"] @ R_q
                Rt = R.T
                w_p = Rt @ w_prev
                dw_p = Rt @ dw_prev
                w = w_p + ax * dq[k]
                dw = dw_p + np.cross(w_p, ax * dq[k]) + ax * ddq[k]
                a_orig = Rt @ (a_prev + np.cross(dw_prev, p) + np.cross(w_prev, np.cross(w_prev, p)))
            else:
                R = st["R_fix"]
                Rt = R.T
                w = Rt @ w_prev
                dw = Rt @ dw_prev
                a_orig = Rt @ (a_prev + np.cross(dw_prev, p) + np.cross(w_prev, np.cross(w_prev, p)))

            c = st["com"]
            ac = a_orig + np.cross(dw, c) + np.cross(w, np.cross(w, c))

            R_list[i] = R
            w_list[i] = w
            dw_list[i] = dw
            a_list[i] = a_orig
            ac_list[i] = ac
            w_prev, dw_prev, a_prev = w, dw, a_orig

        # ---- Backward recursion ----
        f_next = np.zeros(3)
        mu_next = np.zeros(3)
        tau = np.zeros(7, dtype=np.float64)
        p_com = np.zeros(3) if payload_com is None else np.asarray(payload_com, dtype=np.float64)

        for i in range(n_steps - 1, -1, -1):
            st = self.steps[i]
            w = w_list[i]
            dw = dw_list[i]
            c = st["com"]
            m = st["mass"]
            I = st["I_com"]

            # Inertial wrench of link i about origin i
            F = m * ac_list[i]
            N_com = I @ dw + np.cross(w, I @ w)
            # Add optional point-mass payload attached at platform_center
            if st["name"] == "platform_center" and payload_mass != 0.0:
                ac_p = a_list[i] + np.cross(dw, p_com) + np.cross(w, np.cross(w, p_com))
                F_p = payload_mass * ac_p
                F = F + F_p
                N_extra = np.cross(p_com, F_p)
            else:
                N_extra = np.zeros(3)

            if i < n_steps - 1:
                R_next = R_list[i + 1]
                p_next = self.steps[i + 1]["p"]
                f_from_child = R_next @ f_next
                mu_from_child = R_next @ mu_next + np.cross(p_next, f_from_child)
            else:
                f_from_child = np.zeros(3)
                mu_from_child = np.zeros(3)

            f_i = F + f_from_child
            mu_i = N_com + np.cross(c, m * ac_list[i]) + N_extra + mu_from_child

            if st["is_rev"]:
                tau[st["j_idx"]] = float(np.dot(mu_i, st["axis"]))

            f_next = f_i
            mu_next = mu_i

        return tau

    def rnea_slotine_li(
        self,
        q,
        dq,
        dqr,
        ddqr,
        gravity_z=-9.81,
        payload_mass=0.0,
        payload_com=None,
        return_payload_regressor=False,
    ):
        """Exact modified RNEA (Slotine-Li / Garofalo-Ott) for Sect. 6.4.4 Eq. (6.59).

        Computes tau = M(q)*ddqr + C(q, dq)*dqr + g(q) with the exact split-velocity
        Coriolis/centrifugal matrix C(q, dq) such that dM/dt - 2*C is skew-symmetric.
        When return_payload_regressor=True, returns (tau_nom, Y_p) where
        tau(m_p) = tau_nom + Y_p * m_p (exact 7x1 regressor for payload mass).
        """
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        dqr = np.asarray(dqr, dtype=np.float64)
        ddqr = np.asarray(ddqr, dtype=np.float64)

        n_steps = len(self.steps)
        R_list = [None] * n_steps
        w_list = [None] * n_steps       # actual angular velocity in frame i
        wr_list = [None] * n_steps      # reference angular velocity in frame i
        dwr_list = [None] * n_steps     # reference angular acceleration in frame i
        ar_list = [None] * n_steps      # reference linear acceleration of origin i
        acr_list = [None] * n_steps     # reference linear acceleration of CoM i

        w_prev = np.zeros(3)
        wr_prev = np.zeros(3)
        dwr_prev = np.zeros(3)
        ar_prev = np.array([0.0, 0.0, -gravity_z], dtype=np.float64)

        # ---- Forward recursion ----
        for i, st in enumerate(self.steps):
            p = st["p"]
            if st["is_rev"]:
                k = st["j_idx"]
                ax = st["axis"]
                R_q = _rot_axis(ax, q[k])
                R = st["R_fix"] @ R_q
                Rt = R.T
                w_p = Rt @ w_prev
                wr_p = Rt @ wr_prev
                dwr_p = Rt @ dwr_prev
                w = w_p + ax * dq[k]
                wr = wr_p + ax * dqr[k]
                dwr = dwr_p + np.cross(w_p, ax * dqr[k]) + ax * ddqr[k]
                ar_orig = Rt @ (
                    ar_prev + np.cross(dwr_prev, p) + np.cross(wr_prev, np.cross(w_prev, p))
                )
            else:
                R = st["R_fix"]
                Rt = R.T
                w = Rt @ w_prev
                wr = Rt @ wr_prev
                dwr = Rt @ dwr_prev
                ar_orig = Rt @ (
                    ar_prev + np.cross(dwr_prev, p) + np.cross(wr_prev, np.cross(w_prev, p))
                )

            c = st["com"]
            acr = ar_orig + np.cross(dwr, c) + np.cross(wr, np.cross(w, c))

            R_list[i] = R
            w_list[i] = w
            wr_list[i] = wr
            dwr_list[i] = dwr
            ar_list[i] = ar_orig
            acr_list[i] = acr
            w_prev, wr_prev, dwr_prev, ar_prev = w, wr, dwr, ar_orig

        # ---- Backward recursion ----
        f_next = np.zeros(3)
        mu_next = np.zeros(3)
        tau = np.zeros(7, dtype=np.float64)

        fp_next = np.zeros(3)
        mup_next = np.zeros(3)
        Y_p = np.zeros(7, dtype=np.float64)
        p_com = np.zeros(3) if payload_com is None else np.asarray(payload_com, dtype=np.float64)

        for i in range(n_steps - 1, -1, -1):
            st = self.steps[i]
            w = w_list[i]
            wr = wr_list[i]
            dwr = dwr_list[i]
            c = st["com"]
            m = st["mass"]
            I = st["I_com"]

            F = m * acr_list[i]
            # Exact skew-symmetric gyroscopic torque:
            # N_com = I*dwr + 0.5*(w x (I*wr) - I*(w x wr) - (I*w) x wr)
            Iw = I @ w
            Iwr = I @ wr
            N_com = I @ dwr + 0.5 * (
                np.cross(w, Iwr) - I @ np.cross(w, wr) - np.cross(Iw, wr)
            )

            # Unit-mass payload acceleration at platform_center
            if st["name"] == "platform_center":
                ac_p = ar_list[i] + np.cross(dwr, p_com) + np.cross(wr, np.cross(w, p_com))
                F_p1 = ac_p
                N_p1 = np.cross(p_com, ac_p)
            else:
                F_p1 = np.zeros(3)
                N_p1 = np.zeros(3)

            if not return_payload_regressor and payload_mass != 0.0 and st["name"] == "platform_center":
                F = F + payload_mass * F_p1
                N_extra = payload_mass * N_p1
            else:
                N_extra = np.zeros(3)

            if i < n_steps - 1:
                R_next = R_list[i + 1]
                p_next = self.steps[i + 1]["p"]
                f_from_child = R_next @ f_next
                mu_from_child = R_next @ mu_next + np.cross(p_next, f_from_child)
                if return_payload_regressor:
                    fp_from_child = R_next @ fp_next
                    mup_from_child = R_next @ mup_next + np.cross(p_next, fp_from_child)
            else:
                f_from_child = np.zeros(3)
                mu_from_child = np.zeros(3)
                fp_from_child = np.zeros(3)
                mup_from_child = np.zeros(3)

            f_i = F + f_from_child
            mu_i = N_com + np.cross(c, m * acr_list[i]) + N_extra + mu_from_child

            if st["is_rev"]:
                tau[st["j_idx"]] = float(np.dot(mu_i, st["axis"]))

            f_next = f_i
            mu_next = mu_i

            if return_payload_regressor:
                fp_i = F_p1 + fp_from_child
                mup_i = N_p1 + mup_from_child
                if st["is_rev"]:
                    Y_p[st["j_idx"]] = float(np.dot(mup_i, st["axis"]))
                fp_next = fp_i
                mup_next = mup_i

        if return_payload_regressor:
            return tau, Y_p
        return tau

    def rnea_slotine_li_3p(self, q, dq, dqr, ddqr, gravity_z=-9.81, payload_z=0.05):
        """Exact modified RNEA returning (tau_nom, Y_p3) for 3-parameter payload adaptation.

        Parameter vector: rho = [m_p, m_p*c_x, m_p*c_y]^T in platform_center frame
        (fixed nominal height payload_z above the deck).
        tau(rho) = tau_nom + Y_p3 @ rho, exact for all gravity and linear inertial forces.
        """
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        dqr = np.asarray(dqr, dtype=np.float64)
        ddqr = np.asarray(ddqr, dtype=np.float64)

        n_steps = len(self.steps)
        R_list = [None] * n_steps
        w_list = [None] * n_steps
        wr_list = [None] * n_steps
        dwr_list = [None] * n_steps
        ar_list = [None] * n_steps
        acr_list = [None] * n_steps

        w_prev = np.zeros(3)
        wr_prev = np.zeros(3)
        dwr_prev = np.zeros(3)
        ar_prev = np.array([0.0, 0.0, -gravity_z], dtype=np.float64)

        for i, st in enumerate(self.steps):
            p = st["p"]
            if st["is_rev"]:
                k = st["j_idx"]
                ax = st["axis"]
                R = st["R_fix"] @ _rot_axis(ax, q[k])
                Rt = R.T
                w_p = Rt @ w_prev
                wr_p = Rt @ wr_prev
                dwr_p = Rt @ dwr_prev
                w = w_p + ax * dq[k]
                wr = wr_p + ax * dqr[k]
                dwr = dwr_p + np.cross(w_p, ax * dqr[k]) + ax * ddqr[k]
                ar_orig = Rt @ (
                    ar_prev + np.cross(dwr_prev, p) + np.cross(wr_prev, np.cross(w_prev, p))
                )
            else:
                R = st["R_fix"]
                Rt = R.T
                w = Rt @ w_prev
                wr = Rt @ wr_prev
                dwr = Rt @ dwr_prev
                ar_orig = Rt @ (
                    ar_prev + np.cross(dwr_prev, p) + np.cross(wr_prev, np.cross(w_prev, p))
                )

            c = st["com"]
            acr = ar_orig + np.cross(dwr, c) + np.cross(wr, np.cross(w, c))
            R_list[i], w_list[i], wr_list[i], dwr_list[i], ar_list[i], acr_list[i] = (
                R, w, wr, dwr, ar_orig, acr
            )
            w_prev, wr_prev, dwr_prev, ar_prev = w, wr, dwr, ar_orig

        f_next = np.zeros(3)
        mu_next = np.zeros(3)
        tau = np.zeros(7, dtype=np.float64)

        fp_next = np.zeros((3, 3), dtype=np.float64)
        mup_next = np.zeros((3, 3), dtype=np.float64)
        Y_p3 = np.zeros((7, 3), dtype=np.float64)
        p0 = np.array([0.0, 0.0, payload_z], dtype=np.float64)
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ey = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        for i in range(n_steps - 1, -1, -1):
            st = self.steps[i]
            w, wr, dwr = w_list[i], wr_list[i], dwr_list[i]
            c, m, I = st["com"], st["mass"], st["I_com"]

            F = m * acr_list[i]
            Iw = I @ w
            Iwr = I @ wr
            N_com = I @ dwr + 0.5 * (
                np.cross(w, Iwr) - I @ np.cross(w, wr) - np.cross(Iw, wr)
            )

            F_reg = np.zeros((3, 3), dtype=np.float64)
            N_reg = np.zeros((3, 3), dtype=np.float64)
            if st["name"] == "platform_center":
                ar = ar_list[i]
                # Col 0: unit mass m_p at nominal p0 = [0, 0, payload_z]
                ac0 = ar + np.cross(dwr, p0) + np.cross(wr, np.cross(w, p0))
                F_reg[:, 0] = ac0
                N_reg[:, 0] = np.cross(p0, ac0)
                # Col 1: first static moment m_p * c_x along +x
                F_reg[:, 1] = np.cross(dwr, ex) + np.cross(wr, np.cross(w, ex))
                N_reg[:, 1] = np.cross(ex, ar)
                # Col 2: first static moment m_p * c_y along +y
                F_reg[:, 2] = np.cross(dwr, ey) + np.cross(wr, np.cross(w, ey))
                N_reg[:, 2] = np.cross(ey, ar)

            if i < n_steps - 1:
                R_next = R_list[i + 1]
                p_next = self.steps[i + 1]["p"]
                f_from_child = R_next @ f_next
                mu_from_child = R_next @ mu_next + np.cross(p_next, f_from_child)
                fp_from_child = R_next @ fp_next
                mup_from_child = R_next @ mup_next + np.cross(p_next[:, None], fp_from_child, axis=0)
            else:
                f_from_child = np.zeros(3)
                mu_from_child = np.zeros(3)
                fp_from_child = np.zeros((3, 3))
                mup_from_child = np.zeros((3, 3))

            f_i = F + f_from_child
            mu_i = N_com + np.cross(c, m * acr_list[i]) + mu_from_child
            fp_i = F_reg + fp_from_child
            mup_i = N_reg + mup_from_child

            if st["is_rev"]:
                ax = st["axis"]
                tau[st["j_idx"]] = float(np.dot(mu_i, ax))
                Y_p3[st["j_idx"], :] = ax @ mup_i

            f_next, mu_next = f_i, mu_i
            fp_next, mup_next = fp_i, mup_i

        return tau, Y_p3

    def inertia_matrix(self, q, payload_mass=0.0):
        """Extract exact 7x7 inertia matrix M(q) via 7 zero-gravity RNEA calls."""
        M = np.zeros((7, 7), dtype=np.float64)
        zeros = np.zeros(7)
        for j in range(7):
            e_j = np.zeros(7)
            e_j[j] = 1.0
            M[:, j] = self.rnea(q, zeros, e_j, gravity_z=0.0, payload_mass=payload_mass)
        return M

    def platform_pose(self, q):
        """Return (position, rotation_matrix) of platform_center in base frame."""
        pos = np.zeros(3)
        rot = np.eye(3)
        for st in self.steps:
            pos = pos + rot @ st["p"]
            if st["is_rev"]:
                R_q = _rot_axis(st["axis"], q[st["j_idx"]])
                rot = rot @ st["R_fix"] @ R_q
            else:
                rot = rot @ st["R_fix"]
        return pos, rot


def _self_test():
    import time
    from generate_iiwa_transfer import Model

    urdf = expand_iiwa_urdf()
    dyn = IiwaDynamics(urdf)
    ref = Model(urdf)

    rng = np.random.default_rng(42)
    max_g_err = 0.0
    max_sym_err = 0.0
    min_eig = 1e9
    for _ in range(10):
        q = rng.uniform(-1.2, 1.2, size=7)
        for mp in (0.0, 10.0):
            g_rnea = dyn.rnea(q, np.zeros(7), np.zeros(7), payload_mass=mp)
            g_ref = ref.gravity(q, mp)
            max_g_err = max(max_g_err, float(np.max(np.abs(g_rnea - g_ref))))
            M = dyn.inertia_matrix(q, payload_mass=mp)
            max_sym_err = max(max_sym_err, float(np.max(np.abs(M - M.T))))
            min_eig = min(min_eig, float(np.min(np.linalg.eigvalsh(M))))

    # Slotine-Li RNEA verification: consistency, exact dM/dt - 2C skew-symmetry, and payload regressor linearity
    max_sl_err = 0.0
    max_skew_err = 0.0
    max_reg_err = 0.0
    eps = 1e-6
    p_com = np.array([0.0, 0.0, 0.05])
    for _ in range(5):
        q = rng.uniform(-1.0, 1.0, size=7)
        dq = rng.uniform(-0.8, 0.8, size=7)
        dqr = rng.uniform(-0.8, 0.8, size=7)
        ddqr = rng.uniform(-0.8, 0.8, size=7)
        for mp in (0.0, 10.0):
            t_std = dyn.rnea(q, dq, ddqr, payload_mass=mp, payload_com=p_com)
            t_sl = dyn.rnea_slotine_li(q, dq, dq, ddqr, payload_mass=mp, payload_com=p_com)
            max_sl_err = max(max_sl_err, float(np.max(np.abs(t_std - t_sl))))

            # Extract C(q, dq) column by column via rnea_slotine_li(q, dq, e_j, 0, g=0)
            C = np.zeros((7, 7))
            for j in range(7):
                ej = np.zeros(7)
                ej[j] = 1.0
                C[:, j] = dyn.rnea_slotine_li(q, dq, ej, np.zeros(7), gravity_z=0.0, payload_mass=mp)
            M_plus = dyn.inertia_matrix(q + eps * dq, payload_mass=mp)
            M_minus = dyn.inertia_matrix(q - eps * dq, payload_mass=mp)
            dM = (M_plus - M_minus) / (2.0 * eps)
            N = dM - 2.0 * C
            max_skew_err = max(max_skew_err, float(np.max(np.abs(N + N.T))))

        tau_nom, Y_p = dyn.rnea_slotine_li(q, dq, dqr, ddqr, payload_com=p_com, return_payload_regressor=True)
        tau_10 = dyn.rnea_slotine_li(q, dq, dqr, ddqr, payload_mass=10.0, payload_com=p_com)
        max_reg_err = max(max_reg_err, float(np.max(np.abs((tau_nom + 10.0 * Y_p) - tau_10))))

    # 3-parameter regressor gravity exactness check for arbitrary (m_p, cx, cy)
    max_reg3_err = 0.0
    for _ in range(5):
        q = rng.uniform(-1.0, 1.0, size=7)
        cx, cy = float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15))
        mp = 10.0
        t_nom3, Y_p3 = dyn.rnea_slotine_li_3p(q, np.zeros(7), np.zeros(7), np.zeros(7), payload_z=0.05)
        t_ref3 = dyn.rnea(q, np.zeros(7), np.zeros(7), payload_mass=mp, payload_com=np.array([cx, cy, 0.05]))
        rho3 = np.array([mp, mp * cx, mp * cy])
        max_reg3_err = max(max_reg3_err, float(np.max(np.abs((t_nom3 + Y_p3 @ rho3) - t_ref3))))

    # Speed benchmark
    q_test = np.array([0.33, -1.64, 0.67, 0.83, -0.37, 0.75, -1.98])
    dq_test = np.full(7, 0.1)
    ddq_test = np.full(7, 0.2)
    t0 = time.perf_counter()
    for _ in range(500):
        dyn.rnea_slotine_li(q_test, dq_test, dq_test, ddq_test, payload_com=p_com, return_payload_regressor=True)
    us = (time.perf_counter() - t0) / 500.0 * 1e6

    print("RNEA & Slotine-Li self-test PASSED:")
    print(f"  max |g_rnea - g_ref|      = {max_g_err:.3e} Nm")
    print(f"  max |M - M^T|             = {max_sym_err:.3e} kg*m^2")
    print(f"  min eig(M)                = {min_eig:.4e} (> 0 PD)")
    print(f"  max |rnea_sl - rnea|      = {max_sl_err:.3e} Nm")
    print(f"  max |(dM-2C) + (dM-2C)^T| = {max_skew_err:.3e}")
    print(f"  max |tau_nom+10*Yp - tau| = {max_reg_err:.3e} Nm")
    print(f"  max |3p gravity reg err|  = {max_reg3_err:.3e} Nm")
    print(f"  avg Slotine-Li call time  = {us:.1f} us ({1e6/us:.0f} Hz max)")
    assert max_g_err < 1e-9, f"Gravity mismatch: {max_g_err}"
    assert max_sym_err < 1e-10, f"Inertia not symmetric: {max_sym_err}"
    assert min_eig > 0.0, f"Inertia not positive definite: {min_eig}"
    assert max_sl_err < 1e-11, f"Slotine-Li consistency mismatch: {max_sl_err}"
    assert max_skew_err < 1e-7, f"dM - 2C not skew-symmetric: {max_skew_err}"
    assert max_reg_err < 1e-11, f"Regressor linearity mismatch: {max_reg_err}"
    assert max_reg3_err < 1e-11, f"3p regressor mismatch: {max_reg3_err}"


if __name__ == "__main__":
    _self_test()
