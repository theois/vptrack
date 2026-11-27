"""Rotations, rigid transforms and the coordinate conventions used throughout vptrack.

Conventions (read this before touching anything):

* STAGE frame: right-handed, Z up, metres. Same as OpenTrackIO. +Y is "stage
  forward" (towards your backdrop / LED wall), +X is stage right.
* Camera frames (puck and cine) are stored in the OpenCV convention:
  x right, y down, z forward along the optical axis.
* T_a_b is a 4x4 transform taking points in frame b to frame a
  (so T_stage_puck holds the puck pose in stage coordinates).
"""
from __future__ import annotations

import numpy as np

# Columns pick (right, forward, up) out of an OpenCV camera basis (x, y-down, z-fwd).
CV_TO_RFU = np.array([[1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0],
                      [0.0, 1.0, 0.0]])


def skew(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    z = np.zeros(v.shape[:-1])
    return np.stack([
        np.stack([z, -v[..., 2], v[..., 1]], -1),
        np.stack([v[..., 2], z, -v[..., 0]], -1),
        np.stack([-v[..., 1], v[..., 0], z], -1),
    ], -2)


def rodrigues(r: np.ndarray) -> np.ndarray:
    """Vectorised rotation-vector -> rotation-matrix. (3,) -> (3,3) or (N,3) -> (N,3,3)."""
    r = np.asarray(r, dtype=float)
    single = r.ndim == 1
    r = np.atleast_2d(r)
    th = np.linalg.norm(r, axis=1)
    small = th < 1e-8
    th_s = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th**2 / 6.0, np.sin(th_s) / th_s)
    b = np.where(small, 0.5 - th**2 / 24.0, (1.0 - np.cos(th_s)) / th_s**2)
    K = skew(r)
    R = np.eye(3)[None] + a[:, None, None] * K + b[:, None, None] * (K @ K)
    return R[0] if single else R


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector."""
    import cv2
    rv, _ = cv2.Rodrigues(np.asarray(R, dtype=float))
    return rv.ravel()


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).ravel()
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ptr_to_matrix(pan_deg: float, tilt_deg: float, roll_deg: float) -> np.ndarray:
    """OpenTrackIO rotation: intrinsic Z (pan), X (tilt), Y (roll).

    Returns the camera basis [right, forward, up] (as columns) in stage coords.
    At zero rotation the camera looks along +Y with +X to camera right.
    """
    p, t, r = np.radians([pan_deg, tilt_deg, roll_deg])
    return rot_z(p) @ rot_x(t) @ rot_y(r)


def matrix_to_ptr(M: np.ndarray) -> tuple[float, float, float]:
    """Inverse of ptr_to_matrix. Gimbal lock at tilt = +/-90 deg (looking straight up/down)."""
    tilt = np.arcsin(np.clip(M[2, 1], -1.0, 1.0))
    pan = np.arctan2(-M[0, 1], M[1, 1])
    roll = np.arctan2(-M[2, 0], M[2, 2])
    return tuple(float(x) for x in np.degrees([pan, tilt, roll]))


def cv_camera_to_ptr(R_stage_cam: np.ndarray) -> tuple[float, float, float]:
    """Pan/tilt/roll (OpenTrackIO convention) of an OpenCV-convention camera."""
    return matrix_to_ptr(R_stage_cam @ CV_TO_RFU)


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def matrix_from_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


_AXES = {"+x": (0, 1), "-x": (0, -1), "+y": (1, 1), "-y": (1, -1), "+z": (2, 1), "-z": (2, -1)}


def axis_vector(name: str) -> np.ndarray:
    """'+x', '-y', ... -> unit vector."""
    key = name.strip().lower()
    if key[0] not in "+-":
        key = "+" + key
    idx, sign = _AXES[key]
    v = np.zeros(3)
    v[idx] = sign
    return v
