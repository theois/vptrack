"""A synthetic stage: ceiling tags, a distorted lens, and a puck moving underneath."""
from __future__ import annotations

import cv2
import numpy as np

from vptrack.geometry import make_T, rot_x, rot_y, rot_z
from vptrack.intrinsics import Intrinsics
from vptrack.mapping import ORIGIN_R
from vptrack.tags import Tag, TagMap

# Global Shutter Camera (1456x1088, 3.45um) with a ~2.8 mm C-mount lens and real barrel distortion.
GS_INTR = Intrinsics(np.array([[812.0, 0, 731.0], [0, 812.0, 541.0], [0, 0, 1]]),
                     np.array([-0.31, 0.11, 0.0004, -0.0003, -0.018]), 1456, 1088)


def make_ceiling(seed=0, nx=6, ny=5, spacing=0.9, height=3.4, size=0.2, origin_id=0) -> TagMap:
    """Imperfect ceiling: tags not quite flat, not quite level, not on an exact grid."""
    rng = np.random.default_rng(seed)
    tm = TagMap()
    others = iter(i for i in range(nx * ny + 1) if i != origin_id)
    for j in range(ny):
        for i in range(nx):
            if (i, j) == (2, 2):              # the origin tag gets the cell at stage (0, 0)
                tm.tags[origin_id] = Tag(origin_id, size, ORIGIN_R, np.array([0.0, 0.0, height]))
                continue
            tid = next(others)
            x = (i - 2) * spacing + rng.normal(0, 0.05)
            y = (j - 2) * spacing + rng.normal(0, 0.05)
            z = height + rng.normal(0, 0.03)
            R = ORIGIN_R @ rot_x(np.radians(rng.normal(0, 1.5))) @ rot_y(np.radians(rng.normal(0, 1.5))) \
                @ rot_z(rng.uniform(-np.pi, np.pi))
            tm.tags[tid] = Tag(tid, size, R, np.array([x, y, z]))
    return tm


def puck_pose(x, y, z, yaw_deg, tilt_deg, roll_deg):
    """Puck looking at the ceiling, image top towards +Y when yaw=0; then tilted."""
    R_up = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])   # columns: x_p, y_p, z_p in stage
    R = rot_z(np.radians(yaw_deg)) @ rot_x(np.radians(tilt_deg)) @ rot_y(np.radians(roll_deg)) @ R_up
    return make_T(R, [x, y, z])


def observe(tm: TagMap, T_stage_puck, intr=GS_INTR, noise_px=0.15, rng=None, min_px=18):
    """Project every visible tag through the distorted lens. Returns {id: (4,2)}."""
    rng = rng or np.random.default_rng()
    T_cs = np.linalg.inv(T_stage_puck)
    rv, _ = cv2.Rodrigues(T_cs[:3, :3])
    tv = T_cs[:3, 3]
    out = {}
    for tid, tag in tm.tags.items():
        X = tag.corners
        Xc = X @ T_cs[:3, :3].T + tv
        if np.any(Xc[:, 2] < 0.3):
            continue
        # tag must face the camera
        n = tag.R[:, 2]
        if np.dot(n, T_stage_puck[:3, 3] - tag.t) <= 0:
            continue
        # stay inside the well-modelled part of the lens
        xn = Xc[:, :2] / Xc[:, 2:3]
        if np.any(np.linalg.norm(xn, axis=1) > 0.95):
            continue
        p, _ = cv2.projectPoints(X, rv, tv, intr.K, intr.dist)
        p = p.reshape(4, 2)
        if np.any(p < 2) or np.any(p[:, 0] > intr.width - 3) or np.any(p[:, 1] > intr.height - 3):
            continue
        if np.linalg.norm(p[0] - p[2]) < min_px:
            continue
        out[tid] = p + rng.normal(0, noise_px, p.shape)
    return out


def walk(n=600, seed=1, area=2.2):
    """A mapping walk: lawnmower path with varying height, yaw and tilt."""
    rng = np.random.default_rng(seed)
    poses = []
    for k in range(n):
        s = k / n
        x = area * np.sin(2 * np.pi * 3 * s)
        y = -area + 2 * area * s
        z = 1.2 + 0.4 * np.sin(2 * np.pi * 5 * s)
        poses.append(puck_pose(x, y, z, rng.uniform(-180, 180), rng.normal(0, 18), rng.normal(0, 8)))
    return poses
