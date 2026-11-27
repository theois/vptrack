"""Network outputs. Each output gets a CameraSample and sends it its own way."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import cv_camera_to_ptr, quat_from_matrix


@dataclass
class CameraSample:
    R_stage_cine: np.ndarray   # cine camera orientation, OpenCV convention, stage coords
    t_stage_cine: np.ndarray   # cine nodal point, stage coords (m)
    capture_time_ns: int       # wall-clock (time.time_ns domain) at exposure
    fps: float
    rms_px: float
    n_tags: int
    stationary_frames: int = 0

    @property
    def ptr_deg(self) -> tuple[float, float, float]:
        """(pan, tilt, roll) in the OpenTrackIO convention."""
        return cv_camera_to_ptr(self.R_stage_cine)

    @property
    def blender_quat(self) -> np.ndarray:
        """(w, x, y, z) for a Blender camera (looks down local -Z, +Y up)."""
        return quat_from_matrix(self.R_stage_cine @ np.diag([1.0, -1.0, -1.0]))


def build_outputs(cfg: dict) -> list:
    from .freed import FreeDOutput
    from .opentrackio import OpenTrackIOOutput
    from .osc import OSCOutput
    outs = []
    for key, cls in (("opentrackio", OpenTrackIOOutput), ("freed", FreeDOutput), ("osc", OSCOutput)):
        c = dict(cfg.get(key) or {})
        if c.pop("enabled", False):
            outs.append(cls(**c))
    return outs
