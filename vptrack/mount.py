"""Puck -> cine camera transform (the manual nodal offset of Phase 1).

Described the way you'd measure it on the rig, not as matrices:

  cine_forward_in_puck: which puck axis the cine lens points along.
  cine_up_in_puck:      which puck axis is "up" for the cine camera.
      Puck axes are OpenCV camera axes: +x = image right, +y = image down,
      +z = out through the puck lens. Default puck mounted on top of the
      camera looking at the ceiling, top edge of the puck image towards the
      lens: forward = "-y", up = "+z".
  offset_mm: where the cine lens entrance pupil (nodal point) is relative to
      the puck's lens, measured along the CINE camera's axes
      (right / up / forward), in millimetres.
  trim_deg: small pan/tilt/roll corrections for a mount that isn't perfectly square.
"""
from __future__ import annotations

import numpy as np

from .geometry import CV_TO_RFU, axis_vector, make_T, ptr_to_matrix


class Mount:
    def __init__(self, cine_forward_in_puck="-y", cine_up_in_puck="+z",
                 offset_mm=None, trim_deg=None):
        fwd = axis_vector(cine_forward_in_puck)
        up = axis_vector(cine_up_in_puck)
        if abs(np.dot(fwd, up)) > 1e-9:
            raise ValueError("cine_forward_in_puck and cine_up_in_puck must be perpendicular")
        right = np.cross(fwd, up)
        # Cine camera in OpenCV convention, expressed in puck coordinates.
        R0 = np.column_stack([right, -up, fwd])

        o = {"right": 0.0, "up": 0.0, "forward": 0.0, **(offset_mm or {})}
        rfu = np.array([o["right"], o["forward"], o["up"]]) / 1000.0
        t = R0 @ (CV_TO_RFU @ rfu)        # offset vector in puck coordinates

        tr = {"pan": 0.0, "tilt": 0.0, "roll": 0.0, **(trim_deg or {})}
        R_trim = CV_TO_RFU @ ptr_to_matrix(tr["pan"], tr["tilt"], tr["roll"]) @ CV_TO_RFU.T
        self.T_puck_cine = make_T(R0 @ R_trim, t)

    @classmethod
    def from_config(cls, cfg: dict | None) -> "Mount":
        return cls(**(cfg or {}))

    def cine_pose(self, R_stage_puck: np.ndarray, t_stage_puck: np.ndarray):
        T = make_T(R_stage_puck, t_stage_puck) @ self.T_puck_cine
        return T[:3, :3], T[:3, 3]
