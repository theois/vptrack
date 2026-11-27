"""Per-frame puck pose from all visible mapped tags (one joint PnP, never per-tag)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import inv_T, make_T, rodrigues, rotation_angle_deg
from .intrinsics import Intrinsics
from .tags import TagMap, tag_local_corners


@dataclass
class PoseResult:
    R_stage_puck: np.ndarray   # puck (OpenCV camera) orientation in stage coords
    t_stage_puck: np.ndarray   # puck optical centre in stage coords (m)
    rms_px: float
    tag_ids: list[int]
    rejected_ids: list[int]
    rvec: np.ndarray           # stage -> camera, for reprojection overlays
    tvec: np.ndarray

    @property
    def n_tags(self) -> int:
        return len(self.tag_ids)


class PoseEstimator:
    def __init__(self, tagmap: TagMap, intr: Intrinsics, min_tags: int = 1,
                 max_rms_px: float = 1.5, outlier_px: float = 3.0):
        self.map = tagmap
        self.intr = intr
        self.K = intr.K
        self.min_tags = max(1, min_tags)
        self.max_rms_px = max_rms_px
        self.outlier_px = outlier_px
        self._prev_R: np.ndarray | None = None

    # ------------------------------------------------------------------ helpers
    def _per_tag_rms(self, obj, img, rvec, tvec, n):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).reshape(n, 4)
        return np.sqrt((err**2).mean(axis=1))

    def _single_tag(self, tid, img4):
        """IPPE on one tag; resolves the planar flip using the previous pose if we have one."""
        tag = self.map.tags[tid]
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            tag_local_corners(tag.size_m), img4, self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        T_stage_tag = make_T(tag.R, tag.t)
        cands = []
        for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs)):
            T_cam_stage = make_T(rodrigues(rv.ravel()), tv.ravel()) @ inv_T(T_stage_tag)
            cands.append((float(e), T_cam_stage))
        if self._prev_R is not None and len(cands) == 2:
            cands.sort(key=lambda c: rotation_angle_deg(c[1][:3, :3].T, self._prev_R))
        else:
            cands.sort(key=lambda c: c[0])
        T = cands[0][1]
        return cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()

    # ------------------------------------------------------------------ main
    def estimate(self, detections: dict[int, np.ndarray]) -> PoseResult | None:
        img_all = {}
        for i, c in detections.items():
            if i in self.map:
                und, ok = self.intr.undistort_checked(c)
                if ok.all():                       # tags in the untrusted lens margin are ignored
                    img_all[i] = und
        ids = list(img_all)
        if len(ids) < self.min_tags:
            return None
        rejected: list[int] = []

        def stack(sel):
            return (np.concatenate([self.map.corners(i) for i in sel]).astype(np.float64),
                    np.concatenate([img_all[i] for i in sel]).astype(np.float64))

        # Initial solve: SQPnP (globally optimal) with 2+ tags, IPPE for a single tag.
        if len(ids) >= 2:
            obj, img = stack(ids)
            ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return None
        else:
            sol = self._single_tag(ids[0], img_all[ids[0]])
            if sol is None:
                return None
            rvec, tvec = sol

        # Tag-level outlier rejection: a bumped or misdetected tag is wrong as a whole.
        while True:
            obj, img = stack(ids)
            per_tag = self._per_tag_rms(obj, img, rvec, tvec, len(ids))
            worst = int(np.argmax(per_tag))
            if per_tag[worst] <= self.outlier_px or len(ids) <= self.min_tags or len(ids) <= 1:
                break
            rejected.append(ids.pop(worst))
            obj, img = stack(ids)
            ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, rvec, tvec, True,
                                          flags=cv2.SOLVEPNP_ITERATIVE)

        obj, img = stack(ids)
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, None, rvec, tvec,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-12))
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        if rms > self.max_rms_px:
            return None

        R_cam_stage = rodrigues(rvec.ravel())
        R_stage_puck = R_cam_stage.T
        t_stage_puck = -R_cam_stage.T @ tvec.ravel()
        self._prev_R = R_stage_puck
        return PoseResult(R_stage_puck, t_stage_puck, rms, ids, rejected, rvec.ravel(), tvec.ravel())
