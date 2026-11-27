"""Tracking-lens intrinsics (the C-mount lens on the puck, not the cine lens).

Two ways to get them in Phase 1:
  * `vptrack calibrate` (ChArUco, recommended) writes intrinsics.yaml directly.
  * Manual: solve the lens in Blender's Movie Clip Editor and enter the values
    under `from_blender:` in intrinsics.yaml (see config/intrinsics.example.yaml).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Intrinsics:
    K: np.ndarray            # 3x3 camera matrix (pixels)
    dist: np.ndarray         # OpenCV coefficients (k1,k2,p1,p2,k3) or fisheye (k1..k4)
    width: int
    height: int
    model: str = "pinhole"   # "pinhole" (Brown-Conrady) or "fisheye" (Kannala-Brandt)
    rms_px: float | None = None
    # Largest normalised (undistorted) radius the model is trusted to. Set by
    # calibration from where the board actually reached; also capped where a
    # polynomial model folds back on itself. Corners beyond it are ignored.
    valid_radius: float | None = None

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float)
        self.dist = np.asarray(self.dist, dtype=float).ravel()
        limit = self.monotonic_limit()
        if limit is not None:
            self.valid_radius = min(self.valid_radius or limit, limit)

    def monotonic_limit(self) -> float | None:
        """Normalised radius where the radial polynomial stops increasing (pinhole only)."""
        if self.model != "pinhole":
            return None
        k = np.zeros(3)
        d = self.dist
        k[0] = d[0] if len(d) > 0 else 0.0
        k[1] = d[1] if len(d) > 1 else 0.0
        k[2] = d[4] if len(d) > 4 else 0.0
        r = np.linspace(0.0, 4.0, 8001)[1:]
        deriv = 1 + 3 * k[0] * r**2 + 5 * k[1] * r**4 + 7 * k[2] * r**6
        bad = np.nonzero(deriv <= 0.05)[0]
        return None if len(bad) == 0 else float(0.95 * r[bad[0]])

    def distort(self, und_px: np.ndarray) -> np.ndarray:
        """Ideal pinhole pixels (N,2) -> distorted pixels, via the forward model."""
        und_px = np.asarray(und_px, dtype=np.float64).reshape(-1, 2)
        rays = np.column_stack([(und_px - self.K[:2, 2]) / np.diag(self.K)[:2], np.ones(len(und_px))])
        z = np.zeros(3)
        if self.model == "fisheye":
            out, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), z, z, self.K, self.dist)
        else:
            out, _ = cv2.projectPoints(rays, z, z, self.K, self.dist)
        return out.reshape(-1, 2)

    def undistort_checked(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Undistort and flag points the model can't be trusted for.

        A point is valid only if it lies inside valid_radius AND re-distorting it
        lands back where it started (iterative undistortion silently returns
        garbage where a model has no solution).
        """
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        und = self.undistort(pts)
        ok = np.isfinite(und).all(axis=1)
        back = self.distort(np.where(ok[:, None], und, 0.0))
        ok &= np.linalg.norm(back - pts, axis=1) < 0.05
        if self.valid_radius is not None:
            r = np.linalg.norm((und - self.K[:2, 2]) / np.diag(self.K)[:2], axis=1)
            ok &= r <= self.valid_radius
        return und, ok

    @property
    def fx(self):
        return float(self.K[0, 0])

    def undistort(self, pts: np.ndarray) -> np.ndarray:
        """Distorted pixel coords (N,2) -> ideal pinhole pixel coords (N,2) with the same K."""
        src = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        if self.model == "fisheye":
            out = cv2.fisheye.undistortPoints(src, self.K, self.dist, P=self.K)
        else:
            crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-10)
            if hasattr(cv2, "undistortPointsIter"):
                out = cv2.undistortPointsIter(src, self.K, self.dist, None, self.K, crit)
            else:
                try:
                    out = cv2.undistortPoints(src, self.K, self.dist, None, self.K, criteria=crit)
                except TypeError:
                    out = cv2.undistortPoints(src, self.K, self.dist, None, self.K)
        return out.reshape(-1, 2)

    def scaled_to(self, width: int, height: int) -> "Intrinsics":
        """Rescale K if the capture resolution differs from the calibration resolution."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Intrinsics(K, self.dist.copy(), width, height, self.model, self.rms_px, self.valid_radius)

    # ---------------------------------------------------------------- IO
    def save(self, path: str | Path) -> None:
        data = {
            "model": self.model,
            "width": self.width,
            "height": self.height,
            "fx": float(self.K[0, 0]), "fy": float(self.K[1, 1]),
            "cx": float(self.K[0, 2]), "cy": float(self.K[1, 2]),
            "dist": [float(x) for x in np.ravel(self.dist)],
        }
        if self.rms_px is not None:
            data["calibration_rms_px"] = float(self.rms_px)
        if self.valid_radius is not None:
            data["valid_radius"] = float(self.valid_radius)
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> "Intrinsics":
        d = yaml.safe_load(Path(path).read_text())
        if "from_blender" in d:
            return cls.from_blender(**d["from_blender"])
        K = np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1]], dtype=float)
        return cls(K, np.array(d["dist"], dtype=float), int(d["width"]), int(d["height"]),
                   d.get("model", "pinhole"), d.get("calibration_rms_px"), d.get("valid_radius"))

    @classmethod
    def from_blender(cls, focal_mm: float, sensor_width_mm: float, width: int, height: int,
                     k1: float = 0.0, k2: float = 0.0, k3: float = 0.0,
                     cx: float | None = None, cy: float | None = None, **_) -> "Intrinsics":
        """Blender Movie Clip Editor 'Polynomial' distortion model.

        Blender (libmv) applies k1..k3 to coordinates normalised by focal length,
        which matches OpenCV's radial terms with p1 = p2 = 0. Check the result
        using the reprojection RMS shown on the web preview.
        cx, cy are the principal point in pixels (Blender's "Optical Center" in pixels).
        """
        f_px = focal_mm / sensor_width_mm * width
        K = np.array([[f_px, 0, width / 2 if cx is None else cx],
                      [0, f_px, height / 2 if cy is None else cy],
                      [0, 0, 1]], dtype=float)
        return cls(K, np.array([k1, k2, 0.0, 0.0, k3]), int(width), int(height), "pinhole")
