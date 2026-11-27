"""Fiducial detection and the ceiling tag map."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .geometry import rodrigues, rotvec


def tag_local_corners(size_m: float) -> np.ndarray:
    """Tag corners in the tag's own frame, in OpenCV ArUco order (TL, TR, BR, BL).

    Tag frame: x towards the printed right edge, y towards the printed top edge,
    z out of the printed face. Matches SOLVEPNP_IPPE_SQUARE's expected order.
    """
    h = size_m / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=float)


class TagDetector:
    """Corner refinement matters more than it looks:

    * "subpix" (gradient-based) pulls the outer corners of a blurred tag ~0.2 px
      inwards, which makes tags look small and scales the whole map by ~0.4%.
    * "apriltag" fits lines to the tag edges: unbiased in scale and about half as
      noisy, so it is the default. OpenCV reports its corners in pixel-corner
      convention (+0.5 px vs the rest of OpenCV); rather than hard-code that, the
      detector measures its own offset on a synthetic tag at start-up and removes
      it, so it stays correct if a future OpenCV changes the convention.
    """

    def __init__(self, dictionary: str = "DICT_APRILTAG_36h11", corner_refinement: str = "apriltag"):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = {
            "none": cv2.aruco.CORNER_REFINE_NONE,
            "subpix": cv2.aruco.CORNER_REFINE_SUBPIX,
            "contour": cv2.aruco.CORNER_REFINE_CONTOUR,
            "apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,
        }[corner_refinement]
        p.cornerRefinementWinSize = 5
        p.cornerRefinementMaxIterations = 50
        p.cornerRefinementMinAccuracy = 0.01
        self._det = cv2.aruco.ArucoDetector(d, p)
        self.dictionary = d
        self.offset = np.zeros(2)
        self.offset = self._measure_offset()

    def _measure_offset(self) -> np.ndarray:
        """Mean corner shift on a crisp axis-aligned tag whose true edges are known exactly."""
        px = (self.dictionary.markerSize + 2) * 25
        img = np.full((px + 200, px + 200), 255, np.uint8)
        img[100:100 + px, 100:100 + px] = cv2.aruco.generateImageMarker(self.dictionary, 0, px, borderBits=1)
        found = self.detect(img)
        if 0 not in found:
            return np.zeros(2)
        a, b = 99.5, 99.5 + px          # pixel-centre convention: edges sit half a pixel outside
        ideal = np.array([[a, a], [b, a], [b, b], [a, b]])
        return (found[0] - ideal).mean(axis=0)

    def detect(self, gray: np.ndarray) -> dict[int, np.ndarray]:
        """Returns {tag_id: (4,2) float64 corner pixel coords (distorted, OpenCV pixel-centre convention)}."""
        corners, ids, _ = self._det.detectMarkers(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float64) - self.offset for i, c in zip(ids.ravel(), corners)}


@dataclass
class Tag:
    id: int
    size_m: float
    R: np.ndarray          # tag -> stage rotation
    t: np.ndarray          # tag centre in stage coords (m)
    n_obs: int = 0
    rms_px: float | None = None

    @property
    def corners(self) -> np.ndarray:
        return tag_local_corners(self.size_m) @ self.R.T + self.t


@dataclass
class TagMap:
    tags: dict[int, Tag] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __contains__(self, tag_id: int) -> bool:
        return tag_id in self.tags

    def corners(self, tag_id: int) -> np.ndarray:
        return self.tags[tag_id].corners

    def save(self, path: str | Path) -> None:
        out = {"meta": self.meta, "tags": []}
        for tid in sorted(self.tags):
            t = self.tags[tid]
            out["tags"].append({
                "id": tid,
                "size_m": t.size_m,
                "rvec": [round(float(x), 9) for x in rotvec(t.R)],
                "t": [round(float(x), 6) for x in t.t],
                "corners": [[round(float(v), 6) for v in c] for c in t.corners],
                "n_obs": t.n_obs,
                "rms_px": None if t.rms_px is None else round(float(t.rms_px), 4),
            })
        Path(path).write_text(json.dumps(out, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "TagMap":
        d = json.loads(Path(path).read_text())
        tags = {}
        for e in d["tags"]:
            tags[int(e["id"])] = Tag(int(e["id"]), float(e["size_m"]), rodrigues(np.array(e["rvec"])),
                                     np.array(e["t"], dtype=float), int(e.get("n_obs", 0)), e.get("rms_px"))
        return cls(tags, d.get("meta", {}))
