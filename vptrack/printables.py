"""Printable ceiling tags (exact-scale SVG) and the ChArUco calibration board."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CALIB_DICT = "DICT_5X5_100"   # different family from the ceiling tags so they never get confused


def tag_svg(tag_id: int, size_mm: float, dictionary: str = "DICT_APRILTAG_36h11",
            origin: bool = False) -> str:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    cells = d.markerSize + 2
    bits = cv2.aruco.generateImageMarker(d, tag_id, cells, borderBits=1)
    cell = size_mm / cells
    quiet = cell * 2                     # white margin, needed for detection
    text_h = max(6.0, size_mm * 0.07)
    W = size_mm + 2 * quiet
    H = W + text_h * (3.2 if origin else 1.6)
    rects = []
    for r in range(cells):
        for c in range(cells):
            if bits[r, c] < 128:
                rects.append(f'<rect x="{quiet + c * cell:.3f}" y="{quiet + r * cell:.3f}" '
                             f'width="{cell + 0.01:.3f}" height="{cell + 0.01:.3f}"/>')
    y_txt = W + text_h * 1.1
    label = f"vptrack tag {tag_id} | black square = {size_mm:g} mm | print at 100%, measure, then enter the measured size"
    extra = ""
    if origin:
        extra = (f'<text x="{W / 2:.2f}" y="{y_txt + text_h * 1.5:.2f}" font-size="{text_h:.2f}" '
                 f'text-anchor="middle" font-weight="bold">ORIGIN: this top edge faces stage forward (+Y)</text>'
                 f'<path d="M{W / 2:.2f},{quiet * 0.15:.2f} l{-quiet * 0.35:.2f},{quiet * 0.6:.2f} '
                 f'h{quiet * 0.7:.2f} z" fill="#000"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.3f}mm" height="{H:.3f}mm" '
            f'viewBox="0 0 {W:.3f} {H:.3f}"><rect width="100%" height="100%" fill="#fff"/>'
            f'<g fill="#000">{"".join(rects)}</g>'
            f'<text x="{W / 2:.2f}" y="{y_txt:.2f}" font-size="{text_h * 0.55:.2f}" text-anchor="middle" '
            f'font-family="sans-serif">{label}</text>{extra}</svg>')


def make_tags(ids, size_mm: float, out_dir: str, origin_id: int | None = 0,
              dictionary: str = "DICT_APRILTAG_36h11") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in ids:
        p = out / f"tag_{i:03d}{'_ORIGIN' if i == origin_id else ''}.svg"
        p.write_text(tag_svg(i, size_mm, dictionary, origin=(i == origin_id)))
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------- ChArUco
def charuco_board(squares_x=9, squares_y=6, square_m=0.03, marker_m=0.022):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, CALIB_DICT))
    return cv2.aruco.CharucoBoard((squares_x, squares_y), square_m, marker_m, d)


def make_board_png(path, squares_x=9, squares_y=6, px_per_square=200):
    b = charuco_board(squares_x, squares_y)
    img = b.generateImage((squares_x * px_per_square, squares_y * px_per_square), marginSize=px_per_square // 2)
    cv2.imwrite(str(path), img)


class CharucoCalibrator:
    """Collects views of a ChArUco board and solves the tracking-lens intrinsics."""

    def __init__(self, squares_x, squares_y, square_m, marker_m, min_corners=12):
        self.board = charuco_board(squares_x, squares_y, square_m, marker_m)
        self.det = cv2.aruco.CharucoDetector(self.board)
        self.min_corners = min_corners
        self.obj, self.img = [], []
        self.size = None
        self._last_centroid = None

    def add(self, gray, require_motion: float = 0.04) -> int:
        """Returns number of corners if the view was accepted, else 0."""
        self.size = gray.shape[::-1]
        cc, ci, _, _ = self.det.detectBoard(gray)
        if ci is None or len(ci) < self.min_corners:
            return 0
        centroid = cc.reshape(-1, 2).mean(0) / np.array(self.size)
        if require_motion and self._last_centroid is not None and \
                np.linalg.norm(centroid - self._last_centroid) < require_motion:
            return 0
        o, i = self.board.matchImagePoints(cc, ci)
        self.obj.append(o.reshape(-1, 3).astype(np.float32)); self.img.append(i.reshape(-1, 2).astype(np.float32))
        self._last_centroid = centroid
        return len(ci)

    def solve(self, model="pinhole"):
        from .intrinsics import Intrinsics
        if len(self.obj) < 10:
            raise RuntimeError(f"only {len(self.obj)} good views; need at least 10 (20-40 is better)")
        w, h = self.size
        if model == "fisheye":
            K = np.zeros((3, 3)); D = np.zeros((4, 1))
            rms, K, D, _, _ = cv2.fisheye.calibrate(
                [o.reshape(-1, 1, 3).astype(np.float64) for o in self.obj],
                [i.reshape(-1, 1, 2).astype(np.float64) for i in self.img], (w, h), K, D,
                flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-9))
        else:
            rms, K, D, _, _ = cv2.calibrateCamera(self.obj, self.img, (w, h), None, None)
        intr = Intrinsics(K, np.ravel(D), w, h, model, float(rms))
        und = intr.undistort(np.concatenate(self.img))
        r = np.linalg.norm((und - intr.K[:2, 2]) / np.diag(intr.K)[:2], axis=1)
        covered = float(np.percentile(r, 99.5)) * 1.03
        intr.valid_radius = min(covered, intr.valid_radius or covered)
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float)
        _, ok = intr.undistort_checked(corners)
        intr.coverage_note = ("whole image" if ok.all() else
                              "board never reached the image corners: tags there will be ignored. "
                              "Re-run and sweep the board into the corners to use the full field of view.")
        return intr
