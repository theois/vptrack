"""ChArUco calibration recovers a known lens from rendered views."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vptrack.geometry import rot_x, rot_y, rot_z  # noqa: E402
from vptrack.intrinsics import Intrinsics  # noqa: E402
from vptrack.printables import CharucoCalibrator, charuco_board  # noqa: E402

TRUE = Intrinsics(np.array([[812.0, 0, 735.0], [0, 812.0, 538.0], [0, 0, 1]]),
                  np.array([-0.25, 0.06, 0.0005, -0.0004, -0.004]), 1456, 1088)


def render_board(R, t, rng, sq=0.03):
    b = charuco_board(9, 6, sq, 0.022)
    n = 100
    tex = b.generateImage((9 * n, 6 * n), marginSize=0).astype(np.float32)
    w, h = 9 * sq, 6 * sq
    X = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]])     # board frame, top-left origin
    Xc = X @ R.T + t
    S = 2
    K = TRUE.K.copy(); K[:2] *= S
    dst = (Xc[:, :2] / Xc[:, 2:3]) @ K[:2, :2].T + K[:2, 2]
    H = cv2.getPerspectiveTransform(np.float32([[-0.5, -0.5], [9 * n - 0.5, -0.5], [9 * n - 0.5, 6 * n - 0.5], [-0.5, 6 * n - 0.5]]), dst.astype(np.float32))
    canvas = np.full((TRUE.height * S, TRUE.width * S), 160, np.float32)
    warped = cv2.warpPerspective(tex, H, canvas.shape[::-1], flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.ones_like(tex), H, canvas.shape[::-1])
    canvas = canvas * (1 - mask) + warped * mask
    ys, xs = np.mgrid[0:TRUE.height, 0:TRUE.width].astype(np.float64)
    und = TRUE.undistort(np.stack([xs.ravel(), ys.ravel()], 1)).reshape(TRUE.height, TRUE.width, 2) * S
    img = cv2.remap(canvas, und[..., 0].astype(np.float32), und[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)


def test_charuco_calibration_recovers_lens():
    rng = np.random.default_rng(3)
    cal = CharucoCalibrator(9, 6, 0.03, 0.022)
    for k in range(40):
        R = rot_z(rng.uniform(-0.4, 0.4)) @ rot_x(rng.uniform(-0.6, 0.6)) @ rot_y(rng.uniform(-0.6, 0.6))
        # aim the board centre at a random pixel, corners included, like a user sweeping it around
        target = np.array([[rng.uniform(60, TRUE.width - 60), rng.uniform(50, TRUE.height - 50)]])
        ray = np.append((TRUE.undistort(target)[0] - TRUE.K[:2, 2]) / TRUE.K[0, 0], 1.0)
        c = ray * rng.uniform(0.3, 0.45)
        t = c - R @ np.array([0.135, 0.09, 0])               # board centre at c
        cal.add(render_board(R, t, rng), require_motion=0)
    assert len(cal.obj) >= 30
    est = cal.solve()
    # Compare the two lenses as bundles of rays. A calibration can't distinguish a small
    # principal-point shift from rotating every board pose slightly, so compare after
    # removing one best-fit rotation: a fixed rotation of the puck frame is absorbed by
    # the map and the mount trim and has no effect on tracking.
    ys, xs = np.mgrid[20:TRUE.height - 20:40, 20:TRUE.width - 20:40]
    px = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    und_est, ok = est.undistort_checked(px)

    def rays(u, K):
        r = np.column_stack([(u - K[:2, 2]) / np.diag(K)[:2], np.ones(len(u))])
        return r / np.linalg.norm(r, axis=1)[:, None]

    a, b = rays(TRUE.undistort(px)[ok], TRUE.K), rays(und_est[ok], est.K)
    U, _, Vt = np.linalg.svd(b.T @ a)
    Q = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    err_px = np.arccos(np.clip((a * (b @ Q.T)).sum(1), -1, 1)) * TRUE.K[0, 0]
    print(f"\n{len(cal.obj)} views | calib RMS {est.rms_px:.3f} px | trusted over {ok.mean() * 100:.0f}% of image | "
          f"lens error vs truth: median {np.median(err_px):.3f} px, p95 {np.percentile(err_px, 95):.3f} px")
    assert abs(est.K[0, 0] - TRUE.K[0, 0]) < 3
    assert ok.mean() > 0.6
    assert est.rms_px < 0.3 and np.median(err_px) < 0.25 and np.percentile(err_px, 95) < 0.5


def test_untrustworthy_lens_regions_are_flagged():
    """Coefficients that fold back before the image corners: corners must be rejected, not trusted."""
    bad = Intrinsics(TRUE.K, np.array([-0.30, 0.10, 0.0, 0.0, -0.015]), 1456, 1088)
    _, ok = bad.undistort_checked(np.array([[731.0, 541.0], [1000.0, 700.0], [0.0, 0.0], [1455.0, 1087.0]]))
    assert ok[0] and ok[1] and not ok[2] and not ok[3]
    # a narrower calibration coverage is honoured too
    narrow = Intrinsics(TRUE.K, TRUE.dist, 1456, 1088, valid_radius=0.5)
    _, ok = narrow.undistort_checked(np.array([[731.0, 541.0], [1300.0, 541.0]]))
    assert ok[0] and not ok[1]


def test_fisheye_model_roundtrip():
    fe = Intrinsics(TRUE.K, np.array([0.05, -0.01, 0.002, -0.0005]), 1456, 1088, "fisheye")
    px = np.array([[100.0, 80.0], [731.0, 541.0], [1400.0, 1000.0]])
    und, ok = fe.undistort_checked(px)
    assert ok.all() and np.allclose(fe.distort(und), px, atol=1e-3)
