"""Render ceiling images, run the real tracking loop on them, catch the UDP output."""
import json
import socket
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import make_ceiling, puck_pose  # noqa: E402
from vptrack.config import load_config  # noqa: E402
from vptrack.geometry import CV_TO_RFU, ptr_to_matrix, rotation_angle_deg  # noqa: E402
from vptrack.intrinsics import Intrinsics  # noqa: E402
from vptrack.mount import Mount  # noqa: E402
from vptrack.run import run  # noqa: E402

INTR = Intrinsics(np.array([[812.0, 0, 731.0], [0, 812.0, 541.0], [0, 0, 1]]),
                  np.array([-0.31, 0.11, 0.0, 0.0, -0.018]), 1456, 1088)


_REMAP = {}


def render(tm, T_stage_puck, intr, rng):
    """Draw each tag (with its white quiet zone) through the distorted lens, with blur and noise."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = np.full((intr.height, intr.width), 70, np.float32)
    T_cs = np.linalg.inv(T_stage_puck)
    rv, _ = cv2.Rodrigues(T_cs[:3, :3]); tv = T_cs[:3, 3]
    # render in undistorted space at 2x, then distort with a remap
    S = 2
    Kd = intr.K.copy(); Kd[:2] *= S
    canvas = np.full((intr.height * S, intr.width * S), 70, np.float32)
    for tid, tag in tm.tags.items():
        cell = tag.size_m / 8
        q = tag.size_m / 2 + 2 * cell                          # quiet zone
        local = np.array([[-q, q, 0], [q, q, 0], [q, -q, 0], [-q, -q, 0]])
        X = local @ tag.R.T + tag.t
        Xc = X @ T_cs[:3, :3].T + tv
        if np.any(Xc[:, 2] < 0.3) or np.dot(tag.R[:, 2], T_stage_puck[:3, 3] - tag.t) <= 0:
            continue
        dst = (Xc[:, :2] / Xc[:, 2:3]) @ Kd[:2, :2].T + Kd[:2, 2]
        tex = cv2.aruco.generateImageMarker(d, tid, 8 * 40, borderBits=1)
        tex = cv2.copyMakeBorder(tex, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255).astype(np.float32)
        tex = 30 + tex * (200 / 255)                            # not perfect black/white
        n = tex.shape[0]
        H = cv2.getPerspectiveTransform(np.float32([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]]), dst.astype(np.float32))
        warped = cv2.warpPerspective(tex, H, canvas.shape[::-1], flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.ones_like(tex), H, canvas.shape[::-1])
        canvas = canvas * (1 - mask) + warped * mask
    # distort: for each output pixel find its undistorted location
    key = (id(intr), S)
    if key not in _REMAP:
        ys, xs = np.mgrid[0:intr.height, 0:intr.width].astype(np.float64)
        und = intr.undistort(np.stack([xs.ravel(), ys.ravel()], 1)).reshape(intr.height, intr.width, 2) * S
        _REMAP[key] = (und[..., 0].astype(np.float32), und[..., 1].astype(np.float32))
    img = cv2.remap(canvas, *_REMAP[key], cv2.INTER_LINEAR)
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(7)
    tm = make_ceiling(0, size=0.25)
    tm.save(tmp_path / "map.json")
    INTR.save(tmp_path / "intrinsics.yaml")
    img_dir = tmp_path / "frames"; img_dir.mkdir()
    poses = [puck_pose(0.3 * k - 0.6, 0.2 * k - 0.4, 1.4 + 0.05 * k, 25 * k, 6 * (k % 3) - 6, 2.0)
             for k in range(5)]
    for k, T in enumerate(poses):
        cv2.imwrite(str(img_dir / f"{k:03d}.png"), render(tm, T, INTR, rng))

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(2)
    mount_cfg = {"cine_forward_in_puck": "-y", "cine_up_in_puck": "+z",
                 "offset_mm": {"right": 20.0, "up": -110.0, "forward": 60.0}}
    cfg = {"camera": {"source": "frames", "width": 1456, "height": 1088, "fps": 30},
           "smoothing": {"enabled": False}, "mount": mount_cfg,
           "outputs": {"opentrackio": {"enabled": True, "host": "127.0.0.1", "port": rx.getsockname()[1]}},
           "web": {"enabled": False}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    hist = run(load_config(tmp_path / "config.yaml"), max_frames=100)
    assert len(hist) == len(poses)

    mount = Mount(**mount_cfg)
    for T in poses:
        pkt, _ = rx.recvfrom(65536)
        body = json.loads(pkt[16:])
        tr = body["transforms"][0]
        R_true, t_true = mount.cine_pose(T[:3, :3], T[:3, 3])
        rot = tr["rotation"]
        ang = rotation_angle_deg(ptr_to_matrix(rot["pan"], rot["tilt"], rot["roll"]), R_true @ CV_TO_RFU)
        pos = np.linalg.norm([tr["translation"][k] - t_true[i] for i, k in enumerate("xyz")])
        print(f"rendered frame: {body['tracker']['status']} | rotation err {ang:.4f} deg, position err {pos * 1000:.2f} mm")
        assert ang < 0.1 and pos < 0.006
