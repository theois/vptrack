"""The whole user workflow through the CLI, on rendered camera images.

Slow (renders a few hundred full-resolution frames): run with VPTRACK_SLOW=1.
"""
import json
import os
import socket
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import make_ceiling, puck_pose, walk  # noqa: E402
from test_end_to_end import INTR, render  # noqa: E402
from vptrack.__main__ import main  # noqa: E402
from vptrack.config import load_config  # noqa: E402
from vptrack.geometry import CV_TO_RFU, ptr_to_matrix, rotation_angle_deg  # noqa: E402
from vptrack.mount import Mount  # noqa: E402
from vptrack.run import run  # noqa: E402
from vptrack.tags import TagMap  # noqa: E402


@pytest.mark.skipif(not os.environ.get("VPTRACK_SLOW"), reason="slow: set VPTRACK_SLOW=1")
def test_cli_workflow(tmp_path):
    rng = np.random.default_rng(21)
    truth = make_ceiling(5, size=0.25)          # the real ceiling: unknown to vptrack
    INTR.save(tmp_path / "intrinsics.yaml")
    walk_dir = tmp_path / "walk"; walk_dir.mkdir()
    for k, T in enumerate(walk(int(os.environ.get("VPTRACK_WALK", 300)), seed=4)):
        cv2.imwrite(str(walk_dir / f"{k:04d}.png"), render(truth, T, INTR, rng))

    cfg = {"camera": {"source": "walk", "width": 1456, "height": 1088, "fps": 30},
           "web": {"enabled": True, "port": 18080}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    c = str(tmp_path / "config.yaml")

    main(["record", "--config", c, "--out", str(tmp_path / "session.jsonl"), "--seconds", "3600"])
    main(["build-map", "--config", c, "--session", str(tmp_path / "session.jsonl"),
          "--origin-tag", "0", "--origin-height-m", "3.4", "--tag-size-mm", "250"])

    tm = TagMap.load(tmp_path / "map.json")
    err = np.array([np.linalg.norm(tm.corners(i) - truth.corners(i), axis=1).max() for i in tm.tags])
    print(f"\nCLI map: {len(tm.tags)}/{len(truth.tags)} tags, corner error median {np.median(err) * 1000:.2f} mm, "
          f"max {err.max() * 1000:.2f} mm")
    # 0.1.0's corner bias gave ~9 mm here; unbiased detection gives ~0.5 mm
    assert len(tm.tags) >= len(truth.tags) - 2 and np.median(err) < 0.0015

    # now track a new take against the built map and check what goes out on the wire
    take = tmp_path / "take"; take.mkdir()
    poses = [puck_pose(rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(1.1, 1.8),
                       rng.uniform(-180, 180), rng.normal(0, 12), rng.normal(0, 4)) for _ in range(12)]
    for k, T in enumerate(poses):
        cv2.imwrite(str(take / f"{k:03d}.png"), render(truth, T, INTR, rng))
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(2)
    cfg.update(camera={**cfg["camera"], "source": "take"}, smoothing={"enabled": False},
               web={"enabled": False},
               outputs={"opentrackio": {"enabled": True, "host": "127.0.0.1", "port": rx.getsockname()[1]}})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    hist = run(load_config(c), max_frames=100)
    assert len(hist) >= 11
    mount, rot, pos = Mount(), [], []
    for T in poses[:len(hist)]:
        body = json.loads(rx.recvfrom(65536)[0][16:])
        tr = body["transforms"][0]
        R_t, t_t = mount.cine_pose(T[:3, :3], T[:3, 3])
        r = tr["rotation"]
        rot.append(rotation_angle_deg(ptr_to_matrix(r["pan"], r["tilt"], r["roll"]), R_t @ CV_TO_RFU))
        pos.append(np.linalg.norm([tr["translation"][a] - t_t[i] for i, a in enumerate("xyz")]))
    print(f"CLI take: rotation error median {np.median(rot):.4f} deg max {max(rot):.4f} | "
          f"position median {np.median(pos) * 1000:.2f} mm max {max(pos) * 1000:.2f} mm")
    assert np.median(rot) < 0.03 and np.median(pos) < 0.003
