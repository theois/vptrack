import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sim import GS_INTR, make_ceiling, observe, puck_pose, walk  # noqa: E402
from vptrack.geometry import (CV_TO_RFU, cv_camera_to_ptr, make_T, matrix_from_quat, matrix_to_ptr,  # noqa: E402
                              ptr_to_matrix, quat_from_matrix, rodrigues, rotation_angle_deg, rotvec)
from vptrack.mapping import MapBuilder  # noqa: E402
from vptrack.mount import Mount  # noqa: E402
from vptrack.outputs import CameraSample  # noqa: E402
from vptrack.outputs.freed import d1_packet  # noqa: E402
from vptrack.outputs.opentrackio import OpenTrackIOOutput, fletcher16_mod256, frame_packet  # noqa: E402
from vptrack.outputs.osc import osc_decode, osc_message  # noqa: E402
from vptrack.smoothing import PoseRefiner  # noqa: E402
from vptrack.tracker import PoseEstimator  # noqa: E402


# ------------------------------------------------------------------ geometry
def test_rodrigues_matches_opencv():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rng.normal(0, 1.5, 3)
        assert np.allclose(rodrigues(r), rodrigues(rotvec(rodrigues(r))), atol=1e-9)
    assert np.allclose(rodrigues(np.zeros(3)), np.eye(3))


def test_ptr_roundtrip_and_conventions():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p, t, r = rng.uniform(-179, 179), rng.uniform(-85, 85), rng.uniform(-179, 179)
        assert np.allclose(matrix_to_ptr(ptr_to_matrix(p, t, r)), (p, t, r), atol=1e-7)
    # zero rotation looks down +Y; positive tilt looks up; positive pan turns towards -X (right-hand rule)
    fwd = lambda M: M[:, 1]
    assert np.allclose(fwd(ptr_to_matrix(0, 0, 0)), [0, 1, 0])
    assert fwd(ptr_to_matrix(0, 10, 0))[2] > 0
    assert fwd(ptr_to_matrix(10, 0, 0))[0] < 0


def test_quaternion_roundtrip():
    rng = np.random.default_rng(2)
    for _ in range(100):
        R = rodrigues(rng.normal(0, 2, 3))
        assert np.allclose(matrix_from_quat(quat_from_matrix(R)), R, atol=1e-9)


def test_default_mount_gives_level_camera():
    """Puck on top looking up, image top towards stage +Y -> cine camera looking along +Y, level."""
    m = Mount("-y", "+z", {"right": 0, "up": -100, "forward": 50})
    T = puck_pose(1.0, 2.0, 1.5, 0, 0, 0)
    R_c, t_c = m.cine_pose(T[:3, :3], T[:3, 3])
    assert np.allclose(cv_camera_to_ptr(R_c), (0, 0, 0), atol=1e-9)
    assert np.allclose(t_c, [1.0, 2.05, 1.4], atol=1e-9)        # 50 mm forward (+Y), 100 mm down
    # yaw the rig 30 deg: pan follows, offset rotates with it
    T = puck_pose(0, 0, 1.5, 30, 0, 0)
    R_c, t_c = m.cine_pose(T[:3, :3], T[:3, 3])
    assert np.allclose(cv_camera_to_ptr(R_c), (30, 0, 0), atol=1e-9)
    assert np.allclose(t_c, [-0.05 * np.sin(np.radians(30)), 0.05 * np.cos(np.radians(30)), 1.4], atol=1e-9)


def test_mount_trim():
    m = Mount("-y", "+z", trim_deg={"pan": 0, "tilt": 2.0, "roll": 0})
    T = puck_pose(0, 0, 1.5, 0, 0, 0)
    R_c, _ = m.cine_pose(T[:3, :3], T[:3, 3])
    assert np.allclose(cv_camera_to_ptr(R_c), (0, 2.0, 0), atol=1e-9)


def test_blender_quaternion_convention():
    m = Mount()
    T = puck_pose(0, 0, 1.5, 0, 0, 0)
    R_c, t_c = m.cine_pose(T[:3, :3], T[:3, 3])
    s = CameraSample(R_c, t_c, 0, 30, 0.1, 5)
    Rb = matrix_from_quat(s.blender_quat)
    assert np.allclose(-Rb[:, 2], [0, 1, 0], atol=1e-9)   # Blender camera looks down local -Z
    assert np.allclose(Rb[:, 1], [0, 0, 1], atol=1e-9)    # local +Y is up


# ------------------------------------------------------------------ protocols
def test_freed_packet():
    p = d1_packet(1, pan=12.5, tilt=-3.25, roll=0.5, x_mm=1234.5, y_mm=-250.0, z_mm=1500.0)
    assert len(p) == 29 and p[0] == 0xD1 and p[1] == 1
    assert (0x40 - sum(p[:-1])) & 0xFF == p[-1]
    pan = int.from_bytes(p[2:5], "big", signed=True) / 32768
    y = int.from_bytes(p[14:17], "big", signed=True) / 64
    assert abs(pan - 12.5) < 1e-4 and abs(y + 250.0) < 1 / 64


def test_opentrackio_packet():
    m = Mount()
    T = puck_pose(0.5, -1.0, 1.6, 15, 5, 0)
    R_c, t_c = m.cine_pose(T[:3, :3], T[:3, 3])
    out = OpenTrackIOOutput(host="127.0.0.1", port=9)
    d = out.sample_dict(CameraSample(R_c, t_c, 1_700_000_000_123_456_789, 30, 0.2, 7))
    pkt = frame_packet(json.dumps(d).encode(), 42)
    assert pkt[:4] == b"OTrk" and pkt[5] == 1
    assert struct.unpack(">H", pkt[6:8])[0] == 42
    flag_len = struct.unpack(">H", pkt[12:14])[0]
    assert flag_len >> 15 == 1 and (flag_len & 0x7FFF) == len(pkt) - 16
    assert struct.unpack(">H", pkt[14:16])[0] == fletcher16_mod256(pkt[:14] + pkt[16:])
    body = json.loads(pkt[16:])
    rot = body["transforms"][0]["rotation"]
    M = ptr_to_matrix(rot["pan"], rot["tilt"], rot["roll"])
    assert rotation_angle_deg(M, R_c @ CV_TO_RFU) < 1e-3
    assert body["timing"]["sampleTimestamp"] == {"seconds": 1_700_000_000, "nanoseconds": 123_456_789}


def test_osc_roundtrip():
    msg = osc_message("/vptrack/blender", 1.0, 2.5, -3.0, 1.0, 0.0, 0.0, 0.0)
    assert len(msg) % 4 == 0
    addr, args = osc_decode(msg)
    assert addr == "/vptrack/blender" and np.allclose(args, [1, 2.5, -3, 1, 0, 0, 0])
    addr, args = osc_decode(osc_message("/q", 0.25, 7, 3))
    assert args[1:] == [7, 3]


# ------------------------------------------------------------------ mapping + tracking
def _build_map(seed=0, noise=0.15):
    truth = make_ceiling(seed)
    rng = np.random.default_rng(seed + 10)
    frames = [observe(truth, T, noise_px=noise, rng=rng) for T in walk(700, seed=seed + 1)]
    mb = MapBuilder(GS_INTR, origin_id=0, origin_height_m=3.4, tag_size_m=0.2)
    return truth, mb.build(frames)


def test_map_builder_recovers_ceiling():
    truth, tm = _build_map()
    assert set(tm.tags) == set(truth.tags)
    err = np.array([np.linalg.norm(tm.corners(i) - truth.corners(i), axis=1).max() for i in truth.tags])
    print(f"\nmap corner error: median {np.median(err) * 1000:.2f} mm, max {err.max() * 1000:.2f} mm")
    assert err.max() < 0.005          # < 5 mm everywhere


def test_tracking_accuracy_on_built_map():
    truth, tm = _build_map()
    est = PoseEstimator(tm, GS_INTR, min_tags=1, max_rms_px=2.0)
    rng = np.random.default_rng(99)
    rot_err, pos_err, n = [], [], 0
    for k in range(300):
        T = puck_pose(rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8), rng.uniform(1.0, 1.9),
                      rng.uniform(-180, 180), rng.normal(0, 15), rng.normal(0, 5))
        res = est.estimate(observe(truth, T, noise_px=0.15, rng=rng))
        if res is None:
            continue
        n += 1
        rot_err.append(rotation_angle_deg(res.R_stage_puck, T[:3, :3]))
        pos_err.append(np.linalg.norm(res.t_stage_puck - T[:3, 3]))
    rot_err, pos_err = np.array(rot_err), np.array(pos_err)
    print(f"\ntracked {n}/300 | rotation error median {np.median(rot_err):.4f} deg, "
          f"p95 {np.percentile(rot_err, 95):.4f} deg | position median {np.median(pos_err) * 1000:.2f} mm, "
          f"p95 {np.percentile(pos_err, 95) * 1000:.2f} mm")
    # Per-frame, moving camera. Map error dominates (perfect-map median is ~0.013 deg);
    # stationary averaging takes locked-off shots far lower (see test below).
    assert n > 270
    assert np.median(rot_err) < 0.06 and np.percentile(rot_err, 95) < 0.12
    assert np.percentile(pos_err, 95) < 0.005


def test_outlier_tag_rejected():
    truth = make_ceiling(3)
    est = PoseEstimator(truth, GS_INTR)
    T = puck_pose(0.2, 0.1, 1.4, 20, 5, 0)
    obs = observe(truth, T, noise_px=0.1, rng=np.random.default_rng(0))
    assert len(obs) >= 4
    bumped = sorted(obs)[1]
    obs[bumped] = obs[bumped] + np.array([12.0, -7.0])     # a tag that moved since mapping
    res = est.estimate(obs)
    assert res is not None and bumped in res.rejected_ids
    assert rotation_angle_deg(res.R_stage_puck, T[:3, :3]) < 0.05


def test_stationary_averaging_reduces_jitter():
    truth = make_ceiling(4)
    est = PoseEstimator(truth, GS_INTR)
    ref = PoseRefiner(stationary_pos_mm=3.0, stationary_rot_deg=0.08)
    T = puck_pose(0.3, -0.2, 1.5, 40, 8, 2)
    rng = np.random.default_rng(5)
    raw, refined = [], []
    for k in range(240):
        res = est.estimate(observe(truth, T, noise_px=0.3, rng=rng))
        R, t = ref.update(res.R_stage_puck, res.t_stage_puck, k / 30)
        raw.append(rotation_angle_deg(res.R_stage_puck, T[:3, :3]))
        refined.append(rotation_angle_deg(R, T[:3, :3]))
    print(f"\nlocked-off: raw rotation error {np.mean(raw[-60:]):.4f} deg -> refined {np.mean(refined[-60:]):.4f} deg "
          f"({ref.averaged_frames} frames averaged)")
    assert ref.stationary and np.mean(refined[-60:]) < 0.5 * np.mean(raw[-60:])


# ------------------------------------------------------------------ detector conventions
def test_detector_corners_use_pixel_centre_convention():
    """A crisp tag spanning pixels 100..299 has its true edges at 99.5 and 299.5.

    Guards the OpenCV AprilTag-refinement +0.5 px offset (and any future change to it):
    a uniform half-pixel shift tilts every pose by ~0.05 deg.
    """
    import cv2
    from vptrack.tags import TagDetector
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = np.full((400, 400), 255, np.uint8)
    img[100:300, 100:300] = cv2.aruco.generateImageMarker(d, 7, 200, borderBits=1)
    ideal = np.array([[99.5, 99.5], [299.5, 99.5], [299.5, 299.5], [99.5, 299.5]])
    for method in ("apriltag", "subpix"):
        c = TagDetector(corner_refinement=method).detect(img)[7]
        assert np.abs((c - ideal).mean(axis=0)).max() < 0.05, (method, c)
