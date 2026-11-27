"""The tracking loop: capture -> detect -> PnP -> refine -> nodal offset -> send."""
from __future__ import annotations

import logging
import signal
import time

import cv2
import numpy as np

from .camera import open_source
from .intrinsics import Intrinsics
from .mount import Mount
from .outputs import CameraSample, build_outputs
from .smoothing import PoseRefiner
from .tags import TagDetector, TagMap
from .tracker import PoseEstimator

log = logging.getLogger("vptrack")


def run(cfg: dict, max_frames: int | None = None) -> list[CameraSample]:
    cam_cfg = cfg["camera"]
    intr = Intrinsics.load(cfg["intrinsics"]).scaled_to(cam_cfg["width"], cam_cfg["height"])
    tagmap = TagMap.load(cfg["map"])
    detector = TagDetector(**cfg["tags"])
    estimator = PoseEstimator(tagmap, intr, **cfg["tracking"])
    refiner = PoseRefiner(**cfg["smoothing"])
    mount = Mount.from_config(cfg["mount"])
    outputs = build_outputs(cfg["outputs"])
    web = None
    if cfg["web"].get("enabled"):
        from .web import StatusServer
        web = StatusServer(port=cfg["web"].get("port", 8080))
        log.info("status page on http://0.0.0.0:%d", cfg["web"].get("port", 8080))

    log.info("map: %d tags | outputs: %s", len(tagmap.tags),
             ", ".join(type(o).__name__ for o in outputs) or "none")
    src = open_source(cam_cfg)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    fps_est, last_t, n, history = float(cam_cfg.get("fps", 30)), None, 0, []
    stats_t, stats_frames, stats_lost = time.monotonic(), 0, 0
    try:
        while not stop["flag"]:
            frame = src.read()
            if frame is None:
                break
            t0 = time.perf_counter()
            dets = detector.detect(frame.gray)
            res = estimator.estimate(dets)
            t_s = frame.capture_time_ns / 1e9
            if last_t is not None and t_s > last_t:
                fps_est = 0.95 * fps_est + 0.05 / (t_s - last_t)
            last_t = t_s

            status = {"tracking": res is not None, "fps": fps_est, "tags_seen": len(dets),
                      "tags_used": 0, "rms_px": None, "position": None, "ptr": None,
                      "stationary_frames": 0, "rejected": []}
            projected = None
            if res is not None:
                R_p, t_p = refiner.update(res.R_stage_puck, res.t_stage_puck, t_s)
                R_c, t_c = mount.cine_pose(R_p, t_p)
                sample = CameraSample(R_c, t_c, frame.capture_time_ns, fps_est, res.rms_px,
                                      res.n_tags, refiner.averaged_frames)
                for o in outputs:
                    o.send(sample)
                if max_frames is not None:
                    history.append(sample)
                status.update(tags_used=res.n_tags, rms_px=res.rms_px,
                              position=[float(v) for v in t_c], ptr=list(sample.ptr_deg),
                              stationary_frames=refiner.averaged_frames, rejected=res.rejected_ids)
                if web is not None and web._watchers > 0:
                    obj = np.concatenate([tagmap.corners(i) for i in res.tag_ids])
                    projected, _ = cv2.projectPoints(obj, res.rvec, res.tvec, intr.K, intr.dist) \
                        if intr.model != "fisheye" else cv2.fisheye.projectPoints(
                            obj.reshape(-1, 1, 3), res.rvec, res.tvec, intr.K, intr.dist)
            else:
                stats_lost += 1
            status["proc_ms"] = (time.perf_counter() - t0) * 1000
            if web is not None:
                web.update(status, frame.gray, dets, set(tagmap.tags), projected)

            n += 1
            stats_frames += 1
            if time.monotonic() - stats_t > 10:
                log.info("%.1f fps | lost %d/%d | last: %s", fps_est, stats_lost, stats_frames,
                         f"{res.n_tags} tags, {res.rms_px:.2f}px" if res else "no pose")
                stats_t, stats_frames, stats_lost = time.monotonic(), 0, 0
            if max_frames is not None and n >= max_frames:
                break
    finally:
        src.close()
    return history
