"""Frame sources.

`picamera2` drives the Raspberry Pi Global Shutter Camera (IMX296, 1456x1088).
Exposure and gain are fixed (auto-exposure off) so motion blur stays short and
predictable: start around 1-2 ms and raise gain rather than exposure.

Anything else is treated as a video file or a folder of images, which lets the
whole pipeline (and mapping) run on a desktop from recordings.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    gray: np.ndarray
    capture_time_ns: int   # wall clock (time.time_ns domain) at start of exposure
    index: int


def _boottime_to_wall_ns(sensor_ts_ns: int) -> int:
    """libcamera's SensorTimestamp is CLOCK_BOOTTIME; convert to wall-clock nanoseconds."""
    now_boot = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    return time.time_ns() - (now_boot - int(sensor_ts_ns))


class PiCameraSource:
    def __init__(self, width=1456, height=1088, fps=30.0, exposure_us=2000, analogue_gain=4.0,
                 camera_index=0, **_):
        from picamera2 import Picamera2   # only needed on the Pi
        self.w, self.h = int(width), int(height)
        self.fps = float(fps)
        self.cam = Picamera2(camera_index)
        cfg = self.cam.create_video_configuration(
            main={"size": (self.w, self.h), "format": "YUV420"},
            buffer_count=4,
            queue=False,   # always hand us a frame captured after we asked: no stale backlog
            controls={
                "FrameRate": self.fps,
                "AeEnable": False,
                "ExposureTime": int(exposure_us),
                "AnalogueGain": float(analogue_gain),
            },
        )
        self.cam.configure(cfg)
        self.cam.start()
        self._i = 0

    def read(self) -> Frame | None:
        req = self.cam.capture_request()
        try:
            arr = req.make_array("main")
            md = req.get_metadata()
        finally:
            req.release()
        gray = np.ascontiguousarray(arr[: self.h, : self.w])   # Y plane of YUV420
        ts = md.get("SensorTimestamp")
        t_ns = _boottime_to_wall_ns(ts) if ts else time.time_ns()
        self._i += 1
        return Frame(gray, t_ns, self._i)

    def set_exposure(self, exposure_us: int | None = None, analogue_gain: float | None = None):
        c = {}
        if exposure_us is not None:
            c["ExposureTime"] = int(exposure_us)
        if analogue_gain is not None:
            c["AnalogueGain"] = float(analogue_gain)
        self.cam.set_controls(c)

    def close(self):
        self.cam.stop()
        self.cam.close()


class FileSource:
    """Video file or folder of images. Timestamps are synthesised at `fps`."""

    def __init__(self, path: str, fps: float = 30.0, realtime: bool = False, **_):
        p = Path(path)
        self.fps = float(fps)
        self.realtime = realtime
        if p.is_dir():
            exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            self.files = sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
            self.cap = None
        else:
            self.files = None
            self.cap = cv2.VideoCapture(str(p))
            if not self.cap.isOpened():
                raise IOError(f"cannot open {p}")
        self._i = 0
        self._t0 = time.time_ns()

    def read(self) -> Frame | None:
        if self.files is not None:
            if self._i >= len(self.files):
                return None
            img = cv2.imread(str(self.files[self._i]), cv2.IMREAD_GRAYSCALE)
        else:
            ok, img = self.cap.read()
            if not ok:
                return None
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t_ns = self._t0 + int(self._i * 1e9 / self.fps)
        if self.realtime:
            delay = (t_ns - time.time_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
        self._i += 1
        return Frame(img, t_ns, self._i)

    def close(self):
        if self.cap is not None:
            self.cap.release()


def open_source(cfg: dict):
    src = cfg.get("source", "picamera2")
    if src == "picamera2":
        return PiCameraSource(**cfg)
    return FileSource(src, fps=cfg.get("fps", 30.0), realtime=cfg.get("realtime", False))
