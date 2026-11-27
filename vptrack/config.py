"""YAML config with defaults. Relative paths resolve against the config file's folder."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "camera": {"source": "picamera2", "width": 1456, "height": 1088, "fps": 30,
               "exposure_us": 2000, "analogue_gain": 4.0},
    "intrinsics": "intrinsics.yaml",
    "map": "map.json",
    "tags": {"dictionary": "DICT_APRILTAG_36h11", "corner_refinement": "apriltag"},
    "tracking": {"min_tags": 1, "max_rms_px": 1.5, "outlier_px": 3.0},
    "smoothing": {"enabled": True, "min_cutoff_hz": 1.0, "beta_pos": 20.0, "beta_rot": 40.0,
                  "stationary_averaging": True, "stationary_window": 15,
                  "stationary_pos_mm": 1.5, "stationary_rot_deg": 0.03,
                  "stationary_max_frames": 600},
    "mount": {"cine_forward_in_puck": "-y", "cine_up_in_puck": "+z",
              "offset_mm": {"right": 0.0, "up": 0.0, "forward": 0.0},
              "trim_deg": {"pan": 0.0, "tilt": 0.0, "roll": 0.0}},
    "outputs": {"opentrackio": {"enabled": True, "host": "239.135.1.1", "port": 55555},
                "freed": {"enabled": False, "host": "127.0.0.1", "port": 40000},
                "osc": {"enabled": False, "host": "127.0.0.1", "port": 9000}},
    "web": {"enabled": True, "port": 8080},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = _merge(DEFAULTS, yaml.safe_load(path.read_text()) or {})
    base = path.parent
    for key in ("intrinsics", "map"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else base / p)
    src = cfg["camera"]["source"]
    if src != "picamera2" and not Path(src).is_absolute():
        cfg["camera"]["source"] = str(base / src)
    return cfg
