"""FreeD D1 over UDP: for older Unreal versions and other engines/tools.

FreeD's axis and sign conventions vary between vendors and receivers, so every
axis can be swapped or inverted here. Unreal's Live Link also has a
"Transform Axis Switch" pre-processor if you'd rather fix it on that side.
Verify once on set: walk the puck +1 m towards the backdrop and pan right.
"""
from __future__ import annotations

from . import CameraSample
from ._udp import UDPSender


def _s24(v: float) -> bytes:
    i = int(round(v))
    i = max(-(1 << 23), min((1 << 23) - 1, i))
    return (i & 0xFFFFFF).to_bytes(3, "big")


def d1_packet(camera_id, pan, tilt, roll, x_mm, y_mm, z_mm, zoom=0, focus=0) -> bytes:
    p = bytes([0xD1, camera_id & 0xFF])
    p += _s24(pan * 32768) + _s24(tilt * 32768) + _s24(roll * 32768)   # degrees * 32768
    p += _s24(x_mm * 64) + _s24(y_mm * 64) + _s24(z_mm * 64)            # mm * 64
    p += _s24(zoom) + _s24(focus) + b"\x00\x00"
    return p + bytes([(0x40 - sum(p)) & 0xFF])


class FreeDOutput:
    def __init__(self, host: str, port: int = 40000, camera_id: int = 1,
                 invert_pan: bool = False, invert_tilt: bool = False, invert_roll: bool = False,
                 swap_xy: bool = False, invert_x: bool = False, invert_y: bool = False):
        self.udp = UDPSender(host, port)
        self.cam_id = int(camera_id)
        self.inv = (invert_pan, invert_tilt, invert_roll)
        self.swap_xy, self.inv_x, self.inv_y = swap_xy, invert_x, invert_y

    def send(self, s: CameraSample) -> None:
        pan, tilt, roll = (-a if inv else a for a, inv in zip(s.ptr_deg, self.inv))
        x, y, z = (float(v) * 1000.0 for v in s.t_stage_cine)
        if self.swap_xy:
            x, y = y, x
        x, y = (-x if self.inv_x else x), (-y if self.inv_y else y)
        self.udp.send(d1_packet(self.cam_id, pan, tilt, roll, x, y, z))
