"""OSC over UDP: for Blender (see blender/vptrack_receiver.py) and anything else.

Messages (all floats unless noted):
  /vptrack/blender   px py pz qw qx qy qz   stage metres + Blender camera quaternion
  /vptrack/ptr       x y z pan tilt roll    stage metres + OpenTrackIO-style degrees
  /vptrack/quality   rms_px n_tags(int) stationary_frames(int)
"""
from __future__ import annotations

import struct

from . import CameraSample
from ._udp import UDPSender


def _pad(b: bytes) -> bytes:
    return b + b"\x00" * (4 - len(b) % 4)


def osc_message(address: str, *args) -> bytes:
    tags, data = ",", b""
    for a in args:
        if isinstance(a, bool) or isinstance(a, int):
            tags += "i"
            data += struct.pack(">i", int(a))
        elif isinstance(a, float):
            tags += "f"
            data += struct.pack(">f", a)
        else:
            tags += "s"
            data += _pad(str(a).encode())
    return _pad(address.encode()) + _pad(tags.encode()) + data


def osc_decode(packet: bytes) -> tuple[str, list]:
    """Inverse of osc_message (floats, ints and strings only)."""
    def read_str(buf, i):
        j = buf.index(b"\x00", i)
        s = buf[i:j].decode()
        return s, (j + 4) & ~3
    addr, i = read_str(packet, 0)
    tags, i = read_str(packet, i)
    args = []
    for t in tags[1:]:
        if t == "f":
            args.append(struct.unpack(">f", packet[i:i + 4])[0]); i += 4
        elif t == "i":
            args.append(struct.unpack(">i", packet[i:i + 4])[0]); i += 4
        elif t == "s":
            s, i = read_str(packet, i); args.append(s)
    return addr, args


class OSCOutput:
    def __init__(self, host: str, port: int = 9000, prefix: str = "/vptrack"):
        self.udp = UDPSender(host, port)
        self.prefix = prefix.rstrip("/")

    def send(self, s: CameraSample) -> None:
        x, y, z = (float(v) for v in s.t_stage_cine)
        qw, qx, qy, qz = (float(v) for v in s.blender_quat)
        pan, tilt, roll = s.ptr_deg
        self.udp.send(osc_message(f"{self.prefix}/blender", x, y, z, qw, qx, qy, qz))
        self.udp.send(osc_message(f"{self.prefix}/ptr", x, y, z, pan, tilt, roll))
        self.udp.send(osc_message(f"{self.prefix}/quality", float(s.rms_px), int(s.n_tags),
                                  int(s.stationary_frames)))
