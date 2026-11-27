"""OpenTrackIO (SMPTE RIS-OSVP) over UDP: the primary output for Unreal.

Unreal's Live Link OpenTrackIO plugin feeds a CineCameraActor through a Live Link
Controller component with no custom code. OpenTrackIO's stage frame is the same
as ours (right-handed, Z up, metres, +Y forward, rotations intrinsic Z-X-Y as
pan/tilt/roll), so no axis remapping is needed.

Only single-segment payloads are sent (a sample is well under 1 kB), which
sidesteps segmentation interoperability issues between implementations.
"""
from __future__ import annotations

import json
import struct
import uuid

from . import CameraSample
from ._udp import UDPSender


def fletcher16_mod256(data: bytes) -> int:
    s1 = s2 = 0
    for b in data:
        s1 = (s1 + b) & 0xFF
        s2 = (s2 + s1) & 0xFF
    return (s2 << 8) | s1


def frame_packet(payload: bytes, sequence: int, encoding: int = 1) -> bytes:
    """16-byte OTrk header + payload. encoding 1 = JSON."""
    if len(payload) >= 1 << 15:
        raise ValueError("payload too large for a single segment")
    header = (b"OTrk"
              + bytes([0, encoding])
              + struct.pack(">H", sequence & 0xFFFF)
              + struct.pack(">I", 0)                       # segment offset
              + struct.pack(">H", (1 << 15) | len(payload)))  # last-segment flag | length
    return header + struct.pack(">H", fletcher16_mod256(header + payload)) + payload


class OpenTrackIOOutput:
    def __init__(self, host: str = "239.135.1.1", port: int = 55555, source_number: int = 1,
                 transform_id: str = "Camera", source_id: str | None = None, ttl: int = 8):
        self.udp = UDPSender(host, port, ttl)
        self.source_number = int(source_number)
        self.transform_id = transform_id
        # Stable per-device id so receivers can tell pucks apart across restarts.
        self.source_id = source_id or f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_DNS, 'vptrack-' + uuid.getnode().__str__())}"
        self.seq = 0

    def sample_dict(self, s: CameraSample) -> dict:
        pan, tilt, roll = s.ptr_deg
        x, y, z = (float(v) for v in s.t_stage_cine)
        fps = int(round(s.fps)) or 30
        return {
            "protocol": {"name": "OpenTrackIO", "version": [1, 0, 1]},
            "sampleId": f"urn:uuid:{uuid.uuid4()}",
            "sourceId": self.source_id,
            "sourceNumber": self.source_number,
            "timing": {
                "mode": "internal",
                "sampleRate": {"num": fps, "denom": 1},
                "sampleTimestamp": {"seconds": s.capture_time_ns // 1_000_000_000,
                                    "nanoseconds": s.capture_time_ns % 1_000_000_000},
            },
            "tracker": {"status": f"Optical OK ({s.n_tags} tags, {s.rms_px:.2f}px)"},
            "transforms": [{
                "id": self.transform_id,
                "translation": {"x": round(x, 6), "y": round(y, 6), "z": round(z, 6)},
                "rotation": {"pan": round(pan, 5), "tilt": round(tilt, 5), "roll": round(roll, 5)},
            }],
        }

    def send(self, s: CameraSample) -> None:
        payload = json.dumps(self.sample_dict(s), separators=(",", ":")).encode()
        self.udp.send(frame_packet(payload, self.seq))
        self.seq = (self.seq + 1) & 0xFFFF
