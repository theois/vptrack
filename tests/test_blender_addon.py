"""The Blender add-on's network path, with bpy/mathutils stubbed out."""
import importlib.util
import socket
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vptrack.geometry import matrix_from_quat  # noqa: E402
from vptrack.mount import Mount  # noqa: E402
from vptrack.outputs import CameraSample  # noqa: E402
from vptrack.outputs.osc import OSCOutput  # noqa: E402


def _load_addon():
    bpy = types.ModuleType("bpy")
    bpy.types = types.SimpleNamespace(PropertyGroup=object, Operator=object, Panel=object, Object=object, Scene=object)
    bpy.props = types.SimpleNamespace(**{k: (lambda *a, **kw: None) for k in
                                         ("IntProperty", "PointerProperty", "BoolProperty")})
    sys.modules["bpy"] = bpy
    sys.modules["mathutils"] = types.SimpleNamespace(Matrix=object, Quaternion=object, Vector=object)
    spec = importlib.util.spec_from_file_location("vptrack_receiver", ROOT / "blender" / "vptrack_receiver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_addon_receives_pose_over_udp():
    addon = _load_addon()
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]; probe.close()
    import threading
    stop = threading.Event()
    th = threading.Thread(target=addon._listen, args=(port, stop), daemon=True); th.start()
    time.sleep(0.2)

    from sim_helpers import puck  # noqa
    R_c, t_c = Mount().cine_pose(*puck())
    s = CameraSample(R_c, t_c, 0, 30, 0.31, 9)
    OSCOutput("127.0.0.1", port).send(s)
    for _ in range(40):
        if addon._state["pose"] and addon._state["quality"]:
            break
        time.sleep(0.05)
    stop.set()
    px, py, pz, *q = addon._state["pose"]
    assert np.allclose([px, py, pz], t_c, atol=1e-5)
    Rb = matrix_from_quat(np.array(q))
    assert np.allclose(-Rb[:, 2], R_c[:, 2], atol=1e-5)       # Blender -Z = lens direction
    assert addon._state["quality"][1] == 9


def test_addon_unwraps_bundles():
    addon = _load_addon()
    from vptrack.outputs.osc import osc_message
    m = osc_message("/vptrack/quality", 0.5, 4, 0)
    bundle = b"#bundle\x00" + b"\x00" * 8 + len(m).to_bytes(4, "big") + m
    assert addon.osc_decode(bundle) == [("/vptrack/quality", [0.5, 4, 0])]
