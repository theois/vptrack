"""vptrack receiver for Blender: drives a camera from the puck's OSC stream.

Install: Edit > Preferences > Add-ons > Install from Disk, pick this file.
Use:     3D Viewport sidebar (N) > vptrack tab > pick the camera > Start.

Pose arrives in stage coordinates (metres, Z up, +Y = stage forward), which is
already Blender's convention. The pose is applied to the object's local
transform, so to place the stage in your scene, parent the camera to an Empty
and move the Empty. Enable vptrack's OSC output, pointing at this machine.
"""
bl_info = {
    "name": "vptrack receiver",
    "author": "vptrack contributors",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "3D Viewport > Sidebar > vptrack",
    "description": "Drive a camera from a vptrack camera-tracking puck over OSC",
    "category": "Animation",
}

import socket
import struct
import threading

import bpy
from mathutils import Matrix, Quaternion, Vector

_state = {"thread": None, "stop": None, "pose": None, "quality": None, "count": 0, "last_count": 0}


def osc_decode(packet):
    """Minimal OSC 1.0 message parser (float, int and string arguments; bundles unwrapped)."""
    def read_str(buf, i):
        j = buf.index(b"\x00", i)
        return buf[i:j].decode(), (j + 4) & ~3

    if packet.startswith(b"#bundle"):
        out, i = [], 16
        while i + 4 <= len(packet):
            n = struct.unpack(">i", packet[i:i + 4])[0]
            out += osc_decode(packet[i + 4:i + 4 + n])
            i += 4 + n
        return out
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
    return [(addr, args)]


def _listen(port, stop):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.5)
    while not stop.is_set():
        try:
            data, _ = sock.recvfrom(4096)
        except socket.timeout:
            continue
        except OSError:
            break
        try:
            for addr, args in osc_decode(data):
                if addr.endswith("/blender") and len(args) == 7:
                    _state["pose"] = tuple(args)
                    _state["count"] += 1
                elif addr.endswith("/quality") and len(args) >= 2:
                    _state["quality"] = tuple(args)
        except (ValueError, struct.error, UnicodeDecodeError):
            pass
    sock.close()


def _apply():
    """Timer callback on Blender's main thread: the only place bpy may be touched."""
    if _state["thread"] is None:
        return None
    props = bpy.context.scene.vptrack
    obj = props.target
    pose = _state["pose"]
    if obj is not None and pose is not None and _state["count"] != _state["last_count"]:
        _state["last_count"] = _state["count"]
        px, py, pz, qw, qx, qy, qz = pose
        scale = obj.matrix_basis.to_scale()
        obj.matrix_basis = (Matrix.Translation(Vector((px, py, pz)))
                            @ Quaternion((qw, qx, qy, qz)).to_matrix().to_4x4()
                            @ Matrix.Diagonal(scale.to_4d()))
        if props.record and bpy.context.screen and bpy.context.screen.is_animation_playing:
            f = bpy.context.scene.frame_current
            obj.keyframe_insert("location", frame=f)
            rot = obj.rotation_mode
            obj.keyframe_insert("rotation_quaternion" if rot == "QUATERNION" else
                                "rotation_axis_angle" if rot == "AXIS_ANGLE" else "rotation_euler", frame=f)
    return 1.0 / 120.0


def _is_camera(self, obj):
    return obj.type in {"CAMERA", "EMPTY"}


class VPTrackProps(bpy.types.PropertyGroup):
    port: bpy.props.IntProperty(name="Port", default=9000, min=1, max=65535)
    target: bpy.props.PointerProperty(name="Camera", type=bpy.types.Object, poll=_is_camera)
    record: bpy.props.BoolProperty(
        name="Record keyframes during playback", default=False,
        description="Insert a keyframe on every update while the timeline is playing")


class VPTRACK_OT_start(bpy.types.Operator):
    bl_idname = "vptrack.start"
    bl_label = "Start"

    def execute(self, context):
        if _state["thread"] is not None:
            return {"CANCELLED"}
        stop = threading.Event()
        t = threading.Thread(target=_listen, args=(context.scene.vptrack.port, stop), daemon=True)
        t.start()
        _state.update(thread=t, stop=stop, pose=None, count=0, last_count=0)
        bpy.app.timers.register(_apply, persistent=True)
        return {"FINISHED"}


class VPTRACK_OT_stop(bpy.types.Operator):
    bl_idname = "vptrack.stop"
    bl_label = "Stop"

    def execute(self, context):
        if _state["stop"] is not None:
            _state["stop"].set()
        _state.update(thread=None, stop=None)
        return {"FINISHED"}


class VPTRACK_PT_panel(bpy.types.Panel):
    bl_label = "vptrack"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "vptrack"

    def draw(self, context):
        p = context.scene.vptrack
        col = self.layout.column()
        col.prop(p, "target")
        col.prop(p, "port")
        col.prop(p, "record")
        running = _state["thread"] is not None
        col.operator("vptrack.stop" if running else "vptrack.start", text="Stop" if running else "Start")
        if running:
            q = _state["quality"]
            col.label(text=f"Packets: {_state['count']}")
            if q:
                col.label(text=f"{int(q[1])} tags, {q[0]:.2f} px RMS")


CLASSES = (VPTrackProps, VPTRACK_OT_start, VPTRACK_OT_stop, VPTRACK_PT_panel)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.vptrack = bpy.props.PointerProperty(type=VPTrackProps)


def unregister():
    if _state["stop"] is not None:
        _state["stop"].set()
    _state.update(thread=None, stop=None)
    del bpy.types.Scene.vptrack
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
