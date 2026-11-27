"""Built-in status page: http://<puck>:8080

Shows a live preview with detected tags (green = mapped, orange = unknown,
blue dots = where the map says the corners should be) and the current pose.
Stdlib only; the preview is encoded only while someone is watching.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vptrack</title><style>
:root{color-scheme:light dark;--bg:#f4f4f2;--fg:#1d1d1b;--card:#fff;--ok:#1a7f37;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--card:#232321;--ok:#4cc26a;--bad:#ef6b6b}}
body{margin:0;font:15px/1.4 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1000px;margin:auto;padding:16px;display:grid;gap:16px}
img{width:100%;border-radius:8px;background:#000}
.card{background:var(--card);border-radius:8px;padding:12px 16px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td{padding:3px 6px}td:first-child{opacity:.7}
.ok{color:var(--ok)}.bad{color:var(--bad)}
</style></head><body><main>
<h1 style="margin:0">vptrack <span id="st"></span></h1>
<img src="/stream.mjpg" alt="Tracking camera preview">
<div class="card"><table id="t"></table></div></main>
<script>
const f=(v,d)=>typeof v==="number"?v.toFixed(d):v;
async function tick(){try{const s=await (await fetch('/status.json')).json();
document.getElementById('st').innerHTML=s.tracking?'<span class="ok">tracking</span>':'<span class="bad">lost</span>';
const rows=[['Frame rate (fps)',f(s.fps,1)],['Tags seen / used',s.tags_seen+' / '+s.tags_used],
['Reprojection RMS (px)',f(s.rms_px,3)],['Position x y z (m)',s.position?s.position.map(v=>f(v,4)).join('  '):'-'],
['Pan tilt roll (deg)',s.ptr?s.ptr.map(v=>f(v,3)).join('  '):'-'],['Averaging (frames)',s.stationary_frames],
['Processing (ms)',f(s.proc_ms,1)],['Rejected tags',(s.rejected||[]).join(', ')||'-']];
document.getElementById('t').innerHTML=rows.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td></tr>').join('');
}catch(e){}setTimeout(tick,250)}tick();
</script></body></html>"""


class StatusServer:
    def __init__(self, port: int = 8080, preview_width: int = 960, preview_fps: float = 8.0):
        self.status: dict = {"tracking": False}
        self._jpeg: bytes | None = None
        self._watchers = 0
        self._last_preview = 0.0
        self.preview_width = preview_width
        self.preview_period = 1.0 / preview_fps
        self._cond = threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = PAGE.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/status.json":
                    body = json.dumps(server.status).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    server._watchers += 1
                    try:
                        while True:
                            with server._cond:
                                server._cond.wait(timeout=2.0)
                                jpg = server._jpeg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        server._watchers -= 1
                else:
                    self.send_error(404)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def update(self, status: dict, gray=None, detections=None, mapped_ids=(), projected=None):
        self.status = status
        now = time.monotonic()
        if gray is None or self._watchers <= 0 or now - self._last_preview < self.preview_period:
            return
        self._last_preview = now
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for tid, c in (detections or {}).items():
            col = (60, 200, 60) if tid in mapped_ids else (0, 150, 255)
            cv2.polylines(img, [c.astype(np.int32).reshape(-1, 1, 2)], True, col, 2)
            cv2.putText(img, str(tid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        if projected is not None:
            for p in projected.reshape(-1, 2):
                cv2.circle(img, tuple(np.round(p).astype(int)), 4, (255, 120, 0), -1)
        scale = self.preview_width / img.shape[1]
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._cond:
                self._jpeg = jpg.tobytes()
                self._cond.notify_all()
