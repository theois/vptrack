"""vptrack command line.

  vptrack make-tags   --ids 0-39 --size-mm 200 --out tags/
  vptrack make-board  --out board.png
  vptrack calibrate   --config data/config.yaml --square-mm 30 --marker-mm 22
  vptrack record      --config data/config.yaml --out data/session.jsonl
  vptrack build-map   --config data/config.yaml --session data/session.jsonl \
                      --origin-tag 0 --origin-height-m 3.45 --tag-size-mm 200
  vptrack run         --config data/config.yaml
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

log = logging.getLogger("vptrack")


def _ids(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def cmd_make_tags(a):
    from .printables import make_tags
    paths = make_tags(_ids(a.ids), a.size_mm, a.out, a.origin_tag)
    log.info("wrote %d tags to %s", len(paths), a.out)


def cmd_make_board(a):
    from .printables import make_board_png
    make_board_png(a.out, a.squares_x, a.squares_y)
    log.info("wrote %s: print it flat and rigid, then measure one square and one marker", a.out)


def cmd_calibrate(a):
    import cv2
    from .config import load_config
    from .printables import CharucoCalibrator
    cal = CharucoCalibrator(a.squares_x, a.squares_y, a.square_mm / 1000, a.marker_mm / 1000)
    if a.images:
        for p in sorted(Path(a.images).iterdir()):
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is not None and cal.add(g, require_motion=0):
                log.info("%s accepted", p.name)
        out = Path(a.out or "intrinsics.yaml")
    else:
        from .camera import open_source
        from .web import StatusServer
        cfg = load_config(a.config)
        out = Path(a.out or cfg["intrinsics"])
        save_dir = out.parent / "calib_images"
        save_dir.mkdir(parents=True, exist_ok=True)
        web = StatusServer(cfg["web"].get("port", 8080))
        src = open_source(cfg["camera"])
        log.info("move the board slowly through the whole image, tilted in different directions; "
                 "watch http://<puck>:%d", cfg["web"].get("port", 8080))
        try:
            while len(cal.obj) < a.views:
                f = src.read()
                if f is None:
                    break
                n = cal.add(f.gray)
                if n:
                    cv2.imwrite(str(save_dir / f"view_{len(cal.obj):03d}.png"), f.gray)
                    log.info("view %d/%d (%d corners)", len(cal.obj), a.views, n)
                    time.sleep(0.4)
                web.update({"tracking": False, "fps": 0, "tags_seen": n, "tags_used": len(cal.obj),
                            "stationary_frames": 0, "proc_ms": 0}, f.gray)
        finally:
            src.close()
    intr = cal.solve(a.model)
    intr.save(out)
    log.info("saved %s | RMS %.3f px (aim for < 0.3 px) | coverage: %s", out, intr.rms_px,
             getattr(intr, "coverage_note", "?"))


def cmd_record(a):
    from .camera import open_source
    from .config import load_config
    from .mapping import save_session
    from .tags import TagDetector
    from .web import StatusServer
    cfg = load_config(a.config)
    det = TagDetector(**cfg["tags"])
    web = StatusServer(cfg["web"].get("port", 8080))
    src = open_source(cfg["camera"])
    frames, seen, t_end = [], set(), time.monotonic() + a.seconds
    log.info("recording for %ds: walk the puck slowly under every tag, vary height and tilt. Ctrl-C to stop early.",
             a.seconds)
    last_log = 0.0
    try:
        while time.monotonic() < t_end:
            f = src.read()
            if f is None:
                break
            d = det.detect(f.gray)
            if len(d) >= 2:
                frames.append(d)
                seen |= set(d)
            web.update({"tracking": False, "fps": 0, "tags_seen": len(d), "tags_used": len(seen),
                        "stationary_frames": len(frames), "proc_ms": 0}, f.gray, d, set())
            if time.monotonic() - last_log > 2:
                log.info("%d frames kept, %d distinct tags seen: %s", len(frames), len(seen), sorted(seen))
                last_log = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
    save_session(a.out, frames, {"camera": cfg["camera"], "dictionary": cfg["tags"]["dictionary"],
                                 "corner_refinement": cfg["tags"]["corner_refinement"]})
    log.info("saved %d frames to %s", len(frames), a.out)


def cmd_build_map(a):
    import numpy as np
    from .config import load_config
    from .intrinsics import Intrinsics
    from .mapping import MapBuilder, load_session
    cfg = load_config(a.config)
    intr = Intrinsics.load(cfg["intrinsics"]).scaled_to(cfg["camera"]["width"], cfg["camera"]["height"])
    frames, meta = load_session(a.session)
    if meta.get("corner_refinement", "apriltag") != "apriltag":
        log.warning("this session used '%s' corner refinement, which biases map scale; "
                    "re-record with corner_refinement: apriltag for best results", meta.get("corner_refinement"))
    sizes = {}
    for s in a.size or []:
        tid, mm = s.split("=")
        sizes[int(tid)] = float(mm) / 1000
    mb = MapBuilder(intr, a.origin_tag, a.origin_height_m, a.tag_size_mm / 1000, sizes)
    tm = mb.build(frames, max_frames=a.max_frames, level=a.level)
    out = a.out or cfg["map"]
    tm.save(out)
    bad = [t for t in tm.tags.values() if t.rms_px and t.rms_px > 1.0]
    for t in sorted(tm.tags.values(), key=lambda t: t.id):
        log.info("tag %3d  obs %4d  rms %.3f px  at (%.3f, %.3f, %.3f)", t.id, t.n_obs, t.rms_px or 0, *t.t)
    if bad:
        log.warning("tags with high error (check they're flat and not peeling): %s", [t.id for t in bad])
    for spec in a.check or []:
        ta, tb, mm = spec.split(",")
        ta, tb, mm = int(ta), int(tb), float(mm)
        if ta not in tm.tags or tb not in tm.tags:
            log.warning("scale check %s: tag missing from map", spec)
            continue
        d = np.linalg.norm(tm.tags[ta].t - tm.tags[tb].t) * 1000
        pct = (d - mm) / mm * 100
        (log.warning if abs(pct) > 0.2 else log.info)(
            "scale check tags %d-%d: map %.1f mm vs measured %.1f mm (%+.2f%%)%s", ta, tb, d, mm, pct,
            "  <-- check tag size, print scaling and the tape measurement" if abs(pct) > 0.2 else "")
    log.info("saved map to %s", out)


def cmd_run(a):
    from .config import load_config
    from .run import run
    run(load_config(a.config))


def main(argv=None):
    p = argparse.ArgumentParser(prog="vptrack", description="Inside-out optical camera tracking")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("make-tags", help="write printable exact-scale SVG tags")
    s.add_argument("--ids", default="0-39")
    s.add_argument("--size-mm", type=float, default=200)
    s.add_argument("--origin-tag", type=int, default=0)
    s.add_argument("--out", default="tags")
    s.set_defaults(fn=cmd_make_tags)

    s = sub.add_parser("make-board", help="write a ChArUco calibration board image")
    s.add_argument("--out", default="charuco_board.png")
    s.add_argument("--squares-x", type=int, default=9)
    s.add_argument("--squares-y", type=int, default=6)
    s.set_defaults(fn=cmd_make_board)

    s = sub.add_parser("calibrate", help="calibrate the tracking lens with a ChArUco board")
    s.add_argument("--config", default="/data/config.yaml")
    s.add_argument("--images", help="calibrate from a folder of images instead of the live camera")
    s.add_argument("--out")
    s.add_argument("--square-mm", type=float, required=True, help="measured square size")
    s.add_argument("--marker-mm", type=float, required=True, help="measured marker size")
    s.add_argument("--squares-x", type=int, default=9)
    s.add_argument("--squares-y", type=int, default=6)
    s.add_argument("--views", type=int, default=30)
    s.add_argument("--model", choices=["pinhole", "fisheye"], default="pinhole")
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("record", help="record tag detections for map building")
    s.add_argument("--config", default="/data/config.yaml")
    s.add_argument("--out", default="/data/session.jsonl")
    s.add_argument("--seconds", type=int, default=180)
    s.set_defaults(fn=cmd_record)

    s = sub.add_parser("build-map", help="solve tag positions from a recorded session")
    s.add_argument("--config", default="/data/config.yaml")
    s.add_argument("--session", default="/data/session.jsonl")
    s.add_argument("--origin-tag", type=int, default=0)
    s.add_argument("--origin-height-m", type=float, required=True, help="floor to origin tag, measured")
    s.add_argument("--tag-size-mm", type=float, required=True, help="measured black square size")
    s.add_argument("--size", action="append", help="per-tag override, e.g. --size 7=150")
    s.add_argument("--level", action="store_true", help="use mean tag normal as vertical")
    s.add_argument("--max-frames", type=int, default=1000)
    s.add_argument("--check", action="append", metavar="A,B,MM",
                   help="verify scale: tape-measured centre-to-centre distance between tags A and B, e.g. 0,7,2415")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_build_map)

    s = sub.add_parser("run", help="track and stream")
    s.add_argument("--config", default="/data/config.yaml")
    s.set_defaults(fn=cmd_run)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    a.fn(a)


if __name__ == "__main__":
    main()
