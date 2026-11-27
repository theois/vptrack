# vptrack

Open-source inside-out optical camera tracking for virtual production, in the
spirit of Mo-Sys StarTracker and stype RedSpy, built from a Raspberry Pi 5 and
printed tags.

A small "puck" on the cinema camera looks up at AprilTags on the ceiling,
works out where it is, and streams the cine camera's pose to Unreal Engine
(OpenTrackIO or FreeD via Live Link) or Blender (OSC). Accuracy is favoured over
latency: every visible tag goes into one joint solve, and a locked-off camera
gets progressively more precise the longer it stays still.

**Status: Phase 1 (v0.2).** Verified in simulation and on rendered images (see
[Accuracy](#accuracy)); not yet run on real hardware. Treat the first studio
test as a test.

## Hardware

| Part | Notes |
|---|---|
| Raspberry Pi 5 (4 or 8 GB) | with active cooler |
| Raspberry Pi Global Shutter Camera | IMX296, C/CS mount. Global shutter matters: a rolling shutter skews the image during pans by far more than the accuracy target |
| Wide C/CS-mount lens, ~2.8–4 mm | lock focus and iris with tape or screws; any change means recalibrating |
| Power | D-Tap to USB-C rated **5 V 5 A** (or a PoE+ HAT) |
| Ethernet | to the render workstation |
| Printed tags | AprilTag 36h11, 150–250 mm, on rigid flat board |

## Setup in six steps

Everything runs on the Pi in Docker. `data/` holds your config, calibration and map.

```bash
git clone <this repo> vptrack && cd vptrack
mkdir -p data && cp config/config.example.yaml data/config.yaml
docker compose build                       # once, a few minutes
alias vpt='docker compose run --rm --service-ports vptrack'
```

The status page is at `http://<pi-ip>:8080` during every step. Use it to aim,
check exposure and see what the tracker sees.

**1. Print tags.**
`vpt make-tags --ids 0-39 --size-mm 200 --out /data/tags` writes exact-scale
SVGs. Print at 100%, mount them flat, and **measure the printed black square**
with a ruler: that measurement sets the scale of everything.

**2. Put them up.** Spread them across the ceiling so the puck sees at least 4–6
from anywhere it will go; roughly one per square metre at 3–4 m ceiling height.
Random rotations are fine. **Tag 0 is the origin**: stick it with its printed top
edge (marked) pointing towards the front of your stage (your backdrop). Then
measure the floor-to-tag-0 height.

Stage axes are then: origin on the floor directly below tag 0, +Y towards the
backdrop, +X to stage right, Z up, metres. This is the same frame OpenTrackIO
uses, so nothing needs remapping in Unreal.

**3. Calibrate the puck's lens.** Print the board from `vpt make-board --out /data/board.png`
on rigid card, measure a square and a marker, then:

```bash
vpt calibrate --config /data/config.yaml --square-mm 30.0 --marker-mm 22.0
```

Move the board slowly through the whole image, **including the corners**,
tilted different ways. It collects 30 views and reports RMS (aim for below 0.3 px)
and coverage. Wherever the board never reached, tags are ignored rather than
trusted. For lenses wider than ~110° diagonal, try `--model fisheye`.
Alternatively, enter values solved in Blender (see `config/intrinsics.blender.example.yaml`).

**4. Map the ceiling.**

```bash
vpt record --config /data/config.yaml --seconds 240
vpt build-map --config /data/config.yaml --origin-height-m 3.45 --tag-size-mm 200 --level \
    --check 0,7,2415      # optional: tape-measured distance between tags 0 and 7, in mm
```

While recording, walk the puck slowly under every tag, at different heights and
tilts, passing tag 0 several times. Longer walks make better maps (in
simulation, doubling the walk roughly halved the remaining map error). `--level`
treats the average tag normal as vertical, which is usually more trustworthy than
one tag being stuck on perfectly flat. Tags with high error are listed; check
they aren't peeling. `build-map` is a few minutes on a Pi; it also runs fine on a
laptop with `pip install .`.

**5. Measure the mount.** In `data/config.yaml` under `mount:`, say which way
the puck faces and where the cine lens's entrance pupil is relative to the puck's
lens, in millimetres along the cine camera's right / up / forward. The lens
manufacturer's entrance pupil position is the best starting point; Phase 2
will measure this automatically.

**6. Run.** `docker compose up -d` starts tracking on boot from then on.

## Unreal Engine

1. Enable the Live Link and **Live Link OpenTrackIO** plugins.
2. In the Live Link window, add an OpenTrackIO source on port 55555 (vptrack
   multicasts to `239.135.1.1` by default; or set `outputs.opentrackio.host` to the
   workstation's IP).
3. Add a **Live Link Controller** component to your CineCameraActor and choose the
   vptrack subject.
4. Set the focal length and filmback on the CineCameraActor by hand (Phase 1 sends pose only).

For older engines or other software, enable `outputs.freed` and use Live Link FreeD
(default port 40000). FreeD's axis and sign conventions differ between receivers,
so verify once (walk forward 1 m, pan right) and flip axes in the config if needed.

## Blender

Install `blender/vptrack_receiver.py` as an add-on, enable `outputs.osc` with your
machine's IP, then in the 3D Viewport sidebar (N) pick the camera and press Start.
The pose is applied to the camera's local transform, so parent it to an Empty to
place the stage anywhere in your scene. "Record keyframes" captures a take while
the timeline plays.

## Accuracy

Measured in simulation with an imperfect ceiling (tags not quite flat, level or
on a grid), a strongly distorted ~2.8 mm lens, and image noise. Real-world numbers
will differ: these show the method works and where the error comes from.

| | Result |
|---|---|
| Map from rendered images (300-frame walk) | tag corners within 0.55 mm median; scale correct to 0.02% |
| Moving camera, per frame, rendered images | 0.013° median, 0.047° p95 rotation; 1.6 mm median, 2.7 mm p95 position |
| Locked-off, after averaging | ~0.001° |
| Lens calibration | rays within 0.2 px median of the true lens |
| Full CLI workflow (record → build-map → run) on rendered images | map 0.55 mm median; new take 0.017° median, 0.025° max rotation, 1.2 mm median position |

To put that in context: with a 50 mm lens on Super 35 at 4K, 0.01° is about 1.5 px
on the background. Locked-off shots comfortably beat that, and moving shots are close
to it at the median. The tail (p95) is where to improve next: bigger or more tags,
longer mapping walks, and IMU fusion (roadmap). These are simulated numbers; real
lenses, lighting and mounts will add error, so measure on your own stage.

## Notes on accuracy (worth knowing)

* **Corner refinement matters.** OpenCV's default gradient-based refinement
  (`subpix`) pulls the outer corners of a slightly blurred tag ~0.2 px inwards.
  Tags look small, and the whole map comes out ~0.4% too large (about 9 mm at 2 m).
  vptrack therefore defaults to `apriltag` refinement, which fits lines to the tag
  edges and is unbiased and about half as noisy.
* **OpenCV reports AprilTag-refined corners +0.5 px off** (pixel-corner rather than
  pixel-centre convention), which would tilt every pose by ~0.05°. The detector
  measures this offset on a synthetic tag at start-up and removes it, so it stays
  correct if OpenCV changes. Verified on OpenCV 4.10 and 5.0.
* **Check your scale.** Tape-measure the centre-to-centre distance between two
  far-apart tags and pass it to `build-map --check 0,7,2415`; it warns above 0.2%.
  This catches print scaling and mis-measured tags too.
* A small consistent height offset (~1.5 mm in simulation) remains; it's well inside
  what the mount offset absorbs, but is on the list to understand.

## Conventions

* Stage: right-handed, Z up, metres, +Y forward (= OpenTrackIO).
* Rotations: pan (about Z), tilt (about X), roll (about Y), intrinsic, degrees
  (= OpenTrackIO). Pan positive turns left (right-hand rule).
* Cameras internally use OpenCV axes (x right, y down, z forward).
* The puck's lens model is trusted only over the region calibration covered;
  tag corners outside it are dropped.

## Tuning

* **Exposure**: start at 2000 µs and gain 4. If tags blur during fast moves,
  halve the exposure and double the gain. IR illumination with retroreflective
  tags can be added later without software changes beyond exposure.
* **Smoothing**: lower `min_cutoff_hz` for smoother slow moves; raise `beta_*` if fast moves lag.
* **Dropouts**: `tracking.min_tags: 2` is more robust, `1` keeps tracking in sparse areas.

## Roadmap

* Phase 2: on-board nodal offset (hand-eye) calibration and a calibration web UI.
* Lens encoder / FIZ data and lens distortion in OpenTrackIO.
* IMU fusion for smoother moving shots; timecode/genlock alignment.

## Development

```bash
pip install -e ".[dev]"
pytest                       # ~2 minutes
VPTRACK_SLOW=1 pytest tests/test_workflow.py   # full CLI workflow on rendered frames, ~6 minutes
```

Everything except camera capture runs on a desktop: set `camera.source` to a
video file or image folder.
