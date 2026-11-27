# Changelog

## 0.2.0
* **Map scale fix.** Default corner refinement is now `apriltag` (was `subpix`, which
  shrank tags ~0.2 px and scaled maps ~0.4%).
* AprilTag-refined corners are corrected for OpenCV's +0.5 px convention offset,
  measured automatically at start-up.
* `build-map --check A,B,MM` verifies map scale against a tape measurement.
* `build-map` warns if a session was recorded with biased corner refinement.
* Lens models record the region calibration covered; tags outside it, or where a
  polynomial model folds back on itself, are ignored instead of trusted.

## 0.1.0
* Phase 1: tracking, survey-free mapping, ChArUco calibration, OpenTrackIO / FreeD /
  OSC outputs, status page, Docker deployment, Blender add-on.
