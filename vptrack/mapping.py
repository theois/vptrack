"""Build the ceiling tag map from a recorded walk-around (survey-free).

Stage frame definition (all from one tape measure):
  * The ORIGIN TAG defines the stage. Its centre is at (0, 0, height) where
    `height` is the measured floor-to-tag distance, so stage (0,0,0) is the
    floor point directly below it.
  * Stick it so the printed TOP edge of the tag points towards stage forward
    (+Y, e.g. your backdrop). +X is then stage right, Z is up.
  * Scale comes from the printed tag size, so measure the printed black square.
  * Optional `level=True` assumes the ceiling tags are roughly level and uses
    their average normal as vertical, which is more robust than trusting a
    single tag to be stuck on perfectly flat.

Algorithm: chain poses outward from the origin tag (camera from known tags,
then new tags from posed cameras), then jointly refine every camera and tag
pose by minimising corner reprojection error (sparse bundle adjustment),
drop outlier observations, and refine again.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from .geometry import inv_T, make_T, rodrigues, rotvec
from .intrinsics import Intrinsics
from .tags import Tag, TagMap, tag_local_corners

log = logging.getLogger("vptrack.mapping")

ORIGIN_R = np.diag([-1.0, 1.0, -1.0])   # tag faces down; printed top edge -> stage +Y


# ------------------------------------------------------------------ session IO
def save_session(path, frames: list[dict[int, np.ndarray]], meta: dict | None = None):
    with open(path, "w") as f:
        f.write(json.dumps({"meta": meta or {}}) + "\n")
        for d in frames:
            f.write(json.dumps({str(k): np.round(v, 3).tolist() for k, v in d.items()}) + "\n")


def load_session(path) -> tuple[list[dict[int, np.ndarray]], dict]:
    lines = Path(path).read_text().splitlines()
    meta = json.loads(lines[0]).get("meta", {})
    frames = [{int(k): np.array(v, dtype=float) for k, v in json.loads(l).items()} for l in lines[1:] if l]
    return frames, meta


# ------------------------------------------------------------------ helpers
def _ippe(K, size, img4):
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(tag_local_corners(size), img4, K, None,
                                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return []
    out = [(float(e), make_T(rodrigues(r.ravel()), t.ravel())) for r, t, e in zip(rvecs, tvecs, np.ravel(errs))]
    return sorted(out, key=lambda x: x[0])


def _area(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


class MapBuilder:
    def __init__(self, intr: Intrinsics, origin_id: int, origin_height_m: float,
                 tag_size_m: float, tag_sizes: dict[int, float] | None = None):
        self.intr = intr
        self.K = intr.K
        self.origin_id = origin_id
        self.origin_height = origin_height_m
        self.default_size = tag_size_m
        self.sizes = tag_sizes or {}

    def size(self, tid):
        return self.sizes.get(tid, self.default_size)

    # -------------------------------------------------------------- init
    def _initialise(self, frames):
        T_tag = {self.origin_id: make_T(ORIGIN_R, [0, 0, self.origin_height])}
        T_cam: dict[int, np.ndarray] = {}           # frame index -> T_stage_cam
        for allow_single in (False, True, False, True):
            progress = True
            while progress:
                progress = False
                # 1. pose frames from known tags
                for fi, dets in enumerate(frames):
                    if fi in T_cam:
                        continue
                    known = [t for t in dets if t in T_tag]
                    if len(known) >= 2:
                        obj = np.concatenate([tag_local_corners(self.size(t)) @ T_tag[t][:3, :3].T + T_tag[t][:3, 3]
                                              for t in known])
                        img = np.concatenate([dets[t] for t in known])
                        ok, rv, tv = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_SQPNP)
                        if ok:
                            T_cam[fi] = inv_T(make_T(rodrigues(rv.ravel()), tv.ravel()))
                            progress = True
                    elif len(known) == 1 and allow_single:
                        t = known[0]
                        sols = _ippe(self.K, self.size(t), dets[t])
                        if sols and (len(sols) < 2 or sols[1][0] > 3 * max(sols[0][0], 1e-3)):
                            T_cam[fi] = T_tag[t] @ inv_T(sols[0][1])
                            progress = True
                # 2. initialise unknown tags from posed frames, best view wins
                cands: dict[int, tuple[float, np.ndarray]] = {}
                for fi, T in T_cam.items():
                    for t, c in frames[fi].items():
                        if t in T_tag:
                            continue
                        sols = _ippe(self.K, self.size(t), c)
                        if not sols:
                            continue
                        ratio = sols[1][0] / max(sols[0][0], 1e-6) if len(sols) > 1 else 100.0
                        score = _area(c) * min(ratio, 20.0)
                        if t not in cands or score > cands[t][0]:
                            cands[t] = (score, T @ sols[0][1])
                for t, (_, T) in cands.items():
                    T_tag[t] = T
                    progress = True
        return T_tag, T_cam

    # -------------------------------------------------------------- bundle adjustment
    def _bundle_adjust(self, frames, frame_ids, T_tag, T_cam, obs_mask=None, max_nfev=100):
        tag_ids = sorted(t for t in T_tag if t != self.origin_id)
        tag_idx = {t: i + 1 for i, t in enumerate(tag_ids)}     # 0 = fixed origin
        tag_idx[self.origin_id] = 0
        cam_idx = {f: i for i, f in enumerate(frame_ids)}

        o_cam, o_tag, o_img, o_loc, o_key = [], [], [], [], []
        for f in frame_ids:
            for t, c in frames[f].items():
                if t not in tag_idx or (obs_mask is not None and not obs_mask.get((f, t), True)):
                    continue
                o_cam.append(cam_idx[f]); o_tag.append(tag_idx[t]); o_img.append(c)
                o_loc.append(tag_local_corners(self.size(t))); o_key.append((f, t))
        o_cam, o_tag = np.array(o_cam), np.array(o_tag)
        o_img, o_loc = np.array(o_img), np.array(o_loc)
        nc, nt, no = len(frame_ids), len(tag_ids), len(o_cam)

        x0 = np.zeros(6 * (nc + nt))
        for f, i in cam_idx.items():
            Tcw = inv_T(T_cam[f])
            x0[6 * i:6 * i + 3] = rotvec(Tcw[:3, :3]); x0[6 * i + 3:6 * i + 6] = Tcw[:3, 3]
        for t in tag_ids:
            j = nc + tag_idx[t] - 1
            x0[6 * j:6 * j + 3] = rotvec(T_tag[t][:3, :3]); x0[6 * j + 3:6 * j + 6] = T_tag[t][:3, 3]
        R0 = T_tag[self.origin_id][:3, :3]; t0 = T_tag[self.origin_id][:3, 3]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]

        def residuals(x):
            cams = x[:6 * nc].reshape(nc, 6)
            tags = x[6 * nc:].reshape(nt, 6)
            Rcw = rodrigues(cams[:, :3]); tcw = cams[:, 3:]
            Rwt = np.concatenate([R0[None], rodrigues(tags[:, :3]) if nt else np.zeros((0, 3, 3))])
            twt = np.concatenate([t0[None], tags[:, 3:]])
            Xw = np.einsum("nij,nkj->nki", Rwt[o_tag], o_loc) + twt[o_tag][:, None, :]
            Xc = np.einsum("nij,nkj->nki", Rcw[o_cam], Xw) + tcw[o_cam][:, None, :]
            z = np.where(np.abs(Xc[..., 2]) < 1e-6, 1e-6, Xc[..., 2])
            u = fx * Xc[..., 0] / z + cx
            v = fy * Xc[..., 1] / z + cy
            return (np.stack([u, v], -1) - o_img).ravel()

        rows, cols = [], []
        r8 = np.arange(8)
        for k in range(no):
            cc = 6 * o_cam[k] + np.arange(6)
            rows.append(np.repeat(8 * k + r8, 6)); cols.append(np.tile(cc, 8))
            if o_tag[k] > 0:
                tc = 6 * (nc + o_tag[k] - 1) + np.arange(6)
                rows.append(np.repeat(8 * k + r8, 6)); cols.append(np.tile(tc, 8))
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(8 * no, x0.size))

        # Plain least squares: robustness comes from explicit outlier rejection between
        # passes, which converges far faster than a robust loss with the sparse solver.
        res = least_squares(residuals, x0, jac_sparsity=A, x_scale=1.0, method="trf",
                            max_nfev=max_nfev)
        log.info("BA: %d cams, %d tags, %d obs | status %d, nfev %d, cost %.1f", nc, nt, no, res.status, res.nfev, res.cost)
        r = res.fun.reshape(no, 4, 2)
        obs_rms = np.sqrt((r ** 2).sum(-1).mean(-1))

        x = res.x
        T_tag_new = {self.origin_id: T_tag[self.origin_id]}
        for t in tag_ids:
            j = nc + tag_idx[t] - 1
            T_tag_new[t] = make_T(rodrigues(x[6 * j:6 * j + 3]), x[6 * j + 3:6 * j + 6])
        T_cam_new = {}
        for f, i in cam_idx.items():
            T_cam_new[f] = inv_T(make_T(rodrigues(x[6 * i:6 * i + 3]), x[6 * i + 3:6 * i + 6]))
        per_obs = dict(zip(o_key, obs_rms))
        return T_tag_new, T_cam_new, per_obs

    # -------------------------------------------------------------- public
    def build(self, raw_frames: list[dict[int, np.ndarray]], max_frames: int = 1000,
              outlier_px: float = 2.0, level: bool = False) -> TagMap:
        frames = []
        for f in raw_frames:
            d = {}
            for t, c in f.items():
                und, ok = self.intr.undistort_checked(c)
                if ok.all():
                    d[t] = und
            frames.append(d)
        frames = [f for f in frames if len(f) >= 2]
        if not any(self.origin_id in f for f in frames):
            raise RuntimeError(f"origin tag {self.origin_id} never seen together with another tag")
        log.info("%d usable frames", len(frames))

        T_tag, T_cam = self._initialise(frames)
        log.info("initialised %d tags from %d frames", len(T_tag), len(T_cam))

        posed = sorted(T_cam)
        if len(posed) > max_frames:
            # keep frames evenly, but always keep those that see rarely-seen tags
            counts: dict[int, int] = {}
            for f in posed:
                for t in frames[f]:
                    counts[t] = counts.get(t, 0) + 1
            keep = set(posed[i] for i in np.linspace(0, len(posed) - 1, max_frames).astype(int))
            keep |= {f for f in posed if any(counts[t] < 10 for t in frames[f])}
            posed = sorted(keep)

        mask = None
        for rnd in range(3):
            T_tag, T_cam, per_obs = self._bundle_adjust(frames, posed, T_tag, T_cam, obs_mask=mask)
            med = float(np.median(list(per_obs.values())))
            thresh = max(outlier_px, 3 * med)
            new_mask = {k: v <= thresh for k, v in per_obs.items()}
            n_out = sum(not v for v in new_mask.values())
            log.info("pass %d: median obs RMS %.3f px, %d outliers > %.2f px", rnd + 1, med, n_out, thresh)
            if n_out == 0:
                break
            mask = {**(mask or {}), **new_mask}
            per_obs = {k: v for k, v in per_obs.items() if new_mask[k]}

        if level:
            T_tag = self._level(T_tag)

        tm = TagMap(meta={"origin_tag": self.origin_id, "origin_height_m": self.origin_height,
                          "frames_used": len(posed), "levelled": level})
        for t, T in T_tag.items():
            vals = [v for (f, tt), v in per_obs.items() if tt == t]
            tm.tags[t] = Tag(t, self.size(t), T[:3, :3], T[:3, 3], len(vals),
                             float(np.sqrt(np.mean(np.square(vals)))) if vals else None)
        all_rms = np.array(list(per_obs.values()))
        tm.meta["obs_rms_px_median"] = float(np.median(all_rms))
        log.info("final: %d tags, median observation RMS %.3f px", len(tm.tags), tm.meta["obs_rms_px_median"])
        return tm

    def _level(self, T_tag):
        normals = np.array([T[:3, 2] for T in T_tag.values()])   # tag z points down
        up = -normals.mean(0); up /= np.linalg.norm(up)
        ez = np.array([0.0, 0.0, 1.0])
        axis = np.cross(up, ez); s = np.linalg.norm(axis); c = float(np.dot(up, ez))
        A = np.eye(3) if s < 1e-12 else rodrigues(axis / s * np.arctan2(s, c))
        o = T_tag[self.origin_id][:3, 3]
        shift = np.array([0, 0, self.origin_height]) - A @ o
        return {t: make_T(A @ T[:3, :3], A @ T[:3, 3] + shift) for t, T in T_tag.items()}
