"""Progressive refinement of the puck pose.

Two mechanisms, both optional:
  * One Euro filter: heavy smoothing when the camera is slow, light when it is fast.
  * Stationary averaging: once the camera has been still for `window` frames the
    output becomes the running mean of every raw pose since it stopped, so a
    locked-off shot gets steadily more precise (noise falls as 1/sqrt(N)).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .geometry import matrix_from_quat, quat_from_matrix


class OneEuro:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-4)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


def _align(q, ref):
    return -q if np.dot(q, ref) < 0 else q


class PoseRefiner:
    def __init__(self, enabled=True, min_cutoff_hz=1.0, beta_pos=20.0, beta_rot=40.0,
                 stationary_averaging=True, stationary_window=15, stationary_pos_mm=1.5,
                 stationary_rot_deg=0.03, stationary_max_frames=600, reset_after_s=0.5):
        self.enabled = enabled
        self.f_pos = OneEuro(min_cutoff_hz, beta_pos)
        self.f_rot = OneEuro(min_cutoff_hz, beta_rot)
        self.stat_enabled = stationary_averaging
        self.win = deque(maxlen=max(3, stationary_window))
        self.pos_tol = stationary_pos_mm / 1000.0
        self.rot_tol = np.radians(stationary_rot_deg) / 2.0   # quaternion units
        self.max_n = stationary_max_frames
        self.reset_after = reset_after_s
        self._sum_p = self._sum_q = None
        self._n = 0
        self._last_t = None
        self._qref = None
        self.stationary = False

    def _reset(self):
        self.f_pos.reset()
        self.f_rot.reset()
        self.win.clear()
        self._n = 0
        self.stationary = False

    def update(self, R: np.ndarray, t: np.ndarray, t_s: float) -> tuple[np.ndarray, np.ndarray]:
        if not self.enabled:
            return R, t
        if self._last_t is not None and t_s - self._last_t > self.reset_after:
            self._reset()            # tracking was lost for a while: start fresh
        self._last_t = t_s

        q = quat_from_matrix(R)
        if self._qref is None:
            self._qref = q
        q = _align(q, self._qref)
        self._qref = q

        p_f = self.f_pos(t, t_s)
        q_f = self.f_rot(q, t_s)
        out_p, out_q = p_f, q_f

        if self.stat_enabled:
            self.win.append((np.asarray(t, float), q))
            still = False
            if len(self.win) == self.win.maxlen:
                P = np.array([w[0] for w in self.win])
                Q = np.array([w[1] for w in self.win])
                still = (np.max(np.linalg.norm(P - P.mean(0), axis=1)) < self.pos_tol and
                         np.max(np.linalg.norm(Q - Q.mean(0), axis=1)) < self.rot_tol)
            if still:
                if not self.stationary:
                    self.stationary = True
                    P = np.array([w[0] for w in self.win])
                    Q = np.array([w[1] for w in self.win])
                    self._sum_p, self._sum_q, self._n = P.sum(0), Q.sum(0), len(P)
                elif self._n < self.max_n:
                    self._sum_p = self._sum_p + t
                    self._sum_q = self._sum_q + q
                    self._n += 1
                out_p = self._sum_p / self._n
                out_q = self._sum_q / self._n
            else:
                self.stationary = False

        out_q = out_q / np.linalg.norm(out_q)
        return matrix_from_quat(out_q), np.asarray(out_p, float)

    @property
    def averaged_frames(self) -> int:
        return self._n if self.stationary else 0
