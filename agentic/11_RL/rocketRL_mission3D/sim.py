"""The 'truth' simulator for the full mission.

Training used each planet alone. The mission flies in the full system: the
rocket feels the star and both planets at all times. Near a planet the state
lives in that planet's (accelerating) frame and the other bodies enter as
tidal terms (world.accel_planet_frame); in cruise it lives in the star frame.

The rigid-body step is rocket3d.step with the gravity function swapped out.
"""

import sys
import numpy as np

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rocket3d as R          # noqa: E402
import world as W             # noqa: E402


def step_rb(s, u, par, accel, t):
    """rocket3d.step, but gravity = accel(r, t) (any callable)."""
    dt = par.dt
    live = s.alive
    thr, dx, dy, T, F_body, tau = R.thrust_and_torque(s, u, par)
    m = par.m_dry + s.mf
    a_thr = R.q_rotate(s.q, F_body) / m[:, None]
    g1 = accel(s.r, t)
    v_half = s.v + (a_thr + g1) * (0.5 * dt)
    r_new = s.r + v_half * dt
    g2 = accel(r_new, t + dt)
    v_new = v_half + (a_thr + g2) * (0.5 * dt)
    It, Ia = par.inertia(m)
    I = np.stack([It, It, Ia], axis=-1)
    alpha = (tau - np.cross(s.w, I * s.w)) / I
    w_new = s.w + alpha * dt
    q_new = R.q_normalize(s.q + R.q_derivative(s.q, w_new) * dt)
    dm = np.minimum(T / par.ve * dt, s.mf)
    L = live[:, None]
    s.r = np.where(L, r_new, s.r); s.v = np.where(L, v_new, s.v)
    s.q = np.where(L, q_new, s.q); s.w = np.where(L, w_new, s.w)
    s.mf = np.where(live, s.mf - dm, s.mf)
    s.fuel_used = np.where(live, s.fuel_used + dm, s.fuel_used)
    s.t += dt
    return thr, dx, dy


def planet_accel_fn(eph, which, t0):
    """accel(r_local, t_local) for a planet frame; t_local + t0 is mission time."""
    return lambda r, t: W.accel_planet_frame(r, t + t0, eph, which)


# ---- attitude helpers ----

def q_mul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def q_about_y(alpha):
    alpha = np.atleast_1d(np.asarray(alpha, float))
    z = np.zeros_like(alpha)
    return np.stack([np.cos(alpha / 2), z, np.sin(alpha / 2), z], -1)


def q_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def rot_vec_y(x, alpha):
    """Rotate vectors x (N, 3) by alpha about +y (orbit sense)."""
    c, s = np.cos(alpha), np.sin(alpha)
    return np.stack([c * x[..., 0] + s * x[..., 2], x[..., 1], -s * x[..., 0] + c * x[..., 2]], -1)


def slerp_towards(q, q_goal, max_angle):
    """Turn q toward q_goal by at most max_angle (reaction-wheel slew)."""
    d = np.sum(q * q_goal, axis=-1, keepdims=True)
    q_goal = np.where(d < 0, -q_goal, q_goal)
    d = np.abs(d)
    ang = 2 * np.arccos(np.clip(d, -1, 1))
    f = np.where(ang > 1e-9, np.minimum(1.0, max_angle / np.maximum(ang, 1e-12)), 1.0)
    th = np.arccos(np.clip(d, -1, 1))
    sth = np.sin(th)
    a = np.where(sth > 1e-9, np.sin((1 - f) * th) / np.maximum(sth, 1e-12), 1 - f)
    b = np.where(sth > 1e-9, np.sin(f * th) / np.maximum(sth, 1e-12), f)
    return R.q_normalize(a * q + b * q_goal), ang
