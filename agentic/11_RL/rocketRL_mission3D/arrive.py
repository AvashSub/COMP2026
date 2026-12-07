"""Arrival and landing on planet B: the landing network, asked to start
much higher and faster.

The original landing network starts ~10 km up, falling at 40-80 m/s. A
rocket arriving from planet A falls in from B's sphere of influence on a
hyperbola with 90-130 m/s of excess speed, so by the time the planner hands
over (35-45 km up) it is falling at ~160-200 m/s. That is a new starting
condition, so this is the experiment from the earlier question: does a
trained network learn a new start faster than a fresh one?

Frame: B's pad frame (pad at (0, 0, R_p)), planet B only. The dynamics,
observations and reward are exactly the landing notebook's (rocket3d.py);
only the start distribution, the episode length and the bounds change.

Curriculum: difficulty x in [0, 1] slides each start from the old landing
box (x = 0) to the arrival box (x = 1):

    altitude          lerp(9-11 km, 35-45 km)
    speed at start    lerp(40-80 m/s, from v_inf = 90-130 m/s by vis-viva)
    aim on the ground lerp(+-400 m, +-2 km along track / +-1 km across)
    impact angle      lerp(up to 25 deg, up to 6 deg from vertical)
    propellant        lerp(500 kg, 330-480 kg)

Each start is built backwards: pick where and how steeply the unpowered
rocket would hit the ground, then integrate the fall backwards in time to
the start altitude. So every start is an exact ballistic path through the
chosen aim point, at any altitude.
"""

import sys
import numpy as np

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rocket3d as R      # noqa: E402
import world as W         # noqa: E402


class ArrParams(R.Params):
    t_max = 420.0
    r_max = 80000.0
    h_max = 70000.0
    m_fuel0 = 500.0           # normalisation of the fuel observation, as trained


P = ArrParams()
N_OBS = R.N_OBS


def _lerp(a, b, x):
    return a + (b - a) * x


def ballistic_start(h0, v0, aim, gamma, az, GM=W.GM_P, Rp=W.R_P, dt=0.25):
    """Start states (r, v) at altitude h0 with speed v0 whose engine-off fall
    hits the ground at the surface point `aim` (x, y offsets from the pad, m),
    gamma from vertical, heading az. Integrate backwards in time."""
    n = h0.size
    p = np.stack([aim[:, 0], aim[:, 1], np.full(n, Rp)], 1)
    u = p / np.linalg.norm(p, axis=1, keepdims=True)
    e1, e2 = R.tangent_basis(u)
    r0 = Rp + h0
    eps = 0.5 * v0**2 - GM / r0
    vs = np.sqrt(2 * (eps + GM / Rp))                     # speed at the ground
    d = (-np.cos(gamma)[:, None] * u
         + np.sin(gamma)[:, None] * (np.cos(az)[:, None] * e1 + np.sin(az)[:, None] * e2))
    r = Rp * u
    v = -vs[:, None] * d                                  # reversed velocity
    done = np.zeros(n, bool)
    for _ in range(20000):
        a = -GM * r / np.linalg.norm(r, axis=1, keepdims=True) ** 3
        vh = v + 0.5 * dt * a
        rn = r + dt * vh
        a2 = -GM * rn / np.linalg.norm(rn, axis=1, keepdims=True) ** 3
        vn = vh + 0.5 * dt * a2
        cross = ~done & (np.linalg.norm(rn, axis=1) >= r0)
        # stop exactly at r0 by linear interpolation in the step
        if cross.any():
            ra = np.linalg.norm(r[cross], axis=1); rb = np.linalg.norm(rn[cross], axis=1)
            f = ((r0[cross] - ra) / np.maximum(rb - ra, 1e-9))[:, None]
            r[cross] = r[cross] + f * (rn[cross] - r[cross])
            v[cross] = v[cross] + f * (vn[cross] - v[cross])
            done |= cross
        live = ~done
        r[live] = rn[live]; v[live] = vn[live]
        if done.all():
            break
    return r, -v


def reset(n, rng, difficulty=1.0, par=P):
    d = float(difficulty)
    # each start's own difficulty: a band sliding from 0 to d (as in the launch)
    x = d * (1.0 - rng.uniform(0, 1, n) * (1.0 - d)) if d < 1 else np.ones(n)
    h0 = _lerp(rng.uniform(9e3, 11e3, n), rng.uniform(35e3, 45e3, n), x)
    r0 = W.R_P + h0
    vinf = rng.uniform(90.0, 130.0, n)
    v_arr = np.sqrt(vinf**2 + 2 * W.GM_P / r0)
    v0 = _lerp(rng.uniform(40.0, 80.0, n), v_arr, x)
    aim = np.stack([rng.uniform(-1, 1, n) * _lerp(400.0, 2000.0, x),
                    rng.uniform(-1, 1, n) * _lerp(400.0, 1000.0, x)], 1)
    gamma = rng.uniform(0, 1, n) * np.deg2rad(_lerp(25.0, 6.0, x))
    az = rng.uniform(0, 2 * np.pi, n)
    r, v = ballistic_start(h0, v0, aim, gamma, az)

    u0 = r / np.linalg.norm(r, axis=1, keepdims=True)
    e1, e2 = R.tangent_basis(u0)
    tilt = rng.uniform(np.pi - par.nose_down_cone, np.pi, n)       # nose at the planet
    phi = rng.uniform(0, 2 * np.pi, n)
    b = (np.cos(tilt)[:, None] * u0
         + np.sin(tilt)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
    q = R.q_from_z_to(b)
    w = rng.uniform(*par.w0, size=(n, 3)); w[:, 2] = 0.0
    mf = _lerp(np.full(n, 500.0), rng.uniform(330.0, 480.0, n), x)
    return R.State(r, v, q, w, mf)


def tile(s0, pop):
    return R.State(np.tile(s0.r, (pop, 1)), np.tile(s0.v, (pop, 1)), np.tile(s0.q, (pop, 1)),
                   np.tile(s0.w, (pop, 1)), np.tile(s0.mf, pop))


def rollout(policy, s, par=P, record=False):
    out = R.rollout(policy, s, par, record=record)
    out["success"] = out["landed"]
    return out
