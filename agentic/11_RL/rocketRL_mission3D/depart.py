"""Departure: leave the parking orbit around A on the right escape hyperbola.

The task
--------
The rocket starts in the 3 km parking orbit, where the launch network left it.
The mission planner gives it a target: the velocity it should have once it is
far from A, the hyperbolic excess velocity v_inf* (a vector). The episode
works in the *target frame*: planet A's frame rotated about y so that v_inf*
points along +x. In this frame the geometry is always the same, so the
network only has to learn one manoeuvre:

    coast to the right point of the orbit, turn prograde, burn ~100 m/s,
    cut the engine when the escape hyperbola's asymptotic velocity matches
    v_inf*, and stop rotating.

Where to burn: a hyperbola with periapsis radius r_p and excess speed v_inf
has eccentricity e = 1 + r_p v_inf^2 / GM, and its outgoing asymptote is
nu_inf = arccos(-1/e) (about 150 deg) past periapsis. For the asymptote to
point along +x (orbit angle 90 deg) the periapsis, where the burn goes, must be
at orbit angle theta_p = 90 deg - nu_inf, about -39 deg. The episode starts
25-70 deg of orbit (38-108 s) before that point.

Dynamics: rocket3d's 6-DoF rigid body and kick-drift-kick step, planet A
only (the star's tide is 0.13% of A's pull in the parking orbit; the full mission
run adds it).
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


class DepParams(R.Params):
    m_fuel0 = W.TANK          # only used to normalise the fuel observation
    t_max = 160.0
    vinf_range = (110.0, 150.0)   # m/s, target |v_inf*|
    lead_range = (np.deg2rad(25.0), np.deg2rad(70.0))   # start this far before theta_p
    fuel_range = (380.0, 660.0)   # kg left after the launch (the spin-free launch leaves ~620)
    vinf_tol = 1.0            # m/s  success: |v_inf - v_inf*| below this ...
    w_tol = 0.05              # rad/s ... and the rocket not rotating


P = DepParams()
WINDOW_AFTER = 30.0   # s: the window closes this long after the ideal burn point
BANK = None


def _bank():
    global BANK
    if BANK is None:
        import os
        f = os.environ.get("DEP_BANK", os.path.join(_here, "cache", "bank_launch500.npz"))
        BANK = dict(np.load(f))
    return BANK


class DState(R.State):
    __slots__ = ("vt", "crashed", "deadline", "x")

    def copy(self):
        s = DState(self.r.copy(), self.v.copy(), self.q.copy(), self.w.copy(), self.mf.copy())
        s.alive = self.alive.copy(); s.t = self.t; s.fuel_used = self.fuel_used.copy()
        s.g_int = self.g_int.copy(); s.vt = self.vt.copy(); s.crashed = self.crashed.copy()
        s.deadline = self.deadline.copy(); s.x = self.x.copy()
        return s


def q_about_y(alpha):
    alpha = np.asarray(alpha, float)
    z = np.zeros_like(alpha)
    return np.stack([np.cos(alpha / 2), z, np.sin(alpha / 2), z], -1)


def rotate_state(r, v, q, alpha):
    """Rotate planet-frame vectors and attitudes by alpha (per row) about +y."""
    c, s = np.cos(alpha)[:, None], np.sin(alpha)[:, None]

    def rv(x):
        return np.stack([c[:, 0] * x[:, 0] + s[:, 0] * x[:, 2], x[:, 1],
                         -s[:, 0] * x[:, 0] + c[:, 0] * x[:, 2]], -1)
    from rocket_orbit import q_mul
    return rv(r), rv(v), q_mul(q_about_y(alpha), q)


def theta_p(vinf):
    """Orbit angle of the ideal (impulsive) burn point in the target frame."""
    return 0.5 * np.pi - W.hyperbola_periapsis_angle(vinf)


def make_state(r, v, q, w, mf, vt, deadline=None, after=WINDOW_AFTER):
    s = DState(r, v, q, w, mf)
    s.vt = np.asarray(vt, float)
    s.crashed = np.zeros(s.n, bool)
    if deadline is None:
        # time to reach the burn point on a circular orbit, plus WINDOW_AFTER
        go = np.mod(theta_p(s.vt) - W.angle_of(r), 2 * np.pi)
        deadline = go / (W.V_PARK / W.R_PARK) + after
    s.deadline = np.minimum(np.asarray(deadline, float), P.t_max)
    s.x = np.ones(s.n)          # curriculum position (1 = the real task)
    return s


def reset(n, rng, difficulty=1.0, par=P):
    """Real parking-orbit states from the launch network, rotated so that each
    one is `lead` radians of orbit before the burn point of its target.

    Curriculum (difficulty d < 1): each start gets its own x in a band that
    slides from 0 to 1, and x blends two things. The lead angle goes from
    0-6 deg (the burn starts almost at once) to the real 25-70 deg, and the
    nose goes from pointing prograde to the attitude the launch left it in.
    So the first lesson is just 'burn the right amount', then 'point and burn',
    and only later 'wait for the right moment'."""
    d = float(difficulty)
    x = d * (1.0 - rng.uniform(0, 1, n) * (1.0 - d)) if d < 1 else np.ones(n)
    b = _bank()
    idx = rng.integers(0, b["r"].shape[0], n)
    r, v, q, w = b["r"][idx], b["v"][idx], b["q"][idx], b["w"][idx]
    vt = rng.uniform(*par.vinf_range, n)
    lead = (1 - x) * rng.uniform(0.0, np.deg2rad(6.0), n) + x * rng.uniform(*par.lead_range, n)
    alpha = (theta_p(vt) - lead) - W.angle_of(r)
    r, v, q = rotate_state(r, v, q, alpha)
    if (x < 1).any():
        zb = R.q_body_axis(q)
        pro = v / np.linalg.norm(v, axis=1, keepdims=True)
        jit = rng.normal(0, np.deg2rad(3.0), (n, 3))
        bnew = (1 - x)[:, None] * (pro + jit) + x[:, None] * zb
        bnew /= np.linalg.norm(bnew, axis=1, keepdims=True)
        qn = R.q_from_z_to(bnew)
        roll = rng.uniform(0, 2 * np.pi, n)
        from rocket_orbit import q_mul
        qroll = np.stack([np.cos(roll / 2), np.zeros(n), np.zeros(n), np.sin(roll / 2)], -1)
        qn = q_mul(qn, qroll)
        q = np.where((x < 1)[:, None], qn, q)
    mf = rng.uniform(*par.fuel_range, n)
    # the window also starts short: 10 s after the burn point at x = 0, so a
    # random network's ~50% throttle adds up to roughly the right burn
    st = make_state(r, v, q, w.copy(), mf, vt, after=10.0 + (WINDOW_AFTER - 10.0) * x)
    st.x = x
    return st


def tile(s0, pop):
    s = make_state(np.tile(s0.r, (pop, 1)), np.tile(s0.v, (pop, 1)), np.tile(s0.q, (pop, 1)),
                   np.tile(s0.w, (pop, 1)), np.tile(s0.mf, pop), np.tile(s0.vt, pop),
                   np.tile(s0.deadline, pop))
    s.x = np.tile(s0.x, pop)
    return s


# ----------------------------------------------------------------------
# Errors, observations, reward
# ----------------------------------------------------------------------

def target_vec(s):
    return np.stack([s.vt, np.zeros(s.n), np.zeros(s.n)], -1)


def errors(s):
    """err_v: |v_inf - v_inf*| in m/s (v_inf = 0 while still bound);
    err_c: |C3 - C3*| with C3 = 2 eps = v_inf^2 for hyperbolas."""
    vi = W.v_inf_vector(s.r, s.v)
    eps, _, _ = W.elements(s.r, s.v)
    err_v = np.linalg.norm(vi - target_vec(s), axis=1)
    err_c = np.abs(2.0 * eps - s.vt**2)
    return err_v, err_c, vi


N_OBS = 27


def observe(s, par=P):
    err_v, err_c, vi = errors(s)
    dv = vi - target_vec(s)
    eps, _, _ = W.elements(s.r, s.v)
    th = W.angle_of(s.r)
    go = np.angle(np.exp(1j * (theta_p(s.vt) - th)))      # wrapped angle to the burn point
    b = R.q_body_axis(s.q)
    bx = R.q_body_x(s.q)
    return np.concatenate([
        s.r / W.R_PARK,
        s.v / W.V_PARK,
        b, bx,
        s.w / 0.5,
        (s.mf / par.m_fuel0)[:, None],
        dv / 20.0,
        np.tanh(dv / 2.0),
        ((2.0 * eps - s.vt**2) / s.vt**2)[:, None] / 8.0,
        np.tanh((2.0 * eps - s.vt**2) / 300.0)[:, None],
        (s.vt / 130.0)[:, None],
        go[:, None],
        np.clip((s.deadline - s.t) / 60.0, 0.0, 3.0)[:, None],
    ], axis=1)


class Reward:
    w_coarse = 100.0   # x (err_v / v_inf*) and x (err_c / err_c at the start)
    w_fine = 10.0      # x log(1 + err_v / 0.3 m/s)
    v_s = 0.3
    w_fuel = 0.3       # per second at full throttle
    w_spin = 0.5       # per second x |omega|
    w_spin_end = 10.0  # x log(1 + |omega| / 0.02)
    r_ok = 100.0       # success bonus
    p_crash = 100.0


RW = Reward()


def potential(s, c0, rw=RW):
    """Phi <= 0, zero on target. The coarse terms are 1 each in the parking
    orbit and capped at 2, so a wild over-burn is no worse than twice 'never
    burned': otherwise the first random networks, which burn far too long,
    would all lose to doing nothing, and switching the engine off for good
    would be the first thing learned (what happened in the first attempt)."""
    err_v, err_c, _ = errors(s)
    coarse = np.minimum(err_v / s.vt, 2.0) + np.minimum(err_c / c0, 2.0)
    return -rw.w_coarse * coarse - rw.w_fine * np.log1p(err_v / rw.v_s)


def rollout(policy, s, par=P, rw=RW, record=False):
    """Fly until the window closes (each rocket's own deadline: WINDOW_AFTER
    seconds after it passes the ideal burn point). Return = final potential (how close the escape
    hyperbola is to the target) - fuel - spinning, + bonus, - crash. There is
    no running potential term: burning early would then pay off by itself, and
    the whole point is to wait for the right place."""
    n = s.n
    reward = np.zeros(n)
    _, c0, _ = errors(s)
    keys = ("t", "r", "v", "q", "w", "mf", "thr", "dx", "dy")
    traj = {k: [] for k in keys} if record else None
    for _ in range(int(round(par.t_max / par.dt))):
        if record:
            traj["t"].append(s.t)
            for k in ("r", "v", "q", "w", "mf"):
                traj[k].append(getattr(s, k).copy())
        live = s.alive.copy()
        u = policy(observe(s, par))
        thr, dx, dy = R.step(s, u, par)
        if record:
            traj["thr"].append(thr.copy()); traj["dx"].append(dx.copy()); traj["dy"].append(dy.copy())
        spin = np.linalg.norm(s.w, axis=1)
        reward -= np.where(live, (rw.w_fuel * thr + s.x * rw.w_spin * spin) * par.dt, 0.0)
        hit = s.alive & (np.linalg.norm(s.r, axis=1) <= W.R_P)
        s.crashed |= hit
        s.alive &= ~hit & (s.t < s.deadline - 1e-9)
        if not s.alive.any():
            break
    err_v, err_c, vi = errors(s)
    spin = np.linalg.norm(s.w, axis=1)
    ok = (err_v < par.vinf_tol) & (spin < par.w_tol) & ~s.crashed
    reward += potential(s, c0, rw)
    # the spin costs are phased in with the curriculum (x): early on a random
    # network that burns also tumbles, and if tumbling cost more than never
    # burning, the first thing learned would be to leave the engine off
    reward -= s.x * rw.w_spin_end * np.log1p(spin / 0.02)
    reward += rw.r_ok * ok
    reward -= rw.p_crash * s.crashed
    out = dict(reward=reward, success=ok, err_v=err_v, err_c=err_c, vinf=vi, spin=spin,
               fuel_used=s.fuel_used, crashed=s.crashed, state=s)
    if record:
        out["traj"] = {k: np.array(v) for k, v in traj.items()}
    return out
