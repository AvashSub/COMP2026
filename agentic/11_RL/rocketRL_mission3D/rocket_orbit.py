"""Launch-to-orbit task on the same toy planet and rocket as rocket3d.py.

The rocket starts upright on the pad at the north pole, P_pad = (0, 0, R_p),
and has to reach a circular orbit at 3 km altitude. Everything physical
(gravity, the 6-DoF rigid body, quaternion attitude, the gimbal, the mass
flow, the kick-drift-kick integrator) is imported unchanged from rocket3d.
This module adds only:

  * the pad hold-down (the rocket rests on the pad until thrust beats weight),
  * the orbital elements of the current state,
  * the potential-based dense reward,
  * observations for the ascent, and
  * a check that propagates the final coast for a whole revolution.
"""

import numpy as np
import rocket3d as R

# ----------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------


class OrbitParams(R.Params):
    t_max = 200.0             # s   control window (ascent + insertion + coast)

    # target orbit and success band
    h_target = 3000.0         # m   circular orbit altitude
    h_peri_min = 2000.0       # m   success: perigee altitude at least this ...
    h_apo_max = 4000.0        # m   ... and apogee altitude at most this
    incl_max = np.deg2rad(2.0)  # ... and within 2 deg of the target plane
    w_max = 0.05              # rad/s ... and not spinning: body rate below this
    # target plane: the x-z plane, flying toward +x over the pad, so the
    # orbit's angular momentum points along +y (a polar orbit)
    n_target = np.array([0.0, 1.0, 0.0])
    h_ref = 1.0e5             # m^2/s  smoothing for the plane error on the pad

    # episode bounds
    r_out = 12000.0 + 25000.0  # m  leaving this radius ends the episode

    # start on the pad: random roll, a little lean, a little fuel spread
    tilt0_max = np.deg2rad(2.0)
    fuel0 = (470.0, 500.0)    # kg

    @property
    def r_target(self):
        return self.R_p + self.h_target

    @property
    def v_circ(self):
        return np.sqrt(self.GM / self.r_target)

    @property
    def eps_target(self):
        """Specific orbital energy of the target circular orbit."""
        return -self.GM / (2.0 * self.r_target)

    @property
    def period(self):
        return 2.0 * np.pi * np.sqrt(self.r_target**3 / self.GM)


P = OrbitParams()


# ----------------------------------------------------------------------
# State: the landing State plus a lift-off flag
# ----------------------------------------------------------------------


class OState(R.State):
    __slots__ = ("lifted", "crashed", "q_pad")

    def __init__(self, r, v, q, w, mf):
        super().__init__(r, v, q, w, mf)
        self.lifted = np.zeros(self.n, dtype=bool)
        self.crashed = np.zeros(self.n, dtype=bool)
        self.q_pad = q.copy()

    def copy(self):
        s = OState(self.r.copy(), self.v.copy(), self.q.copy(), self.w.copy(), self.mf.copy())
        s.alive = self.alive.copy()
        s.t = self.t
        s.fuel_used = self.fuel_used.copy()
        s.g_int = self.g_int.copy()
        s.lifted = self.lifted.copy()
        s.crashed = self.crashed.copy()
        s.q_pad = self.q_pad.copy()
        return s


def reset(n, rng, par=P, difficulty=1.0):
    """n starting states. difficulty d = 1 is the real task: n rockets on the
    pad, with a random roll (so the policy has to read roll from the body
    x-axis), up to 2 deg of lean, and 470-500 kg of propellant.

    d < 1 is the curriculum. Each rocket starts at a 'distance from orbit'
    x = d (1 - U(0, 1)(1 - d)), a band that slides from x = 0 (already in the
    target orbit) at d = 0 to x = 1 (the pad) at d = 1. A start at x is a
    point on a rough reference ascent with progress p = 1 - x:

        altitude      h   = h* p^0.8            (+-10% jitter)
        downrange     phi = 0.6 rad * p^2       (along +x over the pad)
        climb rate    v_r = 70 sin(pi p) m/s    (+-10 m/s)
        ground speed  v_h = v_circ(r) p^1.3     (+-10 m/s, +-3 m/s cross-track)
        lean          (pi/2) p^0.7 from vertical toward +x  (+-10 deg)
        propellant    fuel0 - 220 p kg
        body rates    +-0.02 rad/s pitch/yaw

    These states are not exactly on any real trajectory, which is the point:
    the policy learns to finish an ascent from a wide range of states before
    it has to do the whole thing from the pad."""
    d = float(difficulty)
    if d >= 1.0:
        r = np.tile(par.pad, (n, 1)).astype(float)
        v = np.zeros((n, 3))
        tilt = rng.uniform(0.0, par.tilt0_max, size=n)
        az = rng.uniform(0.0, 2.0 * np.pi, size=n)
        b = np.stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)], -1)
        w = np.zeros((n, 3))
        mf = rng.uniform(*par.fuel0, size=n)
        lifted = np.zeros(n, dtype=bool)
    else:
        x = d * (1.0 - rng.uniform(0, 1, n) * (1.0 - d))
        p = 1.0 - x
        h = par.h_target * p**0.8 * rng.uniform(0.9, 1.1, n)
        phi = 0.6 * p**2
        u = np.stack([np.sin(phi), np.zeros(n), np.cos(phi)], -1)     # local up
        east = np.stack([np.cos(phi), np.zeros(n), -np.sin(phi)], -1)  # along track
        north = np.tile([0.0, 1.0, 0.0], (n, 1))                      # cross track
        r = (par.R_p + h)[:, None] * u
        vc = np.sqrt(par.GM / (par.R_p + h))
        vr = 70.0 * np.sin(np.pi * p) + rng.uniform(-10, 10, n)
        vh = vc * p**1.3 + rng.uniform(-10, 10, n)
        vy = rng.uniform(-3, 3, n)
        v = vr[:, None] * u + vh[:, None] * east + vy[:, None] * north
        lean = 0.5 * np.pi * p**0.7 + np.deg2rad(rng.uniform(-10, 10, n))
        side = np.deg2rad(rng.uniform(-10, 10, n))
        b = (np.cos(lean)[:, None] * u + np.sin(lean)[:, None] * east) * np.cos(side)[:, None] \
            + np.sin(side)[:, None] * north
        w = np.zeros((n, 3)); w[:, :2] = rng.uniform(-0.02, 0.02, (n, 2))
        mf = np.maximum(rng.uniform(*par.fuel0, size=n) - 220.0 * p, 100.0)
        lifted = h > 1.0
    q = R.q_from_z_to(b / np.linalg.norm(b, axis=1, keepdims=True))
    roll = rng.uniform(0.0, 2.0 * np.pi, size=n)
    qr = np.stack([np.cos(roll / 2), np.zeros(n), np.zeros(n), np.sin(roll / 2)], -1)
    q = q_mul(q, qr)
    s = OState(r, v, q, w, mf)
    s.lifted = lifted
    return s


def q_mul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


# ----------------------------------------------------------------------
# Dynamics: rocket3d.step plus the pad
# ----------------------------------------------------------------------


def step(s, u, par=P):
    """One dt of the landing simulator's dynamics, then the pad constraint.

    Before lift-off the pad holds the rocket: if the step would push it below
    the surface (thrust weaker than weight) it is put back on the pad at rest,
    upright as it started. The first time it climbs 1 m it is 'lifted'; after
    that, reaching the surface again is a crash."""
    thr, dx, dy = R.step(s, u, par)
    h = R.altitude(s.r, par)
    hold = s.alive & ~s.lifted & (h < 0.0)
    if hold.any():
        s.r[hold] = par.pad
        s.v[hold] = 0.0
        s.w[hold] = 0.0
        s.q[hold] = s.q_pad[hold]
    s.lifted |= s.alive & (h > 1.0)
    return thr, dx, dy


# ----------------------------------------------------------------------
# Orbital elements
# ----------------------------------------------------------------------


def elements(r, v, par=P):
    """Specific energy, eccentricity, perigee and apogee altitude of the
    Keplerian orbit through (r, v): the path the rocket follows if the engine
    stays off from now on.

        eps  = |v|^2 / 2 - GM / |r|
        h    = r x v                         (specific angular momentum)
        e    = | v x h / GM - r/|r| |
        r_p  = |h|^2 / (GM (1 + e))          (defined for every conic)
        r_a  = a (1 + e),  a = -GM / (2 eps)  (bound orbits, eps < 0; this form
                                              also works for the degenerate e = 1
                                              radial orbit of a rocket at rest)
    """
    GM = par.GM
    rn = np.linalg.norm(r, axis=1)
    eps = 0.5 * np.sum(v * v, axis=1) - GM / rn
    hv = np.cross(r, v)
    h2 = np.sum(hv * hv, axis=1)
    evec = np.cross(v, hv) / GM - r / rn[:, None]
    e = np.linalg.norm(evec, axis=1)
    r_p = h2 / (GM * (1.0 + e))
    a = -GM / (2.0 * np.minimum(eps, -1e-9))
    r_a = np.where(eps < 0.0, a * (1.0 + e), np.inf)
    return eps, e, r_p - par.R_p, r_a - par.R_p


def plane_error(r, v, par=P):
    """Smooth version of 1 - cos(inclination to the target plane):

        c = (h . n*) / sqrt(|h|^2 + h_ref^2),   plane error = 1 - c

    It is 1 on the pad (h = 0), 0 in the target plane, 2 flying the wrong way."""
    hv = np.cross(r, v)
    return 1.0 - (hv @ par.n_target) / np.sqrt(np.sum(hv * hv, axis=1) + par.h_ref**2)


def inclination(r, v, par=P):
    hv = np.cross(r, v)
    c = (hv @ par.n_target) / np.maximum(np.linalg.norm(hv, axis=1), 1e-9)
    return np.arccos(np.clip(c, -1, 1))


def in_band(r, v, par=P):
    eps, e, hp, ha = elements(r, v, par)
    return ((eps < 0.0) & (hp >= par.h_peri_min) & (ha <= par.h_apo_max)
            & (inclination(r, v, par) <= par.incl_max))


# ----------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------

N_OBS = 27


def observe(s, par=P):
    """(N, 27) features. Position, velocity and the two body axes in world
    coordinates, plus the quantities the reward is built from (orbital energy
    error, eccentricity, perigee and apogee altitude), each scaled to O(1)."""
    u = R.up(s.r)
    h = R.altitude(s.r, par)
    vr = np.sum(s.v * u, axis=1)
    vh = np.linalg.norm(s.v - vr[:, None] * u, axis=1)
    eps, e, hp, ha = elements(s.r, s.v, par)
    de = (eps - par.eps_target) / abs(par.eps_target)
    ha_f = np.where(np.isfinite(ha), ha, 1e6)
    b = R.q_body_axis(s.q)
    bx = R.q_body_x(s.q)
    return np.concatenate([
        u,
        (h / par.h_target)[:, None],
        s.v / 200.0,
        (vr / 50.0)[:, None],
        (vh / par.v_circ)[:, None],
        b, bx,
        s.w / 0.5,
        (s.mf / par.m_fuel0)[:, None],
        de[:, None],
        np.tanh((eps - par.eps_target) / 1000.0)[:, None],
        np.minimum(e, 1.5)[:, None],
        np.tanh(e / 0.05)[:, None],
        np.tanh((hp - par.h_target) / 2000.0)[:, None],
        np.tanh((ha_f - par.h_target) / 2000.0)[:, None],
        plane_error(s.r, s.v, par)[:, None],
        np.full((s.n, 1), s.t / par.t_max),
    ], axis=1)


# ----------------------------------------------------------------------
# Reward
# ----------------------------------------------------------------------


class Reward:
    """Weights of the potential Phi(s) and of the other reward terms.

    Each of the three orbital errors enters Phi twice:
      coarse : linear, normalised so the error is exactly 1 on the pad, so the
               whole climb from the pad gets a steady, unsaturated gradient;
      fine   : a log term, so halving a small error near the target orbit is
               still worth something (a linear term goes flat there).
    """
    # errors and their scales
    eps_s = 300.0    # m^2/s^2 fine energy scale (~1.8 m/s of speed at 170 m/s)
    e_s = 0.02       # fine eccentricity scale
    h_s = 200.0      # m  fine perigee scale
    w_coarse = 100.0  # per error, linear part
    w_fine = 10.0     # per error, log part
    w_plane = 30.0    # x plane error (1 on the pad, 0 in the target plane)
    # how the potential enters the return
    lam_run = 1.0     # running (time-averaged) potential
    lam_end = 1.0     # final potential
    # other terms
    w_fuel = 0.3      # per second at full throttle
    r_orbit = 100.0   # final state inside the success band
    p_crash = 30.0    # hit the ground after lift-off
    p_out = 30.0      # left the 25 km bubble (escaping)
    # stability (version 2): spinning costs, and the bonus needs a still rocket
    w_spin = 0.5      # per second, x |omega| in rad/s (running)
    w_spin_end = 10.0  # x log(1 + |omega| / w_s) at the end of the window
    w_s = 0.02        # rad/s


W = Reward()


def orbit_errors(r, v, par=P):
    """The three non-negative errors that are zero on the target orbit:
    energy error |eps - eps*|, eccentricity e, perigee deficit [h_min - h_p]+."""
    eps, e, hp, ha = elements(r, v, par)
    return np.abs(eps - par.eps_target), e, np.maximum(par.h_peri_min - hp, 0.0)


def potential(r, v, par=P, rw=W):
    """Phi(s) <= 0, and Phi = 0 exactly on the target circular orbit."""
    dE, e, dP = orbit_errors(r, v, par)
    # pad values of the three errors, used to normalise the coarse terms
    dE0 = abs(-par.GM / par.R_p - par.eps_target)     # rest on the surface
    e0 = 1.0                                          # radial (degenerate) orbit
    dP0 = par.h_peri_min + par.R_p                    # perigee at the centre
    coarse = dE / dE0 + e / e0 + dP / dP0
    fine = np.log1p(dE / rw.eps_s) + np.log1p(e / rw.e_s) + np.log1p(dP / rw.h_s)
    return -rw.w_coarse * coarse - rw.w_fine * fine - rw.w_plane * plane_error(r, v, par)


def rollout(policy, s, par=P, record=False, rw=W):
    """Run the whole control window. The reward is paid every step:

        r_t = lam_run * Phi(s_{t+1}) * dt / t_max  -  w_fuel * throttle * dt

    and after a crash or an exit the state is frozen, so the running term
    keeps paying the (bad) frozen potential until t_max. At the end:

        + lam_end * Phi(s_T)  + r_orbit [in band]  - p_crash  - p_out.

    The running term makes the return depend on the whole path: sitting on
    the pad for 200 s scores lam_run * Phi(pad), every second spent closer
    to the target orbit scores better, and crashing early freezes the score
    at whatever the crash state was worth."""
    n = s.n
    reward = np.zeros(n)
    phi = potential(s.r, s.v, par, rw)
    phi0 = phi.copy()
    outcome = np.zeros(n, dtype=np.int8)  # 0 ran the full window, 1 crashed, 2 left
    t_end = np.full(n, par.t_max)
    keys = ("t", "r", "v", "q", "w", "mf", "thr", "dx", "dy", "rew")
    traj = {k: [] for k in keys} if record else None
    k_run = rw.lam_run * par.dt / par.t_max

    for _ in range(int(round(par.t_max / par.dt))):
        if record:
            traj["t"].append(s.t)
            for k in ("r", "v", "q", "w", "mf"):
                traj[k].append(getattr(s, k).copy())
        live = s.alive.copy()
        if live.any():
            u = policy(observe(s, par))
            thr, dx, dy = step(s, u, par)
            phi = np.where(live, potential(s.r, s.v, par, rw), phi)
        else:
            thr = dx = dy = np.zeros(n)
            s.t += par.dt
        spin = np.linalg.norm(s.w, axis=1)
        r_t = k_run * phi - np.where(live, rw.w_fuel * thr * par.dt + rw.w_spin * spin * par.dt, 0.0)
        reward += r_t
        if record:
            traj["thr"].append(thr.copy()); traj["dx"].append(dx.copy())
            traj["dy"].append(dy.copy()); traj["rew"].append(r_t.copy())

        h = R.altitude(s.r, par)
        hit = s.alive & s.lifted & (h <= 0.0)
        out = s.alive & (np.linalg.norm(s.r, axis=1) > par.r_out)
        t_end = np.where(hit | out, s.t, t_end)
        outcome = np.where(hit, 1, outcome)
        outcome = np.where(out, 2, outcome)
        s.crashed |= hit
        s.alive &= ~hit & ~out

    spin_end = np.linalg.norm(s.w, axis=1)
    ok = in_band(s.r, s.v, par) & (outcome == 0) & (spin_end <= par.w_max)
    reward += rw.lam_end * phi
    reward -= rw.w_spin_end * np.log1p(spin_end / rw.w_s)
    reward += rw.r_orbit * ok
    reward -= rw.p_crash * (outcome == 1)
    reward -= rw.p_out * (outcome == 2)

    eps, e, hp, ha = elements(s.r, s.v, par)
    res = dict(reward=reward, orbit=ok, spin_end=spin_end, eps=eps, e=e, h_peri=hp, h_apo=ha,
               fuel_used=s.fuel_used, t_end=t_end, outcome=outcome, state=s,
               phi_final=phi, phi0=phi0)
    if record:
        res["traj"] = {k: np.array(v) for k, v in traj.items()}
    return res


# ----------------------------------------------------------------------
# After the window: coast one full revolution and check it really is an orbit
# ----------------------------------------------------------------------


def coast(r, v, t_span, par=P, dt=0.5, record_every=1):
    """Engine off, kick-drift-kick, for t_span seconds. Returns the sampled
    path and the time series of altitude and speed."""
    r = r.copy(); v = v.copy()
    n_steps = int(np.ceil(t_span / dt))
    rs, vs = [r.copy()], [v.copy()]
    a = R.gravity(r, par)
    for i in range(n_steps):
        v = v + 0.5 * dt * a
        r = r + dt * v
        a = R.gravity(r, par)
        v = v + 0.5 * dt * a
        if (i + 1) % record_every == 0:
            rs.append(r.copy()); vs.append(v.copy())
    return np.array(rs), np.array(vs)


def verify_orbit(r, v, par=P, dt=0.5):
    """Integrate the final state forward, engine off, for 1.05 of its own
    orbital period, and measure what an observer would check:

      * min / max altitude over the revolution (never touches the ground?),
      * speed variation (v_max - v_min) / v_mean, which for an exact ellipse
        is 2e: constant speed <=> circle,
      * return error: how close the rocket comes back to its starting point
        after one period (the 'returns to the same point' test).
    """
    eps, e, hp, ha = elements(r, v, par)
    bound = eps < 0
    a = np.where(bound, -par.GM / (2 * np.minimum(eps, -1e-9)), np.nan)
    T = 2 * np.pi * np.sqrt(np.where(bound, a, 1.0) ** 3 / par.GM)
    t_span = 1.05 * np.nanmax(np.where(bound, T, 0.0)) if bound.any() else 0.0
    if t_span <= 0:
        return dict(bound=bound)
    rs, vs = coast(r, v, t_span, par, dt)
    alt = np.linalg.norm(rs, axis=2) - par.R_p
    sp = np.linalg.norm(vs, axis=2)
    t = np.arange(rs.shape[0]) * dt
    # return error: distance to the start, at the time closest to one period
    idx = np.clip(np.round(T / dt).astype(int), 0, rs.shape[0] - 1)
    ret = np.linalg.norm(rs[idx, np.arange(r.shape[0])] - r, axis=1)
    # only use the part of the record within one period of each orbit
    within = t[:, None] <= T[None, :]
    alt_m = np.where(within, alt, np.nan); sp_m = np.where(within, sp, np.nan)
    return dict(bound=bound, period=T, alt_min=np.nanmin(alt_m, 0), alt_max=np.nanmax(alt_m, 0),
                speed_var=(np.nanmax(sp_m, 0) - np.nanmin(sp_m, 0)) / np.nanmean(sp_m, 0),
                return_err=ret, e=e)
