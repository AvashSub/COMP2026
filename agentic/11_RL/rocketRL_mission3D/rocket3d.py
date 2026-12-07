"""Vectorized 3D rocket landing simulator on a spherical planet.

Frames
------
World: planet-centred, non-rotating. The landing pad sits on the surface at
       P_pad = (0, 0, R_p), so near the pad the world axes double as a
       pad tangent frame: x, y along the ground, z up.
Body:  +z along the rocket's long axis, out of the nose. The engine sits at
       r_eng = (0, 0, -L_eng) in body coords and pushes along +z_body.

Quaternion q = (w, x, y, z) maps BODY -> WORLD.
Angular velocity omega is expressed in the BODY frame (Euler's equations).
The tracked point r is where the landing legs touch: |r| = R_p is touchdown.
"""

import numpy as np

# ----------------------------------------------------------------------
# Parameters ("knobs")
# ----------------------------------------------------------------------


class Params:
    # planet: a toy body, shrunk so the whole approach fits in one picture
    g = 3.0  # m/s^2   surface gravity
    R_p = 12000.0  # m     planet radius
    rho = 0.0  # kg/m^3 atmospheric density (0 => no drag)
    Cd = 1.2
    area = 3.14  # m^2   reference area, only used if rho > 0

    # vehicle
    m_dry = 1200.0  # kg
    m_fuel0 = 500.0  # kg
    length = 14.0  # m
    radius = 1.0  # m
    L_eng = 7.0  # m     engine offset below centre of mass
    T_max = 18000.0  # N
    Isp = 300.0  # s
    g0 = 9.80665  # m/s^2 standard gravity, for Isp bookkeeping
    delta_max = np.deg2rad(5.0)  # rad gimbal half-range per axis

    # integration
    dt = 0.1  # s
    t_max = 160.0  # s

    # landing pad / success criteria
    pad_radius = 25.0  # m
    v_safe = 2.5  # m/s
    tilt_safe = np.deg2rad(10.0)  # rad, from local vertical
    w_safe = 0.2  # rad/s

    # episode bounds
    r_max = 30000.0  # m  distance from the pad
    h_max = 25000.0  # m  altitude ceiling

    # initial conditions: start in space, falling toward the planet, nose first
    h0 = (9000.0, 11000.0)  # m     altitude
    v_in0 = (40.0, 80.0)  # m/s   inward (radial) speed
    v_tx0 = (-40.0, 40.0)  # m/s   along-track sideways speed (x)
    v_ty0 = (-10.0, 10.0)  # m/s   cross-track sideways speed (y)
    aim0 = 400.0  # m     +/- error of the coast's aim point around the pad
    nose_down_cone = np.deg2rad(25.0)  # nose within this cone of straight down
    w0 = (-0.03, 0.03)  # rad/s

    @property
    def GM(self):
        return self.g * self.R_p**2

    @property
    def m0(self):
        return self.m_dry + self.m_fuel0

    @property
    def ve(self):
        return self.Isp * self.g0

    @property
    def pad(self):
        return np.array([0.0, 0.0, self.R_p])

    def inertia(self, m):
        """Transverse and axial moments for a uniform cylinder, scaled by mass."""
        It = m * (3.0 * self.radius**2 + self.length**2) / 12.0
        Ia = m * self.radius**2 / 2.0
        return It, Ia


P = Params()


# ----------------------------------------------------------------------
# Quaternion helpers (batched, shape (N, 4) with q = (w, x, y, z))
# ----------------------------------------------------------------------


def q_normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def q_rotate(q, v):
    """Rotate body-frame vectors v (N,3) into the world frame."""
    w = q[:, 0:1]
    u = q[:, 1:4]
    uv = np.cross(u, v)
    return v + 2.0 * (w * uv + np.cross(u, uv))


def q_body_axis(q):
    """World-frame direction of the body +z axis (the thrust axis)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
        axis=-1,
    )


def q_body_x(q):
    """World-frame direction of the body +x axis (a gimbal axis)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)],
        axis=-1,
    )


def q_derivative(q, omega):
    """dq/dt = 0.5 * q (x) (0, omega_body)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    p, r, s = omega[:, 0], omega[:, 1], omega[:, 2]
    return 0.5 * np.stack(
        [
            -x * p - y * r - z * s,
            w * p + y * s - z * r,
            w * r - x * s + z * p,
            w * s + x * r - y * p,
        ],
        axis=-1,
    )


def q_from_z_to(b):
    """Quaternion whose body +z axis points along the unit vectors b (N,3)."""
    z = np.array([0.0, 0.0, 1.0])
    c = np.clip(b @ z, -1.0, 1.0)
    axis = np.cross(np.broadcast_to(z, b.shape), b)
    n = np.linalg.norm(axis, axis=1, keepdims=True)
    # antiparallel case: any horizontal axis works
    axis = np.where(n > 1e-9, axis / np.maximum(n, 1e-12), np.array([1.0, 0.0, 0.0]))
    half = 0.5 * np.arccos(c)[:, None]
    return np.concatenate([np.cos(half), axis * np.sin(half)], axis=-1)


# ----------------------------------------------------------------------
# Geometry on the sphere
# ----------------------------------------------------------------------


def up(r):
    """Local vertical (unit radial vector)."""
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def altitude(r, par=P):
    return np.linalg.norm(r, axis=1) - par.R_p


def gravity(r, par=P):
    rn = np.linalg.norm(r, axis=1, keepdims=True)
    return -par.GM * r / rn**3


def tangent_basis(u):
    """Two horizontal unit vectors at local vertical u: e1 roughly along +x."""
    x = np.array([1.0, 0.0, 0.0])
    e1 = x - (u @ x)[:, None] * u
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    return e1, e2


def touchdown_metrics(s, par=P):
    u = up(s.r)
    d = par.R_p * np.arccos(np.clip(u[:, 2], -1.0, 1.0))  # arc distance to pad
    speed = np.linalg.norm(s.v, axis=1)
    b = q_body_axis(s.q)
    tilt = np.arccos(np.clip(np.sum(b * u, axis=1), -1.0, 1.0))
    wmag = np.linalg.norm(s.w, axis=1)
    return d, speed, tilt, wmag


# ----------------------------------------------------------------------
# State container
# ----------------------------------------------------------------------


class State:
    __slots__ = ("r", "v", "q", "w", "mf", "alive", "t", "fuel_used", "g_int", "n")

    def __init__(self, r, v, q, w, mf):
        self.r, self.v, self.q, self.w, self.mf = r, v, q, w, mf
        self.n = r.shape[0]
        self.alive = np.ones(self.n, dtype=bool)
        self.t = 0.0
        self.fuel_used = np.zeros(self.n)
        self.g_int = np.zeros((self.n, 3))  # integral of gravity over the flight

    def copy(self):
        s = State(self.r.copy(), self.v.copy(), self.q.copy(), self.w.copy(), self.mf.copy())
        s.alive = self.alive.copy()
        s.t = self.t
        s.fuel_used = self.fuel_used.copy()
        s.g_int = self.g_int.copy()
        return s


def reset(n, rng, par=P, difficulty=1.0):
    """Sample n starting states in space, coasting toward the pad.

    difficulty in [0, 1] is the curriculum knob. Going from d = 0 to d = 1 it
    raises the start from ~1 km to ~10 km, rotates the nose from upright to
    pointing at the planet, and widens the sideways speeds and aiming error.
    d = 1 is the real task; every evaluation uses d = 1.
    """
    d = difficulty
    h = rng.uniform(*par.h0, size=n) * (0.1 + 0.9 * d)
    v_in = rng.uniform(*par.v_in0, size=n)
    spread = 0.3 + 0.7 * d
    vtx = rng.uniform(*par.v_tx0, size=n) * spread
    vty = rng.uniform(*par.v_ty0, size=n) * spread

    # flat-gravity estimate of the coast time, used to aim the drift at the pad
    t_fall = (-v_in + np.sqrt(v_in**2 + 2.0 * par.g * h)) / par.g
    aim = rng.uniform(-par.aim0, par.aim0, size=(n, 2)) * spread
    gx = aim[:, 0] - vtx * t_fall
    gy = aim[:, 1] - vty * t_fall

    u0 = np.stack([gx, gy, np.full(n, par.R_p)], axis=1)
    u0 /= np.linalg.norm(u0, axis=1, keepdims=True)
    r = (par.R_p + h)[:, None] * u0
    e1, e2 = tangent_basis(u0)
    v = -v_in[:, None] * u0 + vtx[:, None] * e1 + vty[:, None] * e2

    # attitude: tilt from local up, from ~upright (d=0) to nose-down (d=1)
    hi = np.pi * d
    lo = max(0.0, hi - par.nose_down_cone)
    tilt = rng.uniform(lo, hi, size=n)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    b = (np.cos(tilt)[:, None] * u0
         + np.sin(tilt)[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))
    q = q_from_z_to(b)

    w = rng.uniform(*par.w0, size=(n, 3))
    w[:, 2] = 0.0  # the gimbal can't produce roll, so start with none
    return State(r, v, q, w, np.full(n, par.m_fuel0))


# ----------------------------------------------------------------------
# Dynamics
# ----------------------------------------------------------------------


def thrust_and_torque(s, u, par=P):
    thr = np.clip(u[:, 0], 0.0, 1.0)
    dx = np.clip(u[:, 1], -1.0, 1.0) * par.delta_max
    dy = np.clip(u[:, 2], -1.0, 1.0) * par.delta_max
    thr = np.where((s.mf > 0.0) & s.alive, thr, 0.0)
    T = par.T_max * thr
    sx, sy = np.sin(dx), np.sin(dy)
    sz = np.sqrt(np.maximum(1.0 - sx**2 - sy**2, 0.0))
    F_body = T[:, None] * np.stack([sx, sy, sz], axis=-1)
    tau = np.stack([par.L_eng * T * sy, -par.L_eng * T * sx, np.zeros_like(T)], axis=-1)
    return thr, dx, dy, T, F_body, tau


def step(s, u, par=P):
    """Advance one dt. u is (N,3): [throttle 0..1, gimbal_x, gimbal_y in -1..1].

    Translation uses kick-drift-kick (velocity Verlet) so that a coasting
    rocket conserves orbital energy and angular momentum to second order.
    """
    dt = par.dt
    live = s.alive
    thr, dx, dy, T, F_body, tau = thrust_and_torque(s, u, par)
    m = par.m_dry + s.mf

    F_world = q_rotate(s.q, F_body)
    if par.rho > 0.0:
        sp = np.linalg.norm(s.v, axis=1, keepdims=True)
        F_world = F_world - 0.5 * par.rho * par.Cd * par.area * sp * s.v
    a_thr = F_world / m[:, None]

    g1 = gravity(s.r, par)
    v_half = s.v + (a_thr + g1) * (0.5 * dt)
    r_new = s.r + v_half * dt
    g2 = gravity(r_new, par)
    v_new = v_half + (a_thr + g2) * (0.5 * dt)

    It, Ia = par.inertia(m)
    I = np.stack([It, It, Ia], axis=-1)
    alpha = (tau - np.cross(s.w, I * s.w)) / I
    w_new = s.w + alpha * dt
    q_new = q_normalize(s.q + q_derivative(s.q, w_new) * dt)

    dm = np.minimum(T / par.ve * dt, s.mf)

    L = live[:, None]
    s.r = np.where(L, r_new, s.r)
    s.v = np.where(L, v_new, s.v)
    s.q = np.where(L, q_new, s.q)
    s.w = np.where(L, w_new, s.w)
    s.mf = np.where(live, s.mf - dm, s.mf)
    s.fuel_used = np.where(live, s.fuel_used + dm, s.fuel_used)
    s.g_int = np.where(L, s.g_int + 0.5 * (g1 + g2) * dt, s.g_int)
    s.t += dt
    return thr, dx, dy


# ----------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------

N_OBS = 23


def v_envelope(h, m, par=P):
    """Fastest descent that full thrust can still stop before the ground."""
    return np.sqrt(2.0 * np.maximum(par.T_max / m - par.g, 0.1) * np.maximum(h, 0.0))


def observe(s, par=P):
    """Feature vector (N, 23). Distances get two scalings each, a coarse one
    for the approach from space and a tanh-saturated fine one for the last
    tens of metres, so one small network can resolve both.

    Orientation is given as two body axes in world coordinates (the thrust
    axis z_b and the gimbal axis x_b), a continuous "6D" rotation encoding.
    z_b alone is not enough: the gimbal pushes along body axes, so the right
    command depends on roll, which z_b cannot show."""
    rel = s.r - par.pad
    h = altitude(s.r, par)
    u = up(s.r)
    v_down = -np.sum(s.v * u, axis=1)
    m = par.m_dry + s.mf
    margin = np.tanh((v_down - v_envelope(h, m, par)) / 20.0)
    b = q_body_axis(s.q)
    bx = q_body_x(s.q)
    return np.concatenate(
        [
            rel[:, :2] / 1000.0,
            np.tanh(rel[:, :2] / 40.0),
            (h / 5000.0)[:, None],
            np.tanh(h / 150.0)[:, None],
            s.v / 100.0,
            np.tanh(s.v / 8.0),
            b,
            bx,
            s.w / 0.5,
            (s.mf / par.m_fuel0)[:, None],
            margin[:, None],
        ],
        axis=1,
    )


# ----------------------------------------------------------------------
# Touchdown scoring
# ----------------------------------------------------------------------


def landed_mask(s, par=P):
    d, speed, tilt, wmag = touchdown_metrics(s, par)
    return ((d < par.pad_radius) & (speed < par.v_safe)
            & (tilt < par.tilt_safe) & (wmag < par.w_safe))


class Reward:
    w_fuel = 0.6  # per second at full throttle
    w_over = 0.01  # per (m/s) per second above the stopping envelope
    w_speed = 20.0  # x log(1 + speed / v_safe)
    w_dist = 15.0  # x log(1 + dist / pad_radius)
    w_tilt = 30.0  # per radian from local vertical
    w_rate = 6.0  # per rad/s (capped at 5)
    r_shape = 80.0  # Gaussian bonus near a perfect landing
    r_land = 120.0  # all four criteria met
    p_noland = 150.0  # never reached the ground


W = Reward()


def rollout(policy, s, par=P, record=False, rw=W):
    """Run to termination. policy: (N, N_OBS) -> (N, 3).

    The return is undiscounted, so potential-based shaping would telescope
    into a terminal term. The reward is therefore: integral costs in flight,
    plus one terminal score on the frozen final state.
    """
    n = s.n
    reward = np.zeros(n)
    t_end = np.full(n, par.t_max)
    outcome = np.zeros(n, dtype=np.int8)  # 0 timeout, 1 ground, 2 out of bounds
    keys = ("t", "r", "v", "q", "w", "mf", "thr", "dx", "dy")
    traj = {k: [] for k in keys} if record else None

    for _ in range(int(round(par.t_max / par.dt))):
        if not s.alive.any():
            break
        u = policy(observe(s, par))
        if record:
            traj["t"].append(s.t)
            for k in ("r", "v", "q", "w", "mf"):
                traj[k].append(getattr(s, k).copy())
        live_before = s.alive.copy()
        thr, dx, dy = step(s, u, par)
        if record:
            traj["thr"].append(thr.copy()); traj["dx"].append(dx.copy()); traj["dy"].append(dy.copy())

        reward -= np.where(live_before, rw.w_fuel * thr * par.dt, 0.0)
        h = altitude(s.r, par)
        v_down = -np.sum(s.v * up(s.r), axis=1)
        over = np.maximum(v_down - v_envelope(h, par.m_dry + s.mf, par), 0.0)
        reward -= np.where(live_before, rw.w_over * over * par.dt, 0.0)

        hit = s.alive & (h <= 0.0)
        oob = s.alive & ((np.linalg.norm(s.r - par.pad, axis=1) > par.r_max) | (h > par.h_max))
        t_end = np.where(hit | oob, s.t, t_end)
        outcome = np.where(hit, 1, outcome)
        outcome = np.where(oob, 2, outcome)
        s.alive = s.alive & ~hit & ~oob

    d, speed, tilt, wmag = touchdown_metrics(s, par)
    lm = landed_mask(s, par) & (outcome == 1)
    reward -= rw.w_speed * np.log1p(speed / par.v_safe)
    reward -= rw.w_dist * np.log1p(d / par.pad_radius)
    reward -= rw.w_tilt * tilt
    reward -= rw.w_rate * np.minimum(wmag, 5.0)
    reward += rw.r_shape * np.exp(-(d / par.pad_radius) ** 2 - (speed / par.v_safe) ** 2
                                  - (tilt / par.tilt_safe) ** 2 - (wmag / par.w_safe) ** 2)
    reward += rw.r_land * lm
    reward -= rw.p_noland * (outcome != 1)

    out = dict(reward=reward, landed=lm, dist=d, speed=speed, tilt=tilt, wmag=wmag,
               fuel_used=s.fuel_used, t_end=t_end, outcome=outcome, state=s)
    if record:
        out["traj"] = {k: np.array(v) for k, v in traj.items()}
    return out
