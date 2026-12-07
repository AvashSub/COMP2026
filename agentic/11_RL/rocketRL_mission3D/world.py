"""The star system for the interplanetary mission.

A star and two identical planets, A (home) and B (target), on fixed circular
orbits in one plane. The planets are on rails: their positions are exact
functions of time, and the rocket's gravity does not move them.

Frames
------
Star frame: non-rotating, star at the origin. The planets orbit in the x-z
    plane with angular momentum along +y, the same sense as the parking orbit
    the launch network was trained for (it flies over the pad toward +x).
    A body at orbit angle theta sits at  R (sin theta, 0, cos theta).
Planet frames: non-rotating, axes parallel to the star frame, origin at the
    planet's centre. They accelerate with the planet, so in a planet frame the
    star pulls with its *tidal* acceleration only.
B pad frame: B's frame rotated about y so that the landing pad is at
    (0, 0, R_p). The landing network works in this frame.

Scale (chosen for demonstration; see scale_study.py)
-----
Planets: R_p = 12 km, g = 3 m/s^2 (the same toy planet as before), both.
A orbits the star at 3000 km at 850 m/s, B at 6000 km. A Hohmann transfer
would take 5.7 h, leave A at 131 m/s and reach B at 110 m/s relative speed.
The planets are heavy for their star (mass ratio 2e-4, like Jupiter's
1e-3), so their pull reaches far: the sphere of influence is ~99 km (A) and
~199 km (B), and a first try with a lighter star (A at 2000 km, v_inf
~67 m/s) failed because the escape hyperbola (scale GM/v_inf^2 = 97 km) was
as big as A's sphere of influence, so the star and A fought over the rocket
for hours. At v_inf ~ 130 m/s that scale is 25 km, 1/4 of the sphere.
The star's tide on the 3 km parking orbit is 0.13% of the planet's pull, so
the launch and landing networks (trained with the planet alone) are flying
in almost the same physics.
"""

import numpy as np

# ---- planets (identical twins) ----
R_P = 12000.0
G_SURF = 3.0
GM_P = G_SURF * R_P**2              # 4.32e8 m^3/s^2

# ---- star and orbits ----
R_A = 3.0e6                          # m
R_B = 6.0e6                          # m
V_A = 850.0                          # m/s, circular speed of A
GM_S = V_A**2 * R_A                  # 9.8e11 m^3/s^2
N_A = np.sqrt(GM_S / R_A**3)         # rad/s
N_B = np.sqrt(GM_S / R_B**3)
V_B = np.sqrt(GM_S / R_B)
T_A = 2 * np.pi / N_A
T_B = 2 * np.pi / N_B

SOI_A = R_A * (GM_P / GM_S) ** 0.4
SOI_B = R_B * (GM_P / GM_S) ** 0.4

# ---- the mission rocket: the same vehicle with a bigger tank ----
TANK = 800.0                         # kg of propellant (was 500)

# ---- parking orbit ----
H_PARK = 3000.0
R_PARK = R_P + H_PARK
V_PARK = np.sqrt(GM_P / R_PARK)

# ---- Hohmann reference ----
A_TR = 0.5 * (R_A + R_B)
T_TR = np.pi * np.sqrt(A_TR**3 / GM_S)
VINF_DEP = np.sqrt(GM_S * (2 / R_A - 1 / A_TR)) - V_A
VINF_ARR = V_B - np.sqrt(GM_S * (2 / R_B - 1 / A_TR))
PHASE_HOHMANN = np.pi - N_B * T_TR   # B ahead of A at departure, rad


def ang_pos(R, theta):
    """Point at orbit angle theta on a circle of radius R in the x-z plane."""
    theta = np.asarray(theta, float)
    return R * np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], -1)


def ang_vel(R, n, theta):
    theta = np.asarray(theta, float)
    return R * n * np.stack([np.cos(theta), np.zeros_like(theta), -np.sin(theta)], -1)


def angle_of(v):
    """Orbit angle of an x-z vector: atan2(x, z)."""
    return np.arctan2(v[..., 0], v[..., 2])


def rot_y(alpha):
    """Rotation by alpha about +y in the sense of the orbits: maps the orbit
    angle theta to theta + alpha (and the velocity direction with it)."""
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class Ephemeris:
    """Where the planets are. theta_A0, theta_B0 are their angles at t = 0
    (mission clock: t = 0 is the start of the launch)."""

    def __init__(self, theta_A0=0.0, theta_B0=None):
        self.theta_A0 = theta_A0
        self.theta_B0 = theta_A0 + PHASE_HOHMANN if theta_B0 is None else theta_B0

    def theta_A(self, t):
        return self.theta_A0 + N_A * np.asarray(t, float)

    def theta_B(self, t):
        return self.theta_B0 + N_B * np.asarray(t, float)

    def A(self, t):
        th = self.theta_A(t)
        return ang_pos(R_A, th), ang_vel(R_A, N_A, th)

    def B(self, t):
        th = self.theta_B(t)
        return ang_pos(R_B, th), ang_vel(R_B, N_B, th)


def star_accel(x):
    """Star's gravity at star-frame positions x (N, 3)."""
    d = np.linalg.norm(x, axis=-1, keepdims=True)
    return -GM_S * x / d**3


def planet_accel(x, c):
    d = x - c
    n = np.linalg.norm(d, axis=-1, keepdims=True)
    return -GM_P * d / n**3


def accel_star_frame(x, t, eph):
    """Total gravitational acceleration in the star frame (star + A + B)."""
    pa, _ = eph.A(t)
    pb, _ = eph.B(t)
    return star_accel(x) + planet_accel(x, pa) + planet_accel(x, pb)


def accel_planet_frame(xl, t, eph, which):
    """Acceleration in the (accelerating, non-rotating) frame of planet
    `which` ('A' or 'B'), at local positions xl: the planet's own pull, plus
    the star's and the other planet's pull minus what they do to the planet
    itself (the frame's acceleration). The planets are on rails, so the frame
    acceleration is exactly the circular-orbit centripetal acceleration."""
    pa, _ = eph.A(t)
    pb, _ = eph.B(t)
    c, o = (pa, pb) if which == "A" else (pb, pa)
    x = xl + c
    a_frame = -(c / np.linalg.norm(c)) * (V_A**2 / R_A if which == "A" else V_B**2 / R_B)
    return planet_accel(x, c) + star_accel(x) + planet_accel(x, o) - a_frame


# ---- two-body helpers in a planet frame ----

def elements(r, v, GM=GM_P):
    """Energy, angular momentum vector, eccentricity vector."""
    rn = np.linalg.norm(r, axis=-1)
    eps = 0.5 * np.sum(v * v, axis=-1) - GM / rn
    h = np.cross(r, v)
    ev = np.cross(v, h) / GM - r / rn[..., None]
    return eps, h, ev


def v_inf_vector(r, v, GM=GM_P):
    """Outgoing asymptotic velocity of the conic through (r, v): the velocity
    the rocket keeps once it is far from the planet. Zero for bound orbits,
    which makes it continuous across escape (|v_inf| -> 0 as eps -> 0+)."""
    eps, h, ev = elements(r, v, GM)
    e = np.linalg.norm(ev, axis=-1)
    hn = np.linalg.norm(h, axis=-1)
    vinf = np.sqrt(2.0 * np.maximum(eps, 0.0))
    ok = (eps > 0) & (e > 1.0 + 1e-9) & (hn > 1e-6)
    ehat = ev / np.maximum(e, 1e-12)[..., None]
    hhat = h / np.maximum(hn, 1e-12)[..., None]
    q = np.cross(hhat, ehat)
    c = -1.0 / np.maximum(e, 1.0 + 1e-9)
    s = np.sqrt(np.maximum(1.0 - c * c, 0.0))
    u = c[..., None] * ehat + s[..., None] * q
    # a radial escape (h = 0) leaves along r if moving outward
    rad = (eps > 0) & ~ok
    u = np.where(rad[..., None], r / np.linalg.norm(r, axis=-1, keepdims=True), u)
    return vinf[..., None] * u


def hyperbola_periapsis_angle(vinf, rp=R_PARK, GM=GM_P):
    """Angle from the periapsis of a departure hyperbola to its outgoing
    asymptote (the true anomaly at infinity), nu_inf = arccos(-1/e)."""
    e = 1.0 + rp * vinf**2 / GM
    return np.arccos(-1.0 / e)
