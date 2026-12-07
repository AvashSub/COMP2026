"""The whole trip, A's launch pad to B's landing pad, in the full star system.

Who does what
-------------
  launch network     pad -> 3 km parking orbit around A          (RL)
  planner            when and where to leave, the target v_inf*  (classical)
  departure network  parking orbit -> escape hyperbola           (RL)
  planner            two course corrections on the way           (classical)
  landing network    40 km above B -> on the pad                 (RL)

The planner is a textbook mission-design loop: it propagates the coasting
rocket through the real gravity field (star + A + B) and uses Newton's
method to find the burn that makes the trajectory hit its target. Between
burns the rocket holds or turns its attitude with reaction wheels (a slew at
most 3 deg/s); during burns it steers only with the gimbal, as it did in
training. The two course corrections are carried out with the engine
pointed along the burn, at a constant throttle sized for a ~5 s burn.

Everything is recorded in the star frame for the movies.
"""

import sys
import numpy as np
from scipy.integrate import solve_ivp

import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_here, _os.path.dirname(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rocket3d as R              # noqa: E402
import rocket_orbit as O          # noqa: E402
import world as W                 # noqa: E402
import sim as S                   # noqa: E402
import depart as D                # noqa: E402
import arrive as AR               # noqa: E402
import es_gen as G                # noqa: E402
import es_orbit as EO             # noqa: E402

LAUNCH_PAR = O.OrbitParams()
LAUNCH_PAR.m_fuel0 = W.TANK
DEP_PAR = D.P
ARR_PAR = AR.P

LEAD = np.deg2rad(45.0)       # departure window opens this far before the burn point
SLEW = np.deg2rad(3.0)        # rad/s, reaction-wheel slew rate
H_HANDOFF = 40000.0           # m, altitude at which the landing network takes over
TCM1_AFTER = 2500.0           # s after the departure window
TCM2_BEFORE = 2000.0          # s before the planned handoff


# ----------------------------------------------------------------------
# Point-mass propagation in the full field (star frame)
# ----------------------------------------------------------------------

def _rhs(t, y, eph):
    a = W.accel_star_frame(y[None, :3], t, eph)[0]
    return np.concatenate([y[3:], a])


def propagate(r, v, t0, t1, eph, events=None, max_step=np.inf, dense=False, rtol=1e-11):
    return solve_ivp(_rhs, (t0, t1), np.concatenate([r, v]), method="DOP853", rtol=rtol,
                     atol=1e-6, args=(eph,), events=events, max_step=max_step,
                     dense_output=dense)


def _ev_alt_B(alt):
    def f(t, y, eph):
        pb, _ = eph.B(t)
        return np.linalg.norm(y[:3] - pb) - (W.R_P + alt)
    f.terminal = True
    f.direction = -1
    return f


def to_star(r_loc, v_loc, t, eph, which):
    p, vel = (eph.A(t) if which == "A" else eph.B(t))
    return r_loc + p, v_loc + vel


def to_local(r, v, t, eph, which):
    p, vel = (eph.A(t) if which == "A" else eph.B(t))
    return r - p, v - vel


def b_plane(r_rel, v_rel):
    """B-plane vector of the hyperbola through (r_rel, v_rel) in B's frame:
    b = s x h / v_inf, with s the incoming asymptote direction."""
    eps, h, ev = W.elements(r_rel[None], v_rel[None])
    eps, h, ev = eps[0], h[0], ev[0]
    e = np.linalg.norm(ev)
    vinf = np.sqrt(max(2 * eps, 1e-9))
    ehat = ev / e
    q = np.cross(h / np.linalg.norm(h), ehat)
    s = (1 / e) * ehat + np.sqrt(max(1 - 1 / e**2, 0)) * q
    return np.cross(s, h) / vinf, s, vinf


# ----------------------------------------------------------------------
# Targets for the planner
# ----------------------------------------------------------------------

def arrival(r, v, t, eph, alt=0.0, t_max=40000.0):
    """Coast to altitude `alt` above B (or the closest approach if it misses
    by more). Returns (hit, t, r_rel, v_rel) in B's frame."""
    sol = propagate(r, v, t, t + t_max, eph, events=_ev_alt_B(alt))
    if sol.t_events[0].size:
        te = sol.t_events[0][0]; y = sol.y_events[0][0]
        rr, vv = to_local(y[:3], y[3:], te, eph, "B")
        return True, te, rr, vv
    # closest approach on the sampled path
    pb = np.stack([eph.B(tt)[0] for tt in sol.t])
    d = np.linalg.norm(sol.y[:3].T - pb, axis=1)
    i = int(np.argmin(d))
    rr, vv = to_local(sol.y[:3, i], sol.y[3:, i], sol.t[i], eph, "B")
    return False, sol.t[i], rr, vv


def _ev_dist_B(d0):
    def f(t, y, eph):
        pb, _ = eph.B(t)
        return np.linalg.norm(y[:3] - pb) - d0
    f.terminal = True
    f.direction = -1
    return f


def _ev_closest_B(t, y, eph):
    """Closest approach to B (radial velocity crosses zero from below), only
    counted within 3000 km of B."""
    pb, vb = eph.B(t)
    rr = y[:3] - pb
    d = np.linalg.norm(rr)
    if d > 3.0e6:
        return -1.0
    return rr @ (y[3:] - vb) / d


_ev_closest_B.terminal = True
_ev_closest_B.direction = 1


def miss_bplane(r, v, t, eph, d0=150e3, t_max=60000.0):
    """B-plane coordinates (in-plane, out-of-plane), metres, of the hyperbola
    the rocket is on when it comes within d0 of B's centre (or at its
    closest approach, if it never does). In-plane is signed, so a straight
    hit is the root of a continuous function."""
    sol = propagate(r, v, t, t + t_max, eph, events=[_ev_dist_B(d0), _ev_closest_B])
    if sol.t_events[0].size:
        te, y = sol.t_events[0][0], sol.y_events[0][0]
    elif sol.t_events[1].size:
        te, y = sol.t_events[1][0], sol.y_events[1][0]
    else:
        te, y = sol.t[-1], sol.y[:, -1]
    rr, vv = to_local(y[:3], y[3:], te, eph, "B")
    b, s, _ = b_plane(rr, vv)
    ey = np.array([0.0, 1.0, 0.0])
    ex = np.cross(s, ey); ex /= np.linalg.norm(ex)
    return np.array([b @ ex, b @ ey])


def miss_surface(r, v, t, eph, pad_dir):
    """Where the coasting rocket hits B, as (along-track, cross-track) offsets
    from the pad in metres, measured on the surface."""
    hit, te, rr, vv = arrival(r, v, t, eph, alt=0.0)
    if not hit:
        return None
    u = rr / np.linalg.norm(rr)
    ey = np.array([0.0, 1.0, 0.0])
    ex = np.cross(ey, pad_dir)
    return W.R_P * np.array([u @ ex, u @ ey]), te


def correction(r, v, t, eph, target_fn, n_iter=4, h=0.02):
    """Newton / least-norm: the velocity change dv (3,) that zeroes the
    2-vector target_fn(r, v + dv, t). The Jacobian is by finite differences."""
    dv = np.zeros(3)
    for _ in range(n_iter):
        m0 = target_fn(r, v + dv, t)
        J = np.zeros((2, 3))
        for k in range(3):
            e = np.zeros(3); e[k] = h
            J[:, k] = (target_fn(r, v + dv + e, t) - m0) / h
        dv = dv - np.linalg.pinv(J) @ m0
        if np.linalg.norm(m0) < 1.0:
            break
    return dv, target_fn(r, v + dv, t)


# ----------------------------------------------------------------------
# Departure planning
# ----------------------------------------------------------------------

def parking_angle_at(r, v, t0, t, eph):
    """Orbit angle (A frame) of the coasting rocket at time t, two-body."""
    sol = solve_ivp(lambda tt, y: np.concatenate([y[3:], W.accel_planet_frame(y[None, :3], tt, eph, "A")[0]]),
                    (t0, t), np.concatenate([r, v]), method="DOP853", rtol=1e-10, atol=1e-6)
    return sol.y[:3, -1], sol.y[3:, -1]


def departure_time(r_park, t0, eph, V):
    """First time the (circular-approximation) rocket reaches the burn point
    theta_A(t) + theta_p(V), at least LEAD after the orbit is reached so the
    departure window can open."""
    n_park = W.V_PARK / W.R_PARK
    t_min = t0 + LEAD / n_park
    th_r = W.angle_of(r_park) + n_park * (t_min - t0)
    th_b = eph.theta_A(t_min) + D.theta_p(V)
    return t_min + np.mod(th_b - th_r, 2 * np.pi) / (n_park - W.N_A)


def set_launch_date(eph, r_park, t0, phase_err_deg):
    """Choose the calendar so that the transfer window is open on the first
    pass over the burn point: B leads A by the Hohmann phase angle (plus a
    deliberate error) at the departure time. Real missions do the same thing
    by picking the launch date."""
    tb = departure_time(r_park, t0, eph, W.VINF_DEP)
    eph.theta_B0 = eph.theta_A(tb) + W.PHASE_HOHMANN + np.deg2rad(phase_err_deg) - W.N_B * tb
    return tb


def plan_departure(r_park, v_park, t0, eph, n_iter=8):
    """Find the departure: burn time t_b and target v_inf* (A frame) such that
    the ideal impulsive burn there sends the rocket straight at B (in-plane
    B-plane offset zero). v_inf* points along A's orbital velocity at t_b
    (a tangential, Hohmann-like departure); its size is solved for."""
    n_park = W.V_PARK / W.R_PARK
    V = W.VINF_DEP

    def burn_time(V):
        return departure_time(r_park, t0, eph, V)

    def offset(V):
        tb = burn_time(V)
        rb, vb = parking_angle_at(r_park, v_park, t0, tb, eph)
        th_d = eph.theta_A(tb)
        d_hat = np.array([np.cos(th_d), 0.0, -np.sin(th_d)])
        # impulsive burn: velocity of the target hyperbola at this point,
        # found by Newton on v (so its asymptote matches V * d_hat exactly)
        vh = vb / np.linalg.norm(vb) * np.sqrt(V**2 + 2 * W.GM_P / np.linalg.norm(rb))
        for _ in range(20):
            f = W.v_inf_vector(rb[None], vh[None])[0] - V * d_hat
            if np.linalg.norm(f) < 1e-7:
                break
            J = np.zeros((3, 3))
            for k in range(3):
                e = np.zeros(3); e[k] = 1e-4
                J[:, k] = (W.v_inf_vector(rb[None], (vh + e)[None])[0] - V * d_hat - f) / 1e-4
            vh = vh - np.linalg.lstsq(J, f, rcond=None)[0]
        rs, vs = to_star(rb, vh, tb, eph, "A")
        return miss_bplane(rs, vs, tb, eph)[0], tb, d_hat, rs, vs

    # scan |v_inf*| around the Hohmann value for a sign change of the in-plane
    # B-plane offset (a straight hit), then refine by the secant method
    Vs = W.VINF_DEP + np.arange(-20.0, 15.1, 1.0)
    fs = np.array([offset(V)[0] for V in Vs])
    roots = [i for i in range(len(Vs) - 1) if np.sign(fs[i]) != np.sign(fs[i + 1])
             and abs(fs[i]) < 3e5 and abs(fs[i + 1]) < 3e5]
    if not roots:
        raise RuntimeError("no departure solution near the Hohmann v_inf")
    i = min(roots, key=lambda k: abs(Vs[k] - W.VINF_DEP))
    V0, V1, f0, f1 = Vs[i], Vs[i + 1], fs[i], fs[i + 1]
    for _ in range(n_iter * 2):
        V2 = V1 - f1 * (V1 - V0) / (f1 - f0)
        f2 = offset(V2)[0]
        # keep a bracket (regula falsi, Illinois-free but safe here)
        if np.sign(f2) == np.sign(f0):
            V0, f0 = V2, f2
        else:
            V1, f1 = V2, f2
        if abs(f2) < 1.0:
            break
    f1, tb, d_hat, rs, vs = offset(V2)
    return dict(V=V2, t_b=tb, d_hat=d_hat, theta_d=float(eph.theta_A(tb)), b_inplane=f1,
                r_nom=rs, v_nom=vs)


def nominal_pad(plan, eph):
    """Where the planned ballistic path meets B's surface: the landing pad."""
    hit, te, rr, vv = arrival(plan["r_nom"], plan["v_nom"], plan["t_b"], eph, alt=0.0)
    assert hit, "nominal trajectory misses B"
    return rr / np.linalg.norm(rr), te


# ----------------------------------------------------------------------
# The full mission
# ----------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.rows = []

    def add(self, phase, t, r, v, q, mf, thr=0.0, dx=0.0, dy=0.0):
        self.rows.append((phase, t, r.copy(), v.copy(), q.copy(), mf, thr, dx, dy))

    def arrays(self):
        ph = np.array([x[0] for x in self.rows])
        t = np.array([x[1] for x in self.rows])
        r = np.array([x[2] for x in self.rows]); v = np.array([x[3] for x in self.rows])
        q = np.array([x[4] for x in self.rows]); mf = np.array([x[5] for x in self.rows])
        thr = np.array([x[6] for x in self.rows]); dx = np.array([x[7] for x in self.rows])
        dy = np.array([x[8] for x in self.rows])
        return dict(phase=ph, t=t, r=r, v=v, q=q, mf=mf, thr=thr, dx=dx, dy=dy)


def run_network_phase(state, policy, observe, par, accel, t0, n_steps, rec, phase, to_star_fn,
                      stop_fn=None, every=1, step_hook=None):
    """Fly a network for n_steps of par.dt in some local frame. to_star_fn
    maps (t, r, v, q) local -> star for recording."""
    for i in range(n_steps):
        u = policy(observe(state))
        thr, dx, dy = S.step_rb(state, u, par, accel, state.t)
        if step_hook is not None:
            step_hook(state)
        if i % every == 0:
            rs, vs, qs = to_star_fn(t0 + state.t, state.r[0], state.v[0], state.q[0])
            rec.add(phase, t0 + state.t, rs, vs, qs, state.mf[0], thr[0], dx[0], dy[0])
        if stop_fn is not None and stop_fn(state):
            break
    return state


def execute_burn(r, v, q, mf, t, dv, eph, rec, phase, par=R.P, burn_time=5.0):
    """Reaction-wheel slew to the burn direction (coasting meanwhile), then a
    constant-throttle burn along it, cut off exactly at |dv|."""
    d = dv / np.linalg.norm(dv)
    q_goal = R.q_from_z_to(d[None])[0]
    # slew while coasting
    while True:
        q_new, ang = S.slerp_towards(q[None], q_goal[None], SLEW * 1.0)
        q = q_new[0]
        sol = propagate(r, v, t, t + 1.0, eph)
        r, v, t = sol.y[:3, -1], sol.y[3:, -1], t + 1.0
        rec.add(phase, t, r, v, q, mf)
        if ang[0] <= SLEW * 1.0:
            break
    m = par.m_dry + mf
    thr = min(1.0, np.linalg.norm(dv) * m / (par.T_max * burn_time))
    s = R.State(r[None].copy(), v[None].copy(), q_goal[None].copy(), np.zeros((1, 3)), np.array([mf]))
    acc = lambda x, tt: W.accel_star_frame(x, tt + t, eph)
    got = 0.0
    target = np.linalg.norm(dv)
    while got < target - 1e-9:
        a = par.T_max * thr / (par.m_dry + s.mf[0])
        f = min(1.0, (target - got) / (a * par.dt))
        S.step_rb(s, np.array([[thr * f, 0.0, 0.0]]), par, acc, s.t)
        s.w[:] = 0.0; s.q[:] = q_goal          # the wheels hold the attitude
        got += a * f * par.dt
        rec.add(phase, t + s.t, s.r[0], s.v[0], s.q[0], s.mf[0], thr * f)
    return s.r[0], s.v[0], s.q[0], s.mf[0], t + s.t


def coast_star(r, v, q, mf, t0, t1, eph, rec, phase, dt_rec=20.0, q_goal_fn=None, event=None):
    """Engine-off coast in the full field, recorded every dt_rec seconds.
    q_goal_fn(t, r, v) -> attitude to slew toward (reaction wheels)."""
    sol = propagate(r, v, t0, t1, eph, events=event, dense=True)
    t_end = sol.t[-1]
    ts = np.arange(t0, t_end, dt_rec)
    for tt in ts[1:]:
        y = sol.sol(tt)
        if q_goal_fn is not None:
            q = S.slerp_towards(q[None], q_goal_fn(tt, y[:3], y[3:])[None], SLEW * dt_rec)[0][0]
        rec.add(phase, tt, y[:3], y[3:], q, mf)
    y = sol.y[:, -1]
    rec.add(phase, t_end, y[:3], y[3:], q, mf)
    return y[:3], y[3:], q, t_end


def fly(nets, seed=0, theta_A0=None, phase_err_deg=None, record=True, verbose=True):
    """One full mission. nets = dict(launch=theta, depart=theta, land=theta).
    Returns a dict of outcomes (and the recording)."""
    rng = np.random.default_rng(seed)
    th_A0 = rng.uniform(3.1, 4.1) if theta_A0 is None else theta_A0
    perr = 0.0 if phase_err_deg is None else phase_err_deg
    eph = W.Ephemeris(theta_A0=th_A0, theta_B0=th_A0 + W.PHASE_HOHMANN + np.deg2rad(perr))
    rec = Recorder()
    out = dict(seed=seed, theta_A0=th_A0, phase_err_deg=perr, eph=eph)
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    # ---------- 1. launch (A frame, truth) ----------
    par = LAUNCH_PAR
    s = O.reset(1, rng, par)
    s.mf[:] = W.TANK
    pol = EO.single_policy(nets["launch"])
    accA = S.planet_accel_fn(eph, "A", 0.0)
    to_starA = lambda t, r, v, q: (*to_star(r, v, t, eph, "A"), q)
    rec.add("launch", 0.0, *to_star(s.r[0], s.v[0], 0.0, eph, "A"), s.q[0], s.mf[0])

    def hold_pad(st):
        h = R.altitude(st.r, par)
        hold = ~st.lifted & (h < 0)
        if hold.any():
            st.r[hold] = par.pad; st.v[hold] = 0; st.w[hold] = 0; st.q[hold] = st.q_pad[hold]
        st.lifted |= h > 1.0
        if (st.lifted & (h <= 0)).any():
            st.crashed |= st.lifted & (h <= 0); st.alive[:] = False

    s = run_network_phase(s, pol, lambda st: O.observe(st, par), par, accA, 0.0,
                          int(round(par.t_max / par.dt)), rec, "launch", to_starA, step_hook=hold_pad)
    ok_orbit = bool(O.in_band(s.r, s.v, par)[0]) and np.linalg.norm(s.w[0]) <= par.w_max
    out.update(launch_ok=ok_orbit, fuel_after_launch=float(s.mf[0]))
    log(f"[launch] orbit={ok_orbit}  fuel left {s.mf[0]:.0f} kg")
    if not ok_orbit:
        out["result"] = "launch failed"; out["rec"] = rec.arrays() if record else None
        return out
    t_now = s.t
    r_park, v_park = s.r[0].copy(), s.v[0].copy()

    # ---------- 2. plan the departure ----------
    set_launch_date(eph, r_park, t_now, perr)
    plan = plan_departure(r_park, v_park, t_now, eph)
    pad_dir, t_impact_nom = nominal_pad(plan, eph)
    out.update(plan=plan, pad_dir=pad_dir)
    log(f"[plan] v_inf* = {plan['V']:.2f} m/s  burn at t = {plan['t_b']:.0f} s  "
        f"(B-plane offset {plan['b_inplane']:.1f} m)  nominal arrival t = {t_impact_nom/3600:.2f} h")

    # ---------- 3. coast in parking orbit to the start of the window ----------
    th_d = plan["theta_d"]
    n_park = W.V_PARK / W.R_PARK
    # (the window opens LEAD before the burn point; the burn point drifts with A by ~0.02 deg/s)
    t_open = plan["t_b"] - LEAD / n_park
    s.t = 0.0
    q_hold = s.q[0].copy()
    sc = R.State(s.r.copy(), s.v.copy(), s.q.copy(), s.w.copy(), s.mf.copy())
    cpar = R.Params(); cpar.dt = 0.5
    t0 = t_now
    accA2 = S.planet_accel_fn(eph, "A", t0)
    n = int(np.floor((t_open - t0) / cpar.dt))
    for i in range(n):
        th0 = W.angle_of(sc.r[0])
        S.step_rb(sc, np.zeros((1, 3)), cpar, accA2, sc.t)
        # reaction wheels hold the attitude fixed relative to the local horizon
        # (turning with the orbit), so the departure network starts with the
        # attitude the launch left, as in its training
        dth = np.angle(np.exp(1j * (W.angle_of(sc.r[0]) - th0)))
        sc.q = S.q_mul(S.q_about_y(dth), sc.q); sc.w[:] = 0.0
        if i % 10 == 0:
            rec.add("parking", t0 + sc.t, *to_star(sc.r[0], sc.v[0], t0 + sc.t, eph, "A"), sc.q[0], sc.mf[0])
    t_now = t0 + sc.t

    # ---------- 4. departure network (target frame) ----------
    # the window closes WINDOW_AFTER seconds after the burn point, measured in the target frame
    go = np.mod(D.theta_p(plan["V"]) - W.angle_of(S.rot_vec_y(sc.r, -th_d)), 2 * np.pi)
    deadline = go / n_park + D.WINDOW_AFTER
    sd = D.make_state(sc.r.copy(), sc.v.copy(), sc.q.copy(), sc.w.copy(), sc.mf.copy(), [plan["V"]],
                      deadline=deadline)
    # target frame = A frame rotated by -theta_d. Fly in the A frame; observe in the target frame.
    qrot = S.q_about_y(-th_d)[0]
    qrot_inv = S.q_about_y(th_d)[0]

    def obs_dep(st):
        tmp = D.make_state(S.rot_vec_y(st.r, -th_d), S.rot_vec_y(st.v, -th_d),
                           S.q_mul(qrot[None], st.q), st.w, st.mf, st.vt, deadline=st.deadline)
        tmp.t = st.t
        return D.observe(tmp, DEP_PAR)

    dep_pol = G.single_policy(nets["depart"], D.N_OBS)
    accA3 = S.planet_accel_fn(eph, "A", t_now)
    sd.t = 0.0
    sd = run_network_phase(sd, dep_pol, obs_dep, DEP_PAR, accA3, t_now, int(round(float(sd.deadline[0]) / DEP_PAR.dt)),
                           rec, "departure", to_starA)
    vi = W.v_inf_vector(sd.r, sd.v)[0]
    err = np.linalg.norm(vi - plan["V"] * plan["d_hat"])
    t_now = t_now + sd.t
    out.update(dep_err=float(err), dep_spin=float(np.linalg.norm(sd.w[0])),
               fuel_after_dep=float(sd.mf[0]))
    log(f"[depart] |v_inf - v_inf*| = {err:.2f} m/s  spin {np.linalg.norm(sd.w[0]):.3f} rad/s  fuel left {sd.mf[0]:.0f} kg")

    # ---------- 5. cruise with two course corrections (star frame) ----------
    r, v = to_star(sd.r[0], sd.v[0], t_now, eph, "A")
    q, mf = sd.q[0].copy(), float(sd.mf[0])
    r, v, q, t_now = coast_star(r, v, q, mf, t_now, t_now + TCM1_AFTER, eph, rec, "cruise", dt_rec=10.0)
    tgt1 = lambda rr, vv, tt: miss_bplane(rr, vv, tt, eph)
    dv1, res1 = correction(r, v, t_now, eph, tgt1)
    log(f"[TCM-1] dv = {np.linalg.norm(dv1):.3f} m/s (B-plane miss before: {np.linalg.norm(tgt1(r, v, t_now))/1e3:.1f} km)")
    r, v, q, mf, t_now = execute_burn(r, v, q, mf, t_now, dv1, eph, rec, "tcm1")
    # when do we reach the handoff altitude?
    hit, t_h, _, _ = arrival(r, v, t_now, eph, alt=H_HANDOFF)
    t_tcm2 = max(t_now + 100.0, t_h - TCM2_BEFORE)
    r, v, q, t_now = coast_star(r, v, q, mf, t_now, t_tcm2, eph, rec, "cruise", dt_rec=30.0)

    def tgt2(rr, vv, tt):
        m = miss_surface(rr, vv, tt, eph, pad_dir)
        if m is None:
            return miss_bplane(rr, vv, tt, eph) * 10.0
        return m[0]
    m_before = miss_surface(r, v, t_now, eph, pad_dir)
    dv2, res2 = correction(r, v, t_now, eph, tgt2)
    log(f"[TCM-2] dv = {np.linalg.norm(dv2):.3f} m/s (surface miss before: "
        f"{'no hit' if m_before is None else f'{np.linalg.norm(m_before[0]):.0f} m'}, after: {np.linalg.norm(res2):.1f} m)")
    r, v, q, mf, t_now = execute_burn(r, v, q, mf, t_now, dv2, eph, rec, "tcm2")
    out.update(tcm1=float(np.linalg.norm(dv1)), tcm2=float(np.linalg.norm(dv2)))

    # ---------- 6. approach: coast to 40 km, turning the nose at B ----------
    def nose_down(tt, rr, vv):
        pb, _ = eph.B(tt)
        d = -(rr - pb); d /= np.linalg.norm(d)
        return R.q_from_z_to(d[None])[0]
    r, v, q, t_now = coast_star(r, v, q, mf, t_now, t_now + 1e5, eph, rec, "approach", dt_rec=10.0,
                                q_goal_fn=nose_down, event=_ev_alt_B(H_HANDOFF))

    # ---------- 7. landing network (B pad frame, truth) ----------
    beta = W.angle_of(pad_dir)
    rl, vl = to_local(r, v, t_now, eph, "B")
    rp, vp = S.rot_vec_y(rl, -beta), S.rot_vec_y(vl, -beta)
    qp = S.q_mul(S.q_about_y(-beta), q[None])[0]
    sl = R.State(rp[None], vp[None], qp[None], np.zeros((1, 3)), np.array([mf]))
    qb = S.q_about_y(beta)[0]

    def to_starB(tt, rr, vv, qq):
        rs, vs = to_star(S.rot_vec_y(rr, beta), S.rot_vec_y(vv, beta), tt, eph, "B")
        return rs, vs, S.q_mul(qb[None], qq[None])[0]

    def accB(x, tt):
        xl = S.rot_vec_y(x, beta)
        return S.rot_vec_y(W.accel_planet_frame(xl, tt + t_land0, eph, "B"), -beta)
    t_land0 = t_now
    land_pol = G.single_policy(nets["land"], AR.N_OBS)
    par = ARR_PAR
    landed = np.zeros(1, bool)

    def stop(st):
        h = R.altitude(st.r, par)
        return bool((h <= 0).any())
    sl = run_network_phase(sl, land_pol, lambda st: R.observe(st, par), par, accB, t_now,
                           int(round(par.t_max / par.dt)), rec, "landing", to_starB, stop_fn=stop)
    d, speed, tilt, wmag = R.touchdown_metrics(sl, par)
    landed = bool(R.landed_mask(sl, par)[0] and R.altitude(sl.r, par)[0] <= 0)
    t_now = t_now + sl.t
    out.update(landed=landed, land_dist=float(d[0]), land_speed=float(speed[0]), land_tilt=float(np.degrees(tilt[0])),
               fuel_left=float(sl.mf[0]), t_total=float(t_now), handoff_t=float(t_land0))
    out["result"] = "landed" if landed else "crashed/failed landing"
    log(f"[land] {out['result']}: {d[0]:.1f} m from the pad at {speed[0]:.2f} m/s, tilt {np.degrees(tilt[0]):.1f} deg; "
        f"fuel left {sl.mf[0]:.0f} kg; mission time {t_now/3600:.2f} h")
    if record:
        out["rec"] = rec.arrays()
    return out
