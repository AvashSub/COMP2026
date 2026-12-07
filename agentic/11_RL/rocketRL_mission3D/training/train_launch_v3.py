"""Launch v3: no unnecessary spinning on the way up.

v2 only priced rotation lightly (0.5 per radian turned) and checked the rate
at the end, so the network kept tumbling 5 turns during the climb. v3 adds a
hard limit: if the body rate ever exceeds LIM, the flight ends as a failure
('lost control', -30, state frozen, like a crash). Fine-tuning straight to a
tight limit fails (every candidate breaks it at once, so nothing ranks above
anything else), so the limit is a curriculum: it starts at 1.1 rad/s, above
what the old network does, and tightens linearly to LIM_END over the first
60% of training. The running price per radian turned is also raised to W_SPIN.
usage: python3 train_launch_v3.py N SEED SIGMA0 LIM_END W_SPIN TAG"""
import sys; sys.path.insert(0, '.')
import numpy as np, rocket_orbit as O, rocket3d as R, es_orbit as EO
N, sd, sig0, lim_end, wspin, tag = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
O.P.m_fuel0 = 800.0; O.P.fuel0 = (770.0, 800.0)
O.W.w_spin = wspin
INIT = sys.argv[7] if len(sys.argv) > 7 else './runs/launch800_seed3.npz'
LIM0 = lim_end if len(sys.argv) > 7 else 1.1
LIM = [LIM0]
_orig = O.rollout


def rollout_v3(policy, s, par=O.P, record=False, rw=O.W):
    """rocket_orbit.rollout plus the body-rate limit (copy of its loop)."""
    n = s.n
    reward = np.zeros(n)
    phi = O.potential(s.r, s.v, par, rw)
    outcome = np.zeros(n, dtype=np.int8)
    k_run = rw.lam_run * par.dt / par.t_max
    spun = np.zeros(n, bool)
    for _ in range(int(round(par.t_max / par.dt))):
        live = s.alive.copy()
        if live.any():
            u = policy(O.observe(s, par))
            thr, dx, dy = O.step(s, u, par)
            phi = np.where(live, O.potential(s.r, s.v, par, rw), phi)
        else:
            thr = np.zeros(n); s.t += par.dt
        spin = np.linalg.norm(s.w, axis=1)
        reward += k_run * phi - np.where(live, rw.w_fuel * thr * par.dt + rw.w_spin * spin * par.dt, 0.0)
        h = R.altitude(s.r, par)
        hit = s.alive & s.lifted & (h <= 0.0)
        out = s.alive & (np.linalg.norm(s.r, axis=1) > par.r_out)
        lost = s.alive & ~hit & ~out & (spin > LIM[0])
        outcome = np.where(hit | lost, 1, outcome); outcome = np.where(out, 2, outcome)
        spun |= lost
        s.alive &= ~hit & ~out & ~lost
    spin_end = np.linalg.norm(s.w, axis=1)
    ok = O.in_band(s.r, s.v, par) & (outcome == 0) & (spin_end <= par.w_max)
    reward += rw.lam_end * phi - rw.w_spin_end * np.log1p(spin_end / rw.w_s) + rw.r_orbit * ok
    reward -= rw.p_crash * (outcome == 1) + rw.p_out * (outcome == 2)
    return dict(reward=reward, orbit=ok, state=s, outcome=outcome, spun=spun)


O.rollout = rollout_v3


def diff_hook(gen, n_gen, warm):
    LIM[0] = lim_end + (LIM0 - lim_end) * max(0.0, 1.0 - gen / (0.6 * n_gen))
    return 1.0


EO.difficulty_at = diff_hook
_eval = EO.evaluate


def eval_at_final(theta, k_envs, seed, difficulty=1.0, par=O.P):
    if k_envs >= 256:                    # the hold-out check always uses the final limit
        keep = LIM[0]; LIM[0] = lim_end
        r = _eval(theta, k_envs, seed, difficulty, par); LIM[0] = keep
        return r
    return _eval(theta, k_envs, seed, difficulty, par)


EO.evaluate = eval_at_final
mu0 = np.load(INIT)['best']
ck = tuple(range(0, N + 1, 25))
r = EO.train(seed=sd, n_gen=N, warm=0.6, sigma0=sig0, mu0=mu0, par=O.P, checkpoints=ck)
g = sorted(r['snaps'])
np.savez(f'./runs/{tag}_seed{sd}.npz', mu=r['mu'], best=r['best'], lim_end=lim_end, w_spin=wspin,
         snap_gens=np.array(g), snaps=np.array([r['snaps'][k] for k in g]),
         **{f'h_{k}': np.array(v) for k, v in r['hist'].items()})
print('done', flush=True)
