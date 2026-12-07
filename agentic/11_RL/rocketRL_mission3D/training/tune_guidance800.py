"""Tune the classical ascent guidance for the 800 kg mission rocket, scoring
orbit rate minus fuel minus how much the rocket rotates on the way up."""
import sys, json; sys.path.insert(0, '.')
import numpy as np, rocket_orbit as O
O.P.m_fuel0 = 800.0; O.P.fuel0 = (770.0, 800.0)
import baseline_orbit as B
rng = np.random.default_rng(0)
space = dict(h1=(20, 600), h2=(500, 4000), theta_end=(np.deg2rad(55), np.deg2rad(90)), kappa=(0.3, 1.5),
             kp=(1.0, 8.0), kd=(1.0, 8.0), vr_trig=(0.0, 20.0), thr_steer=(0.03, 0.25), k_y=(0.0, 5.0), apo_margin=(-300.0, 300.0))
center = json.load(open('./baseline_orbit_best.json')); width = 1.0
n_cfg, n_st = 160, 12
for rd in range(4):
    cfg = {}
    for k, (lo, hi) in space.items():
        span = (hi - lo) * 0.3 * width
        cfg[k] = np.clip(center[k] + rng.uniform(-span, span, n_cfg), lo, hi); cfg[k][0] = center[k]
    s = O.reset(n_st, np.random.default_rng(1000 + rd))
    S = O.OState(np.tile(s.r, (n_cfg, 1)), np.tile(s.v, (n_cfg, 1)), np.tile(s.q, (n_cfg, 1)), np.tile(s.w, (n_cfg, 1)), np.tile(s.mf, n_cfg))
    ctrl = B.AscentGuidance(**{k: np.repeat(v, n_st) for k, v in cfg.items()})
    out = B.rollout_guidance(ctrl, S, record=True)
    w = np.linalg.norm(out['traj']['w'], axis=2)
    turned = (w.sum(0) * O.P.dt).reshape(n_cfg, n_st).mean(1); peak = w.max(0).reshape(n_cfg, n_st).max(1)
    orb = out['orbit'].reshape(n_cfg, n_st).mean(1); fuel = out['fuel_used'].reshape(n_cfg, n_st).mean(1)
    score = orb - fuel / 1000 - 0.02 * turned - 0.5 * np.maximum(peak - 0.2, 0)
    i = int(np.argmax(score)); center = {k: float(v[i]) for k, v in cfg.items()}; width *= 0.6
    print(f"round {rd}: orbit {100*orb[i]:.0f}% fuel {fuel[i]:.0f} kg turned {turned[i]:.1f} rad peak {peak[i]:.2f} rad/s", flush=True)
json.dump(center, open('guidance800.json', 'w'), indent=1)
