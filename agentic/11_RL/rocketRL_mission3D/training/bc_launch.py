"""Behaviour cloning + DAgger: the 27 -> 32 -> 3 launch network imitates the
tuned classical ascent guidance (a smooth autopilot that turns the rocket only
~3 rad on the way up). Fly the student, label every state it visits with the
teacher's action, refit, repeat."""
import sys, json; sys.path.insert(0, '.'); sys.path.insert(0, '.')
import numpy as np, rocket_orbit as O
O.P.m_fuel0 = 800.0; O.P.fuel0 = (770.0, 800.0)
import baseline_orbit as B, es_gen as G
K = json.load(open('guidance800.json'))
NOBS = O.N_OBS


def fit(theta, X, Y, epochs, lr=3e-3, batch=1024, seed=0):
    rng = np.random.default_rng(seed)
    m = np.zeros_like(theta); v = np.zeros_like(theta); t = 0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]; x, y = X[idx], Y[idx]
            W1, b1, W2, b2 = [a[0] for a in G.unpack(theta, NOBS)]
            h = np.tanh(x @ W1 + b1); z = h @ W2 + b2
            thr = 1 / (1 + np.exp(-z[:, 0])); gim = np.tanh(z[:, 1:])
            dz = np.empty_like(z)
            dz[:, 0] = 2 * (thr - y[:, 0]) * thr * (1 - thr) * 3.0      # throttle weighted up
            dz[:, 1:] = 2 * (gim - y[:, 1:]) * (1 - gim**2)
            dz /= len(x)
            gW2 = h.T @ dz; gb2 = dz.sum(0, keepdims=True)
            dh = dz @ W2.T * (1 - h**2); gW1 = x.T @ dh; gb1 = dh.sum(0, keepdims=True)
            g = np.concatenate([gW1.ravel(), gb1.ravel(), gW2.ravel(), gb2.ravel()])
            t += 1; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            theta = theta - lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return theta


def collect(theta, n, seed, beta, every=3):
    s = O.reset(n, np.random.default_rng(seed))
    teach = B.AscentGuidance(**K); teach.phase = None
    stud = G.single_policy(theta, NOBS) if theta is not None else None
    rng = np.random.default_rng(seed + 1)
    use_t = rng.uniform(size=n) < beta
    X, Y = [], []
    for k in range(int(O.P.t_max / O.P.dt)):
        obs = O.observe(s); a_t = teach(obs, s=s)
        if k % every == 0:
            X.append(obs[s.alive]); Y.append(a_t[s.alive])
        a = a_t if stud is None else np.where(use_t[:, None], a_t, stud(obs))
        O.step(s, a)
        h = np.linalg.norm(s.r, axis=1) - O.P.R_p
        s.alive &= ~(s.lifted & (h <= 0))
    return np.concatenate(X), np.concatenate(Y)


def evaluate(theta, n=256):
    s = O.reset(n, np.random.default_rng(99991))
    o = O.rollout(G.single_policy(theta, NOBS), s, record=True)
    w = np.linalg.norm(o['traj']['w'], axis=2)
    return o['orbit'].mean(), np.median(w.sum(0) * O.P.dt), np.median(w.max(0)), o['fuel_used'].mean()


theta = 0.1 * np.random.default_rng(0).standard_normal(G.n_params(NOBS))
X, Y = collect(None, 384, 1, 1.0)
theta = fit(theta, X, Y, 40)
hist = []
for it in range(8):
    o, turned, peak, fuel = evaluate(theta)
    hist.append(o); print(f"DAgger {it}: orbit {100*o:.1f}%  turned {turned:.1f} rad  peak {peak:.2f} rad/s  fuel {fuel:.0f} kg  data {len(X)}", flush=True)
    Xn, Yn = collect(theta, 384, 10 + it, max(0.0, 0.5 - 0.1 * it))
    X = np.concatenate([X, Xn]); Y = np.concatenate([Y, Yn])
    if len(X) > 2_500_000:
        keep = np.random.default_rng(it).choice(len(X), 2_500_000, replace=False); X, Y = X[keep], Y[keep]
    theta = fit(theta, X, Y, 12, lr=2e-3, seed=it)
o, turned, peak, fuel = evaluate(theta)
print(f"final: orbit {100*o:.1f}%  turned {turned:.1f} rad  peak {peak:.2f} rad/s  fuel {fuel:.0f} kg", flush=True)
np.savez('bc_launch800.npz', best=theta, mu=theta, hist=np.array(hist))
