"""SNES training for the launch-to-orbit task.

Same algorithm and network shape as es.py / policy.py for the landing
(mirrored sampling, rank utilities, natural-gradient steps on mu and sigma,
a 32-unit tanh MLP), only the environment and the observation size change.
There is no curriculum: the start is always the pad.
"""

import time
import numpy as np
import rocket_orbit as O
from es import utilities

P = O.P
H_HIDDEN = 32
N_ACT = 3


def n_params(n_obs=O.N_OBS, h=H_HIDDEN, n_act=N_ACT):
    return n_obs * h + h + h * n_act + n_act


def unpack(theta, n_obs=O.N_OBS, h=H_HIDDEN, n_act=N_ACT):
    theta = np.atleast_2d(theta)
    p = theta.shape[0]
    i = 0
    W1 = theta[:, i:i + n_obs * h].reshape(p, n_obs, h); i += n_obs * h
    b1 = theta[:, i:i + h].reshape(p, 1, h); i += h
    W2 = theta[:, i:i + h * n_act].reshape(p, h, n_act); i += h * n_act
    b2 = theta[:, i:i + n_act].reshape(p, 1, n_act)
    return W1, b1, W2, b2


def _head(z):
    thr = 1.0 / (1.0 + np.exp(-z[..., :1]))
    return np.concatenate([thr, np.tanh(z[..., 1:])], axis=-1)


class BatchPolicy:
    def __init__(self, theta, k_envs):
        self.W1, self.b1, self.W2, self.b2 = unpack(theta)
        self.p, self.k = self.W1.shape[0], k_envs

    def __call__(self, obs):
        x = obs.reshape(self.p, self.k, -1)
        hh = np.tanh(np.einsum("pki,pih->pkh", x, self.W1) + self.b1)
        return _head(np.einsum("pkh,pha->pka", hh, self.W2) + self.b2).reshape(self.p * self.k, N_ACT)


def single_policy(theta):
    W1, b1, W2, b2 = unpack(theta)
    return lambda obs: _head(np.tanh(obs @ W1[0] + b1[0]) @ W2[0] + b2[0])


def tile_state(s0, pop):
    s = O.OState(np.tile(s0.r, (pop, 1)), np.tile(s0.v, (pop, 1)), np.tile(s0.q, (pop, 1)),
                 np.tile(s0.w, (pop, 1)), np.tile(s0.mf, pop))
    return s


def difficulty_at(gen, n_gen, warm=0.5):
    return min(1.0, gen / (warm * n_gen)) if warm > 0 else 1.0


def evaluate(theta, k_envs, seed, difficulty=1.0, par=P):
    pop = theta.shape[0]
    s0 = O.reset(k_envs, np.random.default_rng(seed), par, difficulty)
    s = tile_state(s0, pop)
    s.lifted = np.tile(s0.lifted, pop)
    out = O.rollout(BatchPolicy(theta, k_envs), s, par)
    return (out["reward"].reshape(pop, k_envs).mean(1), out["orbit"].reshape(pop, k_envs).mean(1))


def train(seed=0, n_gen=1000, pop=64, k_envs=24, sigma0=0.5, eta_mu=1.0, eta_sigma=None,
          sigma_min=0.01, sigma_max=2.0, warm=0.5, mu0=None, par=P, eval_every=20, n_eval=256, eval_seed=99991,
          checkpoints=(), verbose=True, log=None):
    rng = np.random.default_rng(seed)
    d = n_params()
    mu = np.zeros(d) if mu0 is None else np.array(mu0, float)
    sigma = np.full(d, sigma0)
    if eta_sigma is None:
        eta_sigma = (3.0 + np.log(d)) / (5.0 * np.sqrt(d))
    half = pop // 2
    u = utilities(pop)
    hist = dict(gen=[], train_reward=[], train_orbit=[], sigma=[], difficulty=[],
                eval_gen=[], eval_reward=[], eval_orbit=[])
    best = (-1e9, mu.copy())
    snaps = {0: mu.copy()} if 0 in checkpoints else {}
    t0 = time.time()
    for gen in range(n_gen):
        eps = rng.standard_normal((half, d))
        eps = np.concatenate([eps, -eps], axis=0)
        diff = difficulty_at(gen, n_gen, warm)
        rew, orb = evaluate(mu + sigma * eps, k_envs, int(rng.integers(1 << 31)), diff, par)
        w = np.zeros(pop); w[np.argsort(-rew)] = u
        mu = mu + eta_mu * sigma * (eps.T @ w)
        sigma = np.clip(sigma * np.exp(0.5 * eta_sigma * ((eps**2 - 1.0).T @ w)), sigma_min, sigma_max)
        if gen + 1 in checkpoints:
            snaps[gen + 1] = mu.copy()
        hist["gen"].append(gen); hist["train_reward"].append(float(rew.mean()))
        hist["train_orbit"].append(float(orb.mean())); hist["sigma"].append(float(sigma.mean())); hist["difficulty"].append(diff)
        if (gen + 1) % eval_every == 0 or gen == n_gen - 1:
            er, eo = evaluate(mu[None, :], n_eval, eval_seed, 1.0, par)
            hist["eval_gen"].append(gen + 1); hist["eval_reward"].append(float(er[0]))
            hist["eval_orbit"].append(float(eo[0]))
            if er[0] > best[0]:
                best = (float(er[0]), mu.copy())
            if verbose:
                msg = (f"  gen {gen+1:4d}/{n_gen}  d={diff:.2f}  train R={rew.mean():7.1f} orb={100*orb.mean():4.0f}%  holdout R={er[0]:7.1f}  "
                       f"orbit={100*eo[0]:5.1f}%  sig={sigma.mean():.3f}  [{time.time()-t0:.0f}s]")
                print(msg, flush=True)
    return dict(mu=mu, best=best[1], best_eval_reward=best[0], hist=hist, snaps=snaps)


if __name__ == "__main__":
    import sys
    n_gen = int(sys.argv[1]); sd = int(sys.argv[2]); tag = sys.argv[3]
    init = sys.argv[4] if len(sys.argv) > 4 else None       # fine-tune from this .npz ('best')
    ck = tuple(range(0, n_gen + 1, 25))
    print(f"=== {tag} seed {sd}, {n_gen} generations, init={init} ===", flush=True)
    if init:
        r = train(seed=sd, n_gen=n_gen, checkpoints=ck, warm=0.0, sigma0=0.05, mu0=np.load(init)["best"])
    else:
        r = train(seed=sd, n_gen=n_gen, checkpoints=ck, warm=0.4)
    gens = sorted(r["snaps"])
    np.savez(f"{tag}_seed{sd}.npz", mu=r["mu"], best=r["best"],
             snap_gens=np.array(gens), snaps=np.array([r["snaps"][g] for g in gens]),
             **{f"h_{k}": np.array(v) for k, v in r["hist"].items()})
    print(f"  -> final holdout orbit {100*r['hist']['eval_orbit'][-1]:.1f}%", flush=True)
