"""SNES, the same algorithm as es_orbit.py, for any environment.

An environment is a module or object with
    N_OBS                     observation size
    reset(n, rng, difficulty) -> batched state
    tile(s0, pop)             -> the state repeated for pop candidates
    rollout(policy, s)        -> dict with 'reward' and 'success' (N,)
"""

import time
import numpy as np

H_HIDDEN = 32
N_ACT = 3


def utilities(n):
    u = np.maximum(0.0, np.log(n / 2.0 + 1.0) - np.log(np.arange(1, n + 1)))
    u /= u.sum()
    return u - 1.0 / n


def n_params(n_obs, h=H_HIDDEN, n_act=N_ACT):
    return n_obs * h + h + h * n_act + n_act


def unpack(theta, n_obs, h=H_HIDDEN, n_act=N_ACT):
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
    def __init__(self, theta, k_envs, n_obs):
        self.W1, self.b1, self.W2, self.b2 = unpack(theta, n_obs)
        self.p, self.k = self.W1.shape[0], k_envs

    def __call__(self, obs):
        x = obs.reshape(self.p, self.k, -1)
        hh = np.tanh(np.einsum("pki,pih->pkh", x, self.W1) + self.b1)
        return _head(np.einsum("pkh,pha->pka", hh, self.W2) + self.b2).reshape(self.p * self.k, N_ACT)


def single_policy(theta, n_obs):
    W1, b1, W2, b2 = unpack(theta, n_obs)
    return lambda obs: _head(np.tanh(obs @ W1[0] + b1[0]) @ W2[0] + b2[0])


def difficulty_at(gen, n_gen, warm):
    return min(1.0, gen / (warm * n_gen)) if warm > 0 else 1.0


def evaluate(env, theta, k_envs, seed, difficulty=1.0):
    pop = theta.shape[0]
    s0 = env.reset(k_envs, np.random.default_rng(seed), difficulty)
    out = env.rollout(BatchPolicy(theta, k_envs, env.N_OBS), env.tile(s0, pop))
    return out["reward"].reshape(pop, k_envs).mean(1), out["success"].reshape(pop, k_envs).mean(1)


def train(env, seed=0, n_gen=1000, pop=64, k_envs=24, sigma0=0.5, eta_mu=1.0, eta_sigma=None,
          sigma_min=0.01, sigma_max=2.0, warm=0.0, mu0=None, eval_every=20, n_eval=256,
          eval_seed=99991, checkpoints=(), verbose=True, save=None):
    rng = np.random.default_rng(seed)
    d = n_params(env.N_OBS)
    mu = np.zeros(d) if mu0 is None else np.array(mu0, float)
    sigma = np.full(d, sigma0)
    if eta_sigma is None:
        eta_sigma = (3.0 + np.log(d)) / (5.0 * np.sqrt(d))
    half = pop // 2
    u = utilities(pop)
    hist = dict(gen=[], train_reward=[], train_success=[], sigma=[], difficulty=[],
                eval_gen=[], eval_reward=[], eval_success=[])
    best = (-1e18, mu.copy())
    snaps = {}
    t0 = time.time()
    # generation 0: how the starting network does, before any update
    er, es_ = evaluate(env, mu[None, :], n_eval, eval_seed, 1.0)
    hist["eval_gen"].append(0); hist["eval_reward"].append(float(er[0])); hist["eval_success"].append(float(es_[0]))
    if 0 in checkpoints:
        snaps[0] = mu.copy()
    if verbose:
        print(f"  gen    0  holdout R={er[0]:9.1f}  success={100*es_[0]:5.1f}%", flush=True)
    for gen in range(n_gen):
        eps = rng.standard_normal((half, d))
        eps = np.concatenate([eps, -eps], axis=0)
        diff = difficulty_at(gen, n_gen, warm)
        rew, suc = evaluate(env, mu + sigma * eps, k_envs, int(rng.integers(1 << 31)), diff)
        w = np.zeros(pop); w[np.argsort(-rew)] = u
        mu = mu + eta_mu * sigma * (eps.T @ w)
        sigma = np.clip(sigma * np.exp(0.5 * eta_sigma * ((eps**2 - 1.0).T @ w)), sigma_min, sigma_max)
        if gen + 1 in checkpoints:
            snaps[gen + 1] = mu.copy()
        hist["gen"].append(gen + 1); hist["train_reward"].append(float(rew.mean()))
        hist["train_success"].append(float(suc.mean())); hist["sigma"].append(float(sigma.mean()))
        hist["difficulty"].append(diff)
        if (gen + 1) % eval_every == 0 or gen == n_gen - 1:
            er, es_ = evaluate(env, mu[None, :], n_eval, eval_seed, 1.0)
            hist["eval_gen"].append(gen + 1); hist["eval_reward"].append(float(er[0]))
            hist["eval_success"].append(float(es_[0]))
            if er[0] > best[0]:
                best = (float(er[0]), mu.copy())
            if verbose:
                print(f"  gen {gen+1:4d}/{n_gen}  d={diff:.2f}  train R={rew.mean():9.1f} ok={100*suc.mean():4.0f}%  "
                      f"holdout R={er[0]:9.1f}  success={100*es_[0]:5.1f}%  sig={sigma.mean():.3f}  "
                      f"[{time.time()-t0:.0f}s]", flush=True)
            if save:
                _save(save, mu, best[1], snaps, hist)
    if save:
        _save(save, mu, best[1], snaps, hist)
    return dict(mu=mu, best=best[1], hist=hist, snaps=snaps)


def _save(path, mu, best, snaps, hist):
    g = sorted(snaps)
    np.savez(path, mu=mu, best=best, snap_gens=np.array(g, int),
             snaps=np.array([snaps[k] for k in g]) if g else np.zeros((0, mu.size)),
             **{f"h_{k}": np.array(v) for k, v in hist.items()})
