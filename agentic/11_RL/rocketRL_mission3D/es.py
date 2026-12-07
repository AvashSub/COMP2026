"""Separable natural evolution strategies (SNES) for the 3D lander.

Plain CEM collapses on this problem: the elite standard deviation shrinks
faster than the search finds the landing basin, and once sigma hits zero the
population is a single point. SNES instead takes a natural-gradient step on
both the mean and the per-coordinate sigma, using rank-based utilities, so the
step size adapts instead of decaying on a fixed schedule.

Per generation
--------------
  s_i ~ N(0, I),  theta_i = mu + sigma * s_i        (mirrored: +/- s_i)
  f_i = mean return of theta_i over k shared initial conditions
  u_i = rank-based utility of f_i (best gets the most weight, mean zero)
  mu    <- mu + eta_mu * sigma * sum_i u_i s_i
  sigma <- sigma * exp(eta_sigma/2 * sum_i u_i (s_i^2 - 1))

Mirrored sampling kills the first-order noise in the gradient estimate, and
the rank transform makes the step invariant to how the reward is scaled.
"""

import time
import numpy as np
import rocket3d as R
import policy as PL

P = R.P


def utilities(n):
    """Standard NES rank weights: positive for the better half, mean zero."""
    u = np.maximum(0.0, np.log(n / 2.0 + 1.0) - np.log(np.arange(1, n + 1)))
    u /= u.sum()
    return u - 1.0 / n


def difficulty_at(gen, n_gen, d0=0.0, warm=0.5):
    if warm <= 0:
        return 1.0
    return d0 + (1.0 - d0) * min(1.0, gen / (warm * n_gen))


def evaluate(theta, k_envs, seed, difficulty=1.0, par=P):
    """Mean return per candidate over k_envs shared initial conditions."""
    pop = theta.shape[0]
    s0 = R.reset(k_envs, np.random.default_rng(seed), par, difficulty)
    s = R.State(
        np.tile(s0.r, (pop, 1)), np.tile(s0.v, (pop, 1)),
        np.tile(s0.q, (pop, 1)), np.tile(s0.w, (pop, 1)),
        np.tile(s0.mf, pop),
    )
    out = R.rollout(PL.BatchPolicy(theta, k_envs), s, par)
    return (out["reward"].reshape(pop, k_envs).mean(1),
            out["landed"].reshape(pop, k_envs).mean(1))


def train(seed=0, n_gen=400, pop=64, k_envs=24, sigma0=0.5,
          eta_mu=1.0, eta_sigma=None, sigma_min=0.01, sigma_max=2.0,
          curriculum=True, par=P, eval_every=20, n_eval=512,
          mu0=None, verbose=True, checkpoints=(), stop_after=None):
    rng = np.random.default_rng(seed)
    d = PL.n_params()
    mu = np.zeros(d) if mu0 is None else mu0.astype(float).copy()
    sigma = np.full(d, sigma0)
    if eta_sigma is None:
        eta_sigma = (3.0 + np.log(d)) / (5.0 * np.sqrt(d))

    half = pop // 2
    u = utilities(pop)
    hist = dict(gen=[], train_reward=[], train_landed=[], difficulty=[],
                sigma=[], eval_gen=[], eval_reward=[], eval_landed=[])
    best = (-1e9, mu.copy())
    t0 = time.time()
    snaps = {0: mu.copy()} if 0 in checkpoints else {}

    for gen in range(n_gen):
        diff = difficulty_at(gen, n_gen) if curriculum else 1.0
        eps = rng.standard_normal((half, d))
        eps = np.concatenate([eps, -eps], axis=0)  # mirrored sampling
        theta = mu + sigma * eps

        rew, landed = evaluate(theta, k_envs, int(rng.integers(1 << 31)), diff, par)

        order = np.argsort(-rew)
        w = np.zeros(pop)
        w[order] = u
        grad_mu = eps.T @ w
        grad_sigma = (eps**2 - 1.0).T @ w

        mu = mu + eta_mu * sigma * grad_mu
        sigma = np.clip(sigma * np.exp(0.5 * eta_sigma * grad_sigma),
                        sigma_min, sigma_max)

        if gen + 1 in checkpoints:          # policy after gen+1 updates
            snaps[gen + 1] = mu.copy()

        hist["gen"].append(gen)
        hist["train_reward"].append(float(rew.mean()))
        hist["train_landed"].append(float(landed.mean()))
        hist["difficulty"].append(diff)
        hist["sigma"].append(float(sigma.mean()))

        if (gen + 1) % eval_every == 0 or gen == n_gen - 1:
            er, el = evaluate(mu[None, :], n_eval, 99991, 1.0, par)
            hist["eval_gen"].append(gen)
            hist["eval_reward"].append(float(er[0]))
            hist["eval_landed"].append(float(el[0]))
            if er[0] > best[0]:
                best = (float(er[0]), mu.copy())
            if verbose:
                print(f"  gen {gen+1:4d}/{n_gen}  d={diff:.2f}  "
                      f"train R={rew.mean():7.1f}  holdout R={er[0]:7.1f}  "
                      f"landed={100*el[0]:5.1f}%  sig={sigma.mean():.3f}  "
                      f"[{time.time()-t0:.0f}s]", flush=True)
        if stop_after is not None and gen + 1 >= stop_after:
            break

    return dict(mu=mu, best=best[1], best_eval_reward=best[0], hist=hist, snaps=snaps)


if __name__ == "__main__":
    import sys

    n_gen = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    tag = sys.argv[3] if len(sys.argv) > 3 else "es"
    for sd in seeds:
        print(f"=== {tag} seed {sd} ===", flush=True)
        r = train(seed=sd, n_gen=n_gen)
        np.savez(f"{tag}_seed{sd}.npz", mu=r["mu"], best=r["best"],
                 **{f"h_{k}": np.array(v) for k, v in r["hist"].items()})
        print(f"  -> final landed {100*r['hist']['eval_landed'][-1]:.1f}%", flush=True)
