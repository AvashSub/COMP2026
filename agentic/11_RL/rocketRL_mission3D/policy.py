"""A small batched MLP policy, and the flat-parameter plumbing CEM needs."""

import numpy as np
import rocket3d as R

H_HIDDEN = 32
N_ACT = 3


def n_params(n_obs=R.N_OBS, h=H_HIDDEN, n_act=N_ACT):
    return n_obs * h + h + h * n_act + n_act


def unpack(theta, n_obs=R.N_OBS, h=H_HIDDEN, n_act=N_ACT):
    """theta: (P, D) -> weight tensors with a leading candidate axis."""
    theta = np.atleast_2d(theta)
    p = theta.shape[0]
    i = 0
    W1 = theta[:, i:i + n_obs * h].reshape(p, n_obs, h); i += n_obs * h
    b1 = theta[:, i:i + h].reshape(p, 1, h); i += h
    W2 = theta[:, i:i + h * n_act].reshape(p, h, n_act); i += h * n_act
    b2 = theta[:, i:i + n_act].reshape(p, 1, n_act); i += n_act
    return W1, b1, W2, b2


class BatchPolicy:
    """Evaluates P candidate networks on K environments each.

    __call__ takes observations of shape (P*K, n_obs) laid out candidate-major
    and returns actions of the same layout.
    """

    def __init__(self, theta, k_envs):
        self.W1, self.b1, self.W2, self.b2 = unpack(theta)
        self.p = self.W1.shape[0]
        self.k = k_envs

    def __call__(self, obs):
        x = obs.reshape(self.p, self.k, -1)
        hh = np.tanh(np.einsum("pki,pih->pkh", x, self.W1) + self.b1)
        z = np.einsum("pkh,pha->pka", hh, self.W2) + self.b2
        thr = 1.0 / (1.0 + np.exp(-z[..., 0]))
        gim = np.tanh(z[..., 1:])
        out = np.concatenate([thr[..., None], gim], axis=-1)
        return out.reshape(self.p * self.k, N_ACT)


def single_policy(theta):
    """A policy callable for one parameter vector and any number of envs."""
    W1, b1, W2, b2 = unpack(theta)

    def f(obs):
        hh = np.tanh(obs @ W1[0] + b1[0])
        z = hh @ W2[0] + b2[0]
        thr = 1.0 / (1.0 + np.exp(-z[:, 0]))
        gim = np.tanh(z[:, 1:])
        return np.concatenate([thr[:, None], gim], axis=1)

    return f
