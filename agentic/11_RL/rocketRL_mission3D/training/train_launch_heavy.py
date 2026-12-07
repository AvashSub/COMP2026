"""Fine-tune the stable launch network for the mission rocket (800 kg tank)."""
import sys; sys.path.insert(0, '.')
import numpy as np, rocket_orbit as O, es_orbit as E
N = int(sys.argv[1]); sd = int(sys.argv[2])
par = O.OrbitParams(); par.m_fuel0 = 800.0; par.fuel0 = (770.0, 800.0)
mu0 = np.load('./cache_orbit/orbit2ft_seed1.npz')['best']
ck = tuple(range(0, N + 1, 25))
r = E.train(seed=sd, n_gen=N, warm=0.0, sigma0=0.05, mu0=mu0, par=par, checkpoints=ck)
g = sorted(r['snaps'])
np.savez(f'./runs/launch800_seed{sd}.npz', mu=r['mu'], best=r['best'],
         snap_gens=np.array(g), snaps=np.array([r['snaps'][k] for k in g]),
         **{f'h_{k}': np.array(v) for k, v in r['hist'].items()})
print('done', flush=True)
