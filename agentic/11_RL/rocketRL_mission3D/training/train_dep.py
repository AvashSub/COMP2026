import sys; sys.path.insert(0, '.'); sys.path.insert(0, '.')
import numpy as np, depart as D, es_gen as G
N = int(sys.argv[1]); sd = int(sys.argv[2]); tag = sys.argv[3]
init = sys.argv[4] if len(sys.argv) > 4 else None
kw = dict(sigma0=0.5, warm=0.4) if init is None else dict(sigma0=0.05, mu0=np.load(init)['best'])
import os
kw['k_envs'] = int(os.environ.get('K_ENVS', '24'))
G.train(D, seed=sd, n_gen=N, checkpoints=tuple(range(0, N + 1, 25)), save=f'{tag}_seed{sd}.npz', **kw)
print('done', flush=True)
