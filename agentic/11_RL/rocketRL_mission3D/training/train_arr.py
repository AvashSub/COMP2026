import sys; sys.path.insert(0, '.'); sys.path.insert(0, '.')
import numpy as np, arrive as A, es_gen as G
N = int(sys.argv[1]); sd = int(sys.argv[2]); tag = sys.argv[3]
init = sys.argv[4] if len(sys.argv) > 4 else None
if init:      # fine-tune the landing network on the arrival starts (no curriculum)
    kw = dict(sigma0=0.05, sigma_min=0.003, mu0=np.load(init)['best'], warm=0.0)
else:         # from scratch, with the curriculum from the old landing box to the arrival box
    kw = dict(sigma0=0.5, warm=0.5)
G.train(A, seed=sd, n_gen=N, checkpoints=tuple(range(0, N + 1, 25)), save=f'{tag}_seed{sd}.npz', **kw)
print('done', flush=True)
