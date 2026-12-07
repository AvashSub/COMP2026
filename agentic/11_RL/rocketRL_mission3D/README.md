# rocketRL_mission3D

Open `rocketRL_mission3D.ipynb` from this folder. It imports the simulator and task modules here,
loads the trained networks from `weights/`, the parking-orbit banks and the 100-mission results
from `cache/`, and the movies from `media/` (planet A blue, planet B grey). Running it takes about
a minute (`RERUN_MC = True` flies the 100 test missions again, about 15 minutes).

Needs: numpy, scipy, matplotlib, ipython (and ffmpeg only to re-render movies).

Training scripts (minutes to hours each on a laptop CPU) are in `training/`; copy them up one level first:
  train_launch_heavy.py 200 3                      re-fit the launch network for the 800 kg tank
  tune_guidance800.py, bc_launch.py                smooth autopilot, then imitate it (DAgger)
  train_launch_v3.py 300 7 0.05 0.25 2.0 launchv3bc weights/launch_bc.npz   RL with the spin limit
  make_bank.py                                     parking-orbit states of a launch network
  train_dep.py 800 0 depart                        departure network from scratch
  DEP_BANK=cache/bank_launchv3.npz train_dep.py ...   re-fit it on the final launch's orbits
  train_arr.py 300 0 arrive_ft weights/land_notebook1.npz   re-fit the landing network
