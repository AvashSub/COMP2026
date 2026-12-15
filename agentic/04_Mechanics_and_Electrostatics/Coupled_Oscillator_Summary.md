# Coupled Oscillators in a Box

Goal: masses on springs in a square box, scaled 1 → 2 → 4 → 9 masses on a grid. Do they have distinct
normal modes? This is the student's own project, not the course brief in `Chaos_and_the_Butterfly_Effect.md`.
Units: $k = m = 1$, so frequencies are in units of $\sqrt{k/m}$. Portfolio write-up source: `WEBSITE_POST.md`.

## How this project is run

- The student is the architect. Propose steps; every step gets a physical check (an `assert` plus a printed number).
- The student edits the notebook in VS Code. Ask them to **save before Claude edits** the `.ipynb` and to **reload from disk afterwards**.
- Keep the notebook light: figures and animations are saved to `figures/` and not embedded. Commit only text outputs.

## Notebook `coupled_oscillator.ipynb`

| Section | What it does |
|---|---|
| 1 Model | `box`, vectorized `spring_parameters` (ends = (mass, mass or wall); `attach(box, r0, stretch)`), `masses`, and `grid(nx, ny, b, stretch)`. Checks: 4 springs per mass, zero force at rest. |
| 2 EOM | `simulate()` (DOP853, tracks work done by the drive). Checks: energy conservation, work–energy theorem. |
| 3 Modes | `normal_modes()` (finite-difference $K$ from the force function), `predicted_w()` (analytic), `distinct()`. |
| 4 Simulation | Corner kick → FFT peaks match the modes; in the 9-mass grid only the kicked row/column moves (the leak scales nonlinearly). |
| 5 Symmetry | x-push vs y-push: exact mirror images for square grids, different for 2×1 (control). |
| 6 Tension | `stretch > 0` couples the rows: 3 six-fold levels → 9 two-fold levels (9 masses). GIF + spectrum vs. stretch. |

## Earlier work (in git history, before Dec 2026)

The 2-mass frequency sweeps (x drive, x+y drive): resonances at 1 and $\sqrt3$ in x and $\sqrt2$ in y,
peak stiffening from geometric nonlinearity, and a nonlinear $y_1$ response at $\sqrt2$. See commit `c9037ea`.
