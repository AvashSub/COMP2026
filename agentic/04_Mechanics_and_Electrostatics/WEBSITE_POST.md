# Website brief: 2D Coupled Harmonic Oscillators

**For Claude:** this is the source for the "2D Coupled Harmonic Oscillators" project card and post on
avashsub.github.io (currently `#project-1` in the site's `index.html`, marked *In progress*). Build the post
in the site's blog format: **Question → Method → Results**, then a short "Sanity checks" section. Use only
the numbers and figures listed here. They come from `coupled_oscillator.ipynb` in this folder, and every
number below is printed by a cell in that notebook. Copy the figures from `figures/` into the site's assets.
The site already loads MathJax, so `$...$` LaTeX works. Change the project tag from *In progress* to *Complete*.

Code link: https://github.com/AvashSub/COMP2026/blob/main/agentic/04_Mechanics_and_Electrostatics/coupled_oscillator.ipynb

---

## Card summary (1–2 sentences)

Masses on springs in a square box, scaled from 1 to 9 masses on a grid. Simulating the full nonlinear motion
shows that the grids do have distinct normal modes but are hugely degenerate (18 modes, only 3 frequencies
for 9 masses). Putting the springs under tension breaks that degeneracy.

## Question

Do 2D coupled spring systems have distinct normal modes, and how does the mode structure change as the system
grows from 1 → 2 → 4 → 9 masses?

## Method

- **Setup** (`figures/systems_at_rest.png`): masses on an evenly spaced $n_x \times n_y$ grid in a $3\times3$
  square box (1×1, 2×1, 2×2, 3×3). Springs join nearest neighbours, and the outer masses are tied to the walls.
  Every mass has 4 springs. Units: $k = m = 1$, so frequencies are in units of $\sqrt{k/m}$. At rest every
  spring is at its natural length.
- **Equations of motion:** Newton's law with Hooke springs acting along their own (moving) length,
  $m_i\ddot{\mathbf r}_i = \sum_{s\ni i} -k(L_s - L_{0,s})\hat{\mathbf u}_s + \mathbf F_i(t)$. They are
  integrated in full (nonlinear) with `scipy.integrate.solve_ivp`, method DOP853, rtol $10^{-10}$.
- **Normal modes:** the stiffness matrix $K = -\partial \mathbf F/\partial \mathbf r$ comes from finite
  differences of the simulation's own force function. Solving $K\mathbf v = \omega^2 M\mathbf v$ gives the
  modes, which are compared with the analytic result below.
- **Theory:** to first order, an unstretched spring does not resist sideways motion. So every row is an
  independent 1D chain in $x$, and every column is one in $y$:
  $\omega_p = 2\sin\big(p\pi/2(N+1)\big)$, $p = 1..N$.
- **Simulation test:** kick one corner mass slightly, integrate to $t = 600$, and Fourier-transform the motion.

## Results

1. **Distinct modes, heavy degeneracy** (`figures/mode_spectra.png`). An $N\times N$ grid has $2N^2$ modes but only $N$ distinct frequencies, each $2N$-fold degenerate:

   | system | modes | distinct frequencies (degeneracy) |
   |---|---|---|
   | 1 mass | 2 | 1.414 (×2) |
   | 2 masses | 4 | 1.000 (×1), 1.414 (×2), 1.732 (×1) |
   | 4 masses | 8 | 1.000 (×4), 1.732 (×4) |
   | 9 masses | 18 | 0.765 (×6), 1.414 (×6), 1.848 (×6) |

   The numerical eigenfrequencies match the formula to $10^{-6}$.
2. **Mode shapes** (`figures/mode_shapes_9.png`): the three distinct 9-mass modes are the 1D chain modes of a single row: all in phase, outer pair opposite, and alternating.
3. **The simulation finds the same modes** (`figures/kick_spectra.png`). Fourier peaks of the full nonlinear motion sit on the predicted lines (9 masses: peaks at 0.764, 1.413, 1.842 vs. 0.765, 1.414, 1.848; resolution 0.01). The tiny side peaks are nonlinear combination tones, about $10^{-4}$ of the main peaks.
4. **Rows really are independent.** Kick the corner of the 9-mass grid and only its row (in $x$) and its column (in $y$) move. Motion elsewhere is $9\times10^{-4}$ for a 0.02 kick, and it falls 5.5× when the kick is halved. A linear coupling would fall only 2×, so the leak is a nonlinear effect.
5. **Tension breaks the degeneracy** (`figures/degeneracy_splitting.png`, `figures/rows_energy_transfer.png`, `figures/kick_tension.gif`). Pre-stretching every spring ($L_0 = (1-s)L$) gives it a sideways stiffness $ks$, which couples the rows. For 9 masses the 3 six-fold levels split into 9 two-fold levels, following $\omega_x^2 = 4\sin^2(p\theta) + 4s\sin^2(q\theta)$ (numerics match to $10^{-10}$). The remaining pairs are exactly the $x\leftrightarrow y$ partners required by the square's symmetry. In the animation, a corner kick stays in its row with no tension and spreads through the whole grid with $s = 0.3$.

## Sanity checks (all pass, all in the notebook)

- Zero net force on every mass at rest; every mass has exactly 4 springs.
- Energy conserved to $6\times10^{-10}$ (relative) in free, nonlinear motion of the 9-mass grid.
- Work–energy theorem with a driving force: $|\Delta E - W| = 3\times10^{-11}$.
- **x ↔ y mirror symmetry** (`figures/symmetry_check.png`): push mass 0 along $x$, then along $y$, at resonance with damping $b = 0.05$ (displacements ~0.35, clearly nonlinear). For the square grids (1, 4, 9 masses), the $y$-push run equals the mirror image of the $x$-push run to $10^{-14}$. The 2-mass system is not square, and there the two responses differ by 0.37. That is the control: the check can fail.
- Stiffness matrix is symmetric and positive definite (stable, conservative).

## Takeaway (closing line)

Yes, the grids have distinct modes, but the unstretched square lattice hides most of them behind degeneracy:
its rows and columns don't talk to each other. Add tension, and the modes separate until only the pairs
protected by the square's symmetry remain.
