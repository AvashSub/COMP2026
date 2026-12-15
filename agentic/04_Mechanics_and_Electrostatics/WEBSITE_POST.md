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
for 9 masses). Tension, a magnetic field and electric repulsion then break that degeneracy step by step, 3 → 9 → 12 → 18
frequencies, with the magnetic step reproducing the classical Zeeman effect.

## Question

Do 2D coupled spring systems have distinct normal modes, and how does the mode structure change as the system
grows from 1 → 2 → 4 → 9 masses?

Follow-up: what changes when the masses carry electric charge and sit in a magnetic field, or are hit by light?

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

- **Charges** (second half of the project): every mass gets $q = \pm1$, with a magnetic force
  $q\,\mathbf v\times B\hat{\mathbf z}$ and a Coulomb force of strength $g$ between every pair. The springs are stretched
  ($s = 0.3$). With $|q| = m = 1$ the cyclotron frequency is $\omega_c = qB/m = B$, and the field points out of the page.
  In every figure and animation, orange **+** is a positive charge and blue **−** is a negative one.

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

### The classical Zeeman effect

Lead this part with `figures/zeeman_one_mass.gif`, then `figures/zeeman_systems.gif`.

6. **One charge: a line splits in two** (`figures/zeeman_one_mass.gif`). The field turns the mass's two equal modes into
   two circular ones: a slow counter-clockwise circle ($\omega_- = 1.516$) and a fast clockwise circle ($\omega_+ = 1.716$),
   $\omega_\pm = \sqrt{\omega_0^2 + \omega_c^2/4} \pm \omega_c/2$. The gap is exactly $\omega_c = qB/m$ (here 0.2), the normal
   Zeeman splitting. A straight swing is the sum of the two, so its direction slowly turns at $\omega_c/2$, like a Foucault pendulum.
7. **All four systems** (`figures/zeeman_systems.gif`, `figures/zeeman_splitting.png`, `figures/zeeman_lines.gif`).
   In the square grids every mass turns together. The 2-mass system is not square and has no degenerate pair to split,
   so it only wobbles (its sideways swing reaches 51% of the starting swing, against 99–100% for the squares).

   | system | modes | distinct: tension only | + magnetic field ($\omega_c=0.2$) | + Coulomb too ($g=0.1$) |
   |---|---|---|---|---|
   | 1 mass | 2 | 1 | 2 | 2 |
   | 2 masses | 4 | 4 | 4 | 4 |
   | 4 masses | 8 | 4 | 6 | 8 |
   | 9 masses | 18 | 9 | 12 | 18 |

8. **The field splits only some pairs.** It couples the $x$ and $y$ motion of the same mass, so only patterns that look the
   same in $x$ and $y$ ($p = q$) split: an $N\times N$ grid goes from $N^2$ to $N^2+N$ frequencies. Coulomb repulsion mixes
   different patterns and splits the rest (`figures/zeeman_coulomb.png`). Some of those last gaps are very small (down to 0.0003).
9. **The simulation agrees** (`figures/zeeman_spectra.png`): for all four systems, with the field off and on, the number of
   Fourier peaks equals the number of predicted frequencies, and every peak matches to within 0.0012 (resolution 0.0025).

### A toy salt crystal

10. **Why salt absorbs one band of infrared light** (`figures/salt_absorption.png`, `figures/salt_light.gif`). Light pushes
    + and − charges in opposite directions. With alternating charges, 92% of the absorption goes to a single mode at
    $\omega = 1.877$, where neighbours move oppositely. With 9 like charges, 97% goes to the mode at $\omega = 0.829$, where all
    masses move together. 8 of the 13 distinct frequencies absorb nothing at all.

**Limits to state in the post:** this is a 2D classical toy. It gives only the two outer Zeeman lines (the view along the
field), not the unshifted middle line, and not the anomalous Zeeman effect, which needs electron spin. Real salt is 3D and
its two ions have different masses.

## Sanity checks (all pass, all in the notebook)

- Zero net force on every mass at rest; every mass has exactly 4 springs.
- Energy conserved to $6\times10^{-10}$ (relative) in free, nonlinear motion of the 9-mass grid.
- Work–energy theorem with a driving force: $|\Delta E - W| = 3\times10^{-11}$.
- **x ↔ y mirror symmetry** (`figures/symmetry_check.png`): push mass 0 along $x$, then along $y$, at resonance with damping $b = 0.05$ (displacements ~0.35, clearly nonlinear). For the square grids (1, 4, 9 masses), the $y$-push run equals the mirror image of the $x$-push run to $10^{-14}$. The 2-mass system is not square, and there the two responses differ by 0.37. That is the control: the check can fail.
- **With charges and a magnetic field:** energy conserved to $10^{-11}$ (a magnetic force does no work).
- **The mirror test now fails, as it should:** with the field on, the mirrored run differs by 0.16. Flip the field as well
  and it agrees again to $5\times10^{-14}$.
- Zeeman frequencies match the formula to $10^{-10}$, and the turning swing matches Larmor rotation to 0.3% of its amplitude.
- Salt absorption: simulated peak heights match the predicted shares to 0.0003.
- Stiffness matrix is symmetric and positive definite (stable, conservative).

## Takeaway (closing line)

Yes, the grids have distinct modes, but the unstretched square lattice hides most of them behind degeneracy:
its rows and columns don't talk to each other. Each ingredient removes some of it: tension, then a magnetic field
(the classical Zeeman effect), then electric repulsion, until all 18 modes of the 9-mass grid have their own frequency.
