# Inverse design of p-n junction doping profiles from C-V curves with a VAE

## 1. Goal

Given a target capacitance-voltage (C-V) curve, propose candidate doping profiles $N(x)$ whose simulated curves match it.

## 2. Physics and assumptions

- One-sided $p^+n$ junction in silicon at $T = 300$ K
- Reverse bias $V_R \ge 0$
- Depletion approximation
- $N(x)$ is the donor concentration on the n side, with $x$ measured from the junction
- $V_{bi} = 0.8$ V, held constant (an approximation, since it depends weakly on doping)

Depletion width $W$ at a given bias:

$$V_{bi} + V_R = \frac{q}{\varepsilon_s} \int_0^W x \, N(x) \, dx$$

Junction capacitance:

$$C = \frac{\varepsilon_s A}{W}$$

Direct profiling formula:

$$N(W) = \frac{2}{q \, \varepsilon_s A^2 \, \dfrac{d(1/C^2)}{dV_R}}$$

## 3. What C-V data can and cannot tell us

- $N(x)$ is only constrained between $W(0)$ and $W(V_{R,max})$.
- The profile shallower than $W(0)$ affects the curve only through the integral $\int_0^{W(0)} x N(x)\,dx$, so its shape is not unique.
- Beyond $W(V_{R,max})$ the data say nothing.

## 4. Dataset (proposed starting values)

| Item | Choice |
|---|---|
| Profile families | uniform, linear, Gaussian implant on a background, smooth step |
| Doping range | $10^{15}$ to $10^{17}$ cm$^{-3}$ |
| Depth grid | 128 points, 0 to 3 µm |
| Bias grid | 50 points, 0 to 5 V |
| Samples | 10,000 |
| Split | 80 / 10 / 10 (train / validation / test) |
| Noise | none for training; relative Gaussian noise on $C$ for tests |

## 5. Model

- Input and output: $\log_{10} N(x)$ on the depth grid, normalized
- Small fully connected encoder and decoder
- Latent dimension: 4 to start
- Loss: reconstruction error + $\beta \cdot$ KL divergence

## 6. Inverse search

1. Draw several starting points $z$ from the prior.
2. Decode each $z$ to a profile $N(x)$.
3. Simulate its C-V curve.
4. Adjust $z$ to minimize the mismatch with the target curve.
5. Keep the distinct low-error profiles as candidates.

## 7. Validation

- [ ] A uniform profile gives a straight line in $1/C^2$ vs. $V_R$
- [ ] Forward model followed by the direct formula recovers the input $N(x)$
- [ ] VAE reconstructs held-out profiles
- [ ] Every candidate is re-simulated and its C-V error reported
- [ ] Comparison with the direct formula on noisy data

**Question to test:** does the VAE approach handle noisy C-V data better than direct differentiation, which amplifies noise?

## 8. Limitations

- No breakdown, traps, or incomplete ionization
- $V_{bi}$ held constant
- Synthetic data only
- Candidates are limited to profiles resembling the training set

## 9. How we work

- A markdown cell describes each step, followed by a short code cell.
- Every step gets a physical consistency check (`assert` plus a printed number).
- Commit with outputs cleared.

## 10. Next steps

1. Write the forward model $N(x) \rightarrow C(V_R)$.
2. Run the first two validation checks.
3. Generate the dataset.
4. Train the VAE.
5. Run the inverse search.
