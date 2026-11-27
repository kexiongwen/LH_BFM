# BFM — Bayesian Factorization via L₁/₂ Shrinkage

**A unified, scikit-learn-style interface to Gibbs sampling, CAVI and VI-RSR for
the Bayesian factor model with an L₁/₂ shrinkage prior.**

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/powered%20by-JAX-orange)](https://github.com/jax-ml/jax)
[![License](https://img.shields.io/badge/license-GPL--2.0--only-blue)](LICENSE)

`bfm` (distribution name `bfm-lh`) implements the inference algorithms of the
paper *Bayesian factorization via L₁/₂ shrinkage* and a parameter-expanded CAVI estimator. It is a
JAX implementation with float32 defaults, optional float64 CAVI, GPU acceleration, RSP factor
alignment, ESS diagnostics, and exact posterior covariance moments.

| Estimator | Inference | Speed | Best for |
|---|---|---|---|
| `GibbsBFM` | exact Gibbs sampling (MCMC) | slower, exact | posterior uncertainty, ESS, factor scores |
| `CaviBFM` | coordinate-ascent variational inference | fast, deterministic | large problems, quick exploration, ELBO diagnostics |
| `RsrBFM` | CAVI with rotation–scale–rotation updates | data-dependent | optimizing factor orientation and scale during fitting |

All three estimators share loading/noise/covariance accessors, optional RSP factor
alignment, and support `center=True` preprocessing.

---

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Common API](#common-api)
- [Model covariance moments](#model-covariance-moments)
- [Factor alignment (RSP)](#factor-alignment-rsp)
- [Factor scores](#factor-scores)
- [Effective sample size](#effective-sample-size)
- [Parameters and conventions](#parameters-and-conventions)
- [CAVI initialization](#cavi-initialization)
- [Parameter-expanded CAVI](#parameter-expanded-cavi)
- [Examples](#examples)
- [Notes](#notes)
- [License](#license)

---

## Install

```bash
# from the repository root
pip install -e .
```

Requirements: Python ≥ 3.12, JAX/JAXlib, NumPy. For GPU, install the CUDA
build of JAX first (see the JAX installation guide), then install this package.

Optional extras:

```bash
pip install -e ".[plot]"      # matplotlib: CaviBFM.plot_elbo
pip install -e ".[ess]"       # ArviZ 1.x: ESS diagnostics
pip install -e ".[rsp]"       # optax: RSP assignment backend for K > 7
pip install -e ".[examples]"  # notebook dependencies, including SciPy
```

The `"scipy"` RSP assignment backend needs `scipy`, which is not in the `rsp`
extra; install it separately if you use that backend.

## Quick start

```python
import numpy as np
from bfm import GibbsBFM, CaviBFM

X = ...  # (n, p) data; column-centered by default

# Exact MCMC
gs = GibbsBFM(K=10, seed=2025).fit(X)
gs.B_samples_        # (S, p, K) kept draws
gs.B_hat_            # posterior-mean loadings
gs.Sigma_            # plug-in covariance: B_hat_ B_hat_^T + diag(sigma2_hat_)
gs.n_factors()       # number of active factors
gs.ess_summary()     # per-entry ESS (requires arviz)

# Fast variational approximation (deterministic)
vi = CaviBFM(K=10, max_iter=1000, tol=1e-1).fit(X)
vi.B_hat_
vi.Sigma_
vi.elbo_             # absolute ELBO history, length n_iter_ + 1
vi.converged_, vi.stop_reason_, vi.n_iter_
vi.plot_elbo(show=True)  # requires matplotlib
```

The estimators follow scikit-learn conventions (`fit` returns
`self`) and accept `center=True` by default. The center means are computed
and subtracted in float64, then the centered matrix is cast to the inference
precision: float32 by default, or float64 for CAVI's explicit opt-in.

## Common API

After fitting, the three estimators expose the following summaries.

| Attribute / method | Meaning |
|---|---|
| `B_hat_` | loading point estimate: posterior mean for `GibbsBFM`, variational mean for `CaviBFM` and `RsrBFM` |
| `sigma2_hat_` | noise-variance point estimate |
| `Sigma_` | `B_hat_ @ B_hat_.T + diag(sigma2_hat_)` |
| `n_factors(level=0.95, ...)` | number of active factor columns from marginal credible intervals; both VI estimators also support `method="linf"` (see below) |
| `active_entries(...)` | entrywise active mask behind `n_factors()` |
| `x_offset_` | column means removed when `center=True`, stored as float64 |
| `raw_output_` | the underlying driver's full return value |
| `align_factors(...)` | RSP post-processing (see below) |

`GibbsBFM` additionally provides `B_samples_`, `sigma2_samples_`, `ess()`,
`ess_summary()`, `sample_factors()`, and Monte Carlo covariance moments.
`CaviBFM` and `RsrBFM` additionally provide the ELBO history, convergence diagnostics, and
exact mean-field covariance moments.

### CAVI factor selection by column magnitude

`CaviBFM` also supports an infinity-norm criterion on the variational
loading mean.  Column `k` is active exactly when
`max(abs(mu_[:, k])) > threshold`; equality is inactive.

```python
vi.n_factors()                              # existing credible-interval rule
vi.n_factors(method="linf")                 # threshold=1e-1
vi.n_factors(method="linf", threshold=0.05)  # configurable cutoff
vi.active_entries(method="linf")            # matching entrywise activity mask
```

The magnitude cutoff must be finite and nonnegative and is compared in
the loading means' precision.  It depends on the data scale and does not
use posterior uncertainty.  `level` and `interval` apply only to the
default `method="credible"`.  After alignment, `use_aligned=True` selects
`mu_aligned_`; rotation can change the count.  The `linf` method is
available on both VI estimators.

### Importing driver submodules

`bfm._gs` and `bfm._vi` intentionally re-export same-named driver functions.
The names `bfm._gs.GS_LH`, `bfm._vi.elbo`, and `bfm._vi.spectral_initialization`
refer to the exported functions. Use `importlib` to access their modules.

```python
import importlib

gs_lh = importlib.import_module("bfm._gs.GS_LH")   # module
from bfm._gs.GS_LH import _accept_chi2             # module-level symbol
from bfm._vi.elbo import elbo_const

from bfm._gs import GS_LH                          # supported: function
from bfm._vi import elbo                           # supported: function
```

`bfm._rsp` has no such name collisions.

## Model covariance moments

`Sigma = B B^T + Omega` is the model covariance. All three estimators expose
posterior summaries of it.

### Variational (mean-field) moments — `CaviBFM` and `RsrBFM`

Exact moments of `Sigma` under the mean-field variational posterior, in
float64. Mean-field usually underestimates posterior variance.

```python
vi = CaviBFM(K=10).fit(X)
vi.Sigma_mean_    # E_q[Sigma] = Sigma_ + diag(tr V_1, ..., tr V_p)
vi.Sigma_var_     # entrywise Var_q(Sigma_ij), computed lazily
vi.Sigma_sd_
vi.cov_Sigma([((i, j), (k, l)), ...])   # selected entry-pair covariances
```

`Sigma_var_`/`cov_Sigma` require `alpha_n = a_sigma + n/2 > 2`. The `p^2`-entry
variance matrix is capped at `2e7` entries by default (`p <= 4472`); use
`cov_Sigma` on selected pairs for larger `p`.

### Monte Carlo moments — `GibbsBFM`

Consistent estimates from the retained draws (`ddof=0`), computed lazily:

```python
gs = GibbsBFM(K=10).fit(X)
gs.Sigma_mean_      # posterior mean; alias of Sigma_mc_
gs.Sigma_var_       # entrywise posterior variance
gs.Sigma_sd_
gs.Sigma_diag_var_  # cheap diagonal variances, always uses all draws
gs.cov_Sigma([...])
gs.Sigma_draws_used_
```

The full `p x p` scan costs `O(S p^2 K)`. Above the compute budget,
`Sigma_var_` uses a deterministic equidistant subsample and warns;
`Sigma_draws_used_` records the count. Call `posterior_sigma_var(max_draws=None)`
to force all draws. Draws are autocorrelated, so use `ess()` to assess the Monte
Carlo error.

## Factor alignment (RSP)

The likelihood and reconstruction are invariant to matching orthogonal
transformations of loadings and scores, but the shrinkage prior is not.
Rotation-Sign-Permutation (RSP) post-processing picks an orientation for
display and comparison; it does not make the posterior invariant.

```python
gs = GibbsBFM(K=10, seed=2025).fit(X)
gs.align_factors()          # varimax + sign/permutation alignment

gs.B_hat_                   # aligned posterior mean
gs.B_aligned_               # (S, p, K) aligned draws; B_samples_ stays raw
gs.rsp_result_              # losses, signs, permutations, transforms, diagnostics
```

Key semantics:

- `B_hat_` becomes the aligned mean; raw draws and `ess()` are unchanged.
- `Sigma_` changes under alignment; `Sigma_mc_` (per-draw-invariant Monte Carlo
  covariance mean) does not.
- `n_factors(use_aligned=True)` uses aligned draws; the credible rule is
  invariant to signs/permutations but not to the varimax rotation.
- `status_code 4` raises `FloatingPointError` with **no estimator state change**
  (the failed result is attached as `exc.rsp_result`); `status_code 3` warns
  but accepts the finite result.
- With the default `assignment_backend="auto"`, `K > 7` needs `optax`
  (`pip install -e ".[rsp]"`).
- With the default `rotate=True`, an explicit `reference=` must already be in
  the **varimax-rotated** coordinate system. Pass `rotate=False` for a
  reference in the original loading coordinates.
- `precision="float64"` enables JAX's process-wide `jax_enable_x64` flag and
  does not restore it; use it in a dedicated process if that is undesirable.

`CaviBFM.align_factors()` applies RSP to the variational loading mean as a
singleton input and exposes transformed moments separately
(`mu_aligned_`, `W_aligned_`, `V_aligned_`, `Phi_aligned_`); the original VI
parameters and ELBO stay unchanged.

## Factor scores

`GibbsBFM` samples factor scores on demand (not stored on the estimator):

```python
raw = gs.sample_factors(X, seed=2025)
eta = raw["eta_sample"]                         # (S, K, n)

gs.align_factors()
aligned = gs.sample_factors(X, return_eta=False,
                            return_eta_aligned=True, seed=2025)
eta_aligned = aligned["eta_sample_aligned"]     # (S, K, n)
```

For each retained draw, scores are sampled conditional on that draw's
loadings/noise and the supplied observations. The training `x_offset_` is
subtracted. Aligned scores use each draw's RSP transform, so the reconstructed
common component matches up to numerical precision. `batch_size` bounds
intermediate memory; each output occupies `(S, K, n)` host entries.

## Effective sample size

`GibbsBFM` provides optional ArviZ-based ESS diagnostics:

```python
gs.ess()                                   # per-entry bulk ESS
gs.ess(method="tail", prob=0.9)            # tail ESS
gs.ess_summary()                           # compact min/median/mean/max
```

Multi-chain arrays `(C, S, p, K)` / `(C, S, p)` are accepted. For `p == 1`,
sigma2 `(C, S)` is interpreted using B's layout; pass `(C, S, p)` explicitly
to be unambiguous. Constant entries are forwarded from ArviZ as
`ESS = total draws`; treat them as degenerate, not as evidence of good mixing.

## Parameters and conventions

High-level estimators map one-to-one onto the underlying drivers:

- `GibbsBFM(...)` → `bfm._gs.GS_LH(X, K, ...)`
- `CaviBFM(...)` → `bfm._vi.CAVI(X, K, ...)`

Two deliberate wrapper-level differences:

1. **Centering is done once** in the shared base class. The driver receives the
   already-centered matrix (`GS_LH` never centers; `CAVI` is called with
   `center=False`).
2. **Point estimates are unified**: `sigma2_hat_` is the posterior mean for
   `GibbsBFM` and the inverse-gamma posterior mean for `CaviBFM`.

Notable defaults:

- All three estimators use `a=4.0`, `c1=2.5`, and `c2=1.0`. Gibbs runs
  5,000 sweeps, discards the first 2,500, and retains every subsequent
  sweep (`n_iter=5000`, `burn_in=2500`, `thin=1`).
- `CaviBFM` stops when the absolute change in the variable part of the ELBO
  falls below `tol=1e-1` or it reaches `max_iter=1000` by default.
  Set `max_iter=None` to run until the tolerance is reached. An ELBO
  decrease larger than `drop_budget=0.5` raises `FloatingPointError`.
- `GibbsBFM` and `GS_LH` use `init_method="spectral_varimax"` for every
  chain. They initialize loadings with a varimax rotation of the retained
  spectral factors and use a residual noise variance for each variable.
  `init_seed` (default 2026) controls extra loading columns when `K` exceeds
  the numerical rank of the data. `seed` controls the Gibbs sweeps.
- Hyperparameters violating the paper's conditions (`a >= 4` and
  `4(c1 + c2) > 1`) trigger one `UserWarning` but still run.
- `thin` follows the `GS_LH` convention: it keeps the **last** sweep of
  each block. The first retained sweep after burn-in is `burn_in + thin`, and
  the number of kept draws is `(n_iter - burn_in) // thin`.
- Inference defaults to float32. CAVI and RSP support explicit
  `precision="float64"`; these opt-ins enable JAX's process-wide x64 flag.
  Gibbs remains float32, and an explicitly/default-selected float32 CAVI run
  stays float32 even if that flag is already enabled.
- On a GPU backend, GS may use a chi-square Gamma approximation when the shape
  rounding is negligible and the estimated normal-draw cost is below
  `chi2_max_normals` (default `8e6`). `GibbsBFM.gamma_mode_` and
  `GibbsBFM.chi2_normals_` report the choice; lower `chi2_max_normals` forces
  exact Gamma. `chi2_chunk_elems` bounds the sampling chunk memory.
- `graph=True` uses XLA command buffers on GPU and warns/falls back elsewhere.

## CAVI initialization

Each fit uses one initialization. `CaviBFM` and `CAVI` default to
`init_method="spectral"`, which uses the SVD loadings directly. Set
`init_method="spectral_varimax"` to rotate the spectral loadings before
starting CAVI. `RsrBFM` defaults to `init_method="standard_normal"`. Both
estimators accept either choice. The Gaussian start draws independent
standard normal loading means in their sampled order with a local NumPy
generator seeded by `init_seed`. Each loading-row covariance starts at
`I / n`. The initial noise variance has mean one, with inverse-gamma shape
`alpha = a_sigma + n/2` and rate `alpha - 1`, requiring `alpha > 1`. The
initial score update uses precision `alpha / (alpha - 1)`. The iteration-zero
ELBO includes the expected residual term at this rate. Pass options following
`max_iter` by keyword.

```python
from bfm import CaviBFM, RsrBFM

spectral = CaviBFM(K=50, init_seed=2026).fit(X)  # spectral, float32 by default
rotated = CaviBFM(K=50, init_method="spectral_varimax", init_seed=2026).fit(X)
gaussian = RsrBFM(K=50, init_seed=2026).fit(X)  # standard normal by default

# Double precision from prepared data through initialization and every sweep.
spectral64 = CaviBFM(K=50, init_method="spectral", init_seed=2026,
                     precision="float64").fit(X)
```

To choose between the two spectral starts by ELBO, run both fits with the
same data and settings and take the fit with the larger final `elbo_[-1]`.
Both spectral initializers use the preprocessed data and follow these steps.

1. Compute a thin SVD and initialize `r = min(K, numerical_rank(X))` loading
   columns as right singular vectors times their singular values divided by
   `sqrt(n)`. The rank tolerance is
   `max(n, p) * eps_selected_precision * largest_singular_value`.
2. Set each noise seed to the larger of its unexplained second moment and 5%
   of its observed second moment. Initialize each loading-row covariance to
   `noise_seed[j] / n * I_K`.
3. With `spectral_varimax`, apply orthogonal varimax to the first `r` loading
   columns in the selected inference precision. The criterion uses the raw
   loadings without row normalization. The rotation uses the SVD polar factor
   and is the identity for `r = 1`.
4. When there are `m = K - r` extra columns, draw them with the local fixed-seed
   NumPy generator, with entry variance
   `noise_seed[j] * min(1/n, 0.01/m)`. This bounds expected added row energy by
   1% of that row's noise seed. No perturbation is added to the spectral columns.
5. Sort all `K` columns by decreasing `sum_j (mu[j,k]**2 + V[j,k,k])**0.25`.
6. Generate factor-score moments using the seed noise precision, then refresh
   the auxiliary factors and the noise factors before computing the initial ELBO.

The seed statistics and SVD are computed on the host in float64 from the same
prepared data used for inference. Returned recurrence arrays, prior weights,
ELBO evaluation and CAVI sweeps use the selected precision. Float64 input is
never passed through a float32 intermediate when `precision="float64"`.
This opt-in enables JAX's process-wide x64 flag and leaves it enabled; the
default float32 path does not change the flag. `precision_` and `dtype_` record
the fitted precision. This controls arithmetic accuracy; the stopping rule
remains the absolute change in the ELBO variable part.
The spectral initializers report constant columns by index so the caller can handle them
explicitly. If all nonzero spectral directions are retained, the initial noise
seeds equal the specified 5% floors. These constants are reproducible initial
choices, not statistically optimal noise estimates.

Both spectral methods choose their rank and covariance scale from the data.
Pass `initial_state` to start from supplied variational parameters. The fitted
attributes `initialization_method_`,
`initialization_info_`, and `initialization_sec_` record the actual choice,
spectral diagnostics where applicable, and setup time. For `spectral_varimax`,
`initialization_info_["varimax_n_iter"]` gives the number of rotation iterations.
Compilation and iteration times are available as `compile_sec_` and `runtime_sec_`.

CAVI updates scores, loadings, auxiliary factors, then noise. The final two updates make the
simplified ELBO valid at every completed sweep.

## Parameter-expanded CAVI

`RsrBFM` fits the same LH prior as `CaviBFM` and defaults to
`init_method="standard_normal"`. The following fits start from the same
Gaussian moments. Use `init_method="spectral_varimax"` for a paired
comparison from rotated spectral loadings.

```python
from bfm import CaviBFM, RsrBFM

options = dict(K=50, init_method="standard_normal", init_seed=2026)
vi = CaviBFM(**options).fit(X)
rsr = RsrBFM(**options).fit(X)
print(vi.elbo_[-1], rsr.elbo_[-1], rsr.rsr_diagnostics_["accepted"].sum())
```

After each coordinate sweep, RSR rotates the Gaussian loading and score
moments, optimizes the positive column scales, rotates again and checks the
scales once more. Each destination column retains its own prior weight
`2*p + a + k**c1` and rate `k**(-c2)`. The driver checks the actual ELBO gain
using the stored means, variances and refreshed rates. If a proposal fails
the numerical or ascent checks, the fit continues from the completed CAVI
sweep. Optional `align_factors()` acts on summaries after fitting.

With loading second moments $M_j=V_j+\mu_j\mu_j^\top$ and score second
moment $T=W^\top W+n\Phi$, the rotation and scaling steps search for an
increase in the following objective. Its change from $G=I$ equals the
profiled ELBO gain in exact arithmetic.

$$
J(G)=(p-n)\log|\det G|
 -\tfrac12\operatorname{tr}(G^{-1}TG^{-\top})
 -\sum_{k=1}^K (2p+a+k^{c_1})\log\!\left[
 k^{-c_2}+\sum_{j=1}^p(g_k^\top M_jg_k)^{1/4}\right],
$$

where $g_k$ is column $k$ of $G$. The score and loading transformations
preserve the mean reconstruction and the expected squared residuals.

The outer tolerance is the absolute change in ELBO per sweep. RSR evaluates
gains term by term in the inference precision and accumulates the reported
history in host float64. `rotation_tol` and `scale_tol` default to
`1e-3` and `1e-4` in float32, or `1e-8` and `1e-6` in float64.
`rotation_max_sweeps=5`, `polish_steps=3` and `scale_max_iter=50` control
the inner budgets. `rsr_diagnostics_` records the coordinate gain, accepted
expansion gain, acceptance flag, number of accepted pair moves in the proposal,
per-column scale checks and a spectral gap at the retained state. A false
`bound_valid` and a NaN gap indicate an unresolved rotational bound.

Run `python -m examples.rsr_comparison` from the project root for the two
paired simulation designs. Each design uses the same data and initial state
for the two methods under each initialization. The [comparison results](examples/results/rsr_comparison/)
include timings, estimated ELBOs, independent float64 evaluations at the fitted
states, factor counts and covariance recovery metrics. The script resumes from
completed fit records. For a fresh measurement, pass `--output` with a new
directory.

## Examples

Install all Python dependencies used by the notebooks, including SciPy:

```bash
pip install -e ".[examples]"
```

The notebooks in [`examples/`](examples/) run `GibbsBFM` and `CaviBFM` on the same
synthetic data and cover factor-dimension selection, noise/covariance recovery,
CAVI ELBO trajectories, ESS diagnostics, and RSP alignment:

- [`demo1.ipynb`](examples/demo1.ipynb) — block loadings, homoscedastic noise (`n=100, p=1956, r=5`)
- [`demo2.ipynb`](examples/demo2.ipynb) — sparse random loadings, heteroscedastic noise (`n=100, p=1000, r=5`)

Both notebooks start with a CPU/GPU selection cell (`MODE = "cpu"` by default).
To use an NVIDIA GPU, set `MODE = "gpu"` in a CUDA-enabled Linux/WSL2 Jupyter
kernel, then restart the kernel and run all cells. Saved outputs reflect the
last execution; rerun the notebooks to reproduce results.

Both notebooks explicitly select `init_method="spectral_varimax"` for Gibbs
and CAVI and use float32. Demo 1 uses `c1=2.5` and runs 20,000 Gibbs sweeps,
discards 10,000 and keeps every tenth sweep thereafter. Demo 2 uses `c1=2.3`
and keeps all 2,500 sweeps after its 2,500-sweep burn-in. Both Gibbs chains
use seed 2026. CAVI uses `max_iter=None` and an absolute ELBO change
tolerance of 0.1.

For all four Gibbs settings below, the 95% credible intervals selected the
first five factors before and after alignment in both datasets. The table
gives the relative Frobenius error of the Gibbs posterior mean covariance.

| Gibbs `c1` | Sweeps | Retained | Demo 1 | Demo 2 |
|---|---:|---:|---:|---:|
| 2.0 | 2,000 | 1,000 | [0.304012](validation/2026-11-18-gs-spectral-varimax/demo1.json) | [0.250456](validation/2026-11-18-gs-spectral-varimax/demo2.json) |
| 2.3 | 2,000 | 1,000 | [0.316230](validation/2026-11-18-gs-c1-2p3/demo1.json) | [0.255169](validation/2026-11-18-gs-c1-2p3/demo2.json) |
| 2.3 | 5,000 | 2,500 | [0.279173](validation/2026-11-18-gs-c1-2p3-5000/demo1.json) | [0.275338](validation/2026-11-18-gs-c1-2p3-5000/demo2.json) |
| 2.5 | 2,000 | 1,000 | [0.327728](validation/2026-11-18-gs-c1-2p5/demo1.json) | [0.262332](validation/2026-11-18-gs-c1-2p5/demo2.json) |

The full `B.npy` and `sigma2.npy` arrays for the 5,000-sweep run are archived
locally. Their first axis indexes sweeps 2,501 through 5,000 in order.

In the earlier Gibbs runs at `c1=2.0`, the 95% credible intervals selected
five factors in both examples before and after alignment. Switching from
the former principal-factor initialization to spectral-varimax changed the relative
Frobenius error of the posterior mean covariance from 0.304390 to 0.304012
in [demo 1](validation/2026-11-18-gs-spectral-varimax/demo1.json) and from
0.259528 to 0.250456 in [demo 2](validation/2026-11-18-gs-spectral-varimax/demo2.json).

With the 100-sweep limit, CAVI retained 13 factors in
[demo 1](validation/2026-11-18-cavi-c1-2p3-varimax-max100/demo1.json) and 8 in
[demo 2](validation/2026-11-18-cavi-c1-2p3-varimax-max100/demo2.json).
Both selection rules agreed before and after alignment. The final ELBO
increases were 545.5 and 124.875, respectively, above the tolerance of 0.1.

With `max_iter=None`, CAVI reached the tolerance at sweep 561 in
[demo 1](validation/2026-11-18-cavi-c1-2p3-varimax-uncapped/demo1.json)
and sweep 470 in [demo 2](validation/2026-11-18-cavi-c1-2p3-varimax-uncapped/demo2.json).
The two selection rules retained 11 and 7 factors, respectively, with 5
true factors in each dataset. The earlier fits with an upper limit of
1,000 sweeps stopped at the same iterations in
[demo 1](validation/2026-11-18-cavi-c1-2p3-varimax/demo1.json) and
[demo 2](validation/2026-11-18-cavi-c1-2p3-varimax/demo2.json).

With ordinary spectral initialization at `c1=2.5`, both CAVI selection rules
retained 9 factors in [demo 1](validation/2026-11-18-cavi-c1-2p5/demo1.json)
and 7 in [demo 2](validation/2026-11-18-cavi-c1-2p5/demo2.json). At `c1=2.3`,
the ordinary spectral fits retained 11 factors in [demo 1](validation/2026-11-18-cavi-c1-2p3/demo1.json)
and 7 in [demo 2](validation/2026-11-18-cavi-c1-2p3/demo2.json).
The [preceding run summary](validation/2026-11-18-spectral-demos/run1/run_summary.json)
records the earlier spectral fits.

Historical results remain available separately: the
[initialization comparison](validation/2026-11-17-cavi-initialization/run2/run_summary.json)
compares PPCA with spectral initialization, and the
[float64 rerun](validation/2026-11-18-cavi-float64/run1/run_summary.json) compares the spectral
fits across precision. The executed notebooks and fitted states are archived locally.

## Notes

<details>
<summary><strong>Precision and memory notes</strong></summary>

- Inference defaults to float32, with optional float64 CAVI. Preprocessing
  centers in float64 on the host, then casts to the selected inference dtype.
- `CaviBFM` posterior covariance moments are computed and returned in float64.
- `precision="float64"` in RSP is opt-in and changes the process-wide JAX x64
  flag without restoring it.
- RSP varimax matrix products are pinned to JAX's `highest` matmul precision,
  so float32 RSP results are not limited by backend defaults such as TF32.
- Large `p` covariance matrices are guarded by entry limits; use the selected
  pair APIs when `p` is large.

</details>

## License

`bfm-lh` is distributed under the **GNU General Public License v2.0 only**
(`GPL-2.0-only`). The full text is in the repository-root [`LICENSE`](LICENSE)
file, and the package metadata declares `license = "GPL-2.0-only"` with
`license-files = ["LICENSE"]`.
