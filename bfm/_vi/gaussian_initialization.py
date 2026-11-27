"""Gaussian loading initialization with unit posterior mean noise variance."""

from numbers import Integral

import jax.numpy as jnp
import numpy as np

from .eta import update_eta
from .shrinkage import update_shrinkage
from .sigma2 import compute_beta, mean_inverse


def gaussian_initialization(X, K, a_sigma, b_sigma, shape_k, kneg_c2, *, seed):
    """Initialize prepared data in its inference dtype, keeping the sampled column order."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("init_seed must be a nonnegative integer")
    n, p = X.shape
    if n < 1 or p < 1:
        raise ValueError("standard_normal initialization requires nonempty X")
    alpha_n = jnp.asarray(a_sigma + n / 2, dtype=X.dtype)
    if not bool(jnp.isfinite(alpha_n) & (alpha_n > 1)):
        raise ValueError("standard_normal initialization requires a_sigma + n/2 > 1 "
                         "and finite in the inference dtype")
    b_sigma = jnp.asarray(b_sigma, dtype=X.dtype)
    if not bool(jnp.isfinite(b_sigma) & (b_sigma > 0)):
        raise ValueError("b_sigma must be positive and finite in the inference dtype")

    rng = np.random.default_rng(int(seed))
    mu = jnp.asarray(rng.standard_normal((p, K)), dtype=X.dtype)
    V = jnp.broadcast_to(jnp.eye(K, dtype=X.dtype) / n, (p, K, K))
    beta = jnp.full((p,), alpha_n - 1, dtype=X.dtype)
    c = mean_inverse(alpha_n, beta)
    W, Phi, S, elbo_eta, ok = update_eta(X, mu, V, c)
    rho, m, elbo_shrink = update_shrinkage(mu, V, shape_k, kneg_c2)

    # The seed has E[sigma_j^2] = 1. Its noise ELBO includes the residual
    # term until the first sweep replaces beta with b_sigma + R/2.
    optimum_beta = compute_beta(X, W, Phi, mu, V, b_sigma, S=S)
    noise_term = alpha_n * jnp.sum((beta - optimum_beta) / beta - jnp.log(beta))
    loading_entropy = -0.5 * p * K * jnp.log(jnp.asarray(n, dtype=X.dtype))
    elbo_var = elbo_eta + loading_entropy + elbo_shrink + noise_term
    if not bool(jnp.isfinite(elbo_var)):
        raise FloatingPointError("standard_normal initialization produced a nonfinite initial ELBO")

    return {
        "mu": mu, "V": V, "W": W, "Phi": Phi, "S": S,
        "alpha_n": alpha_n, "beta": beta, "c": c, "rho": rho, "m": m,
        "elbo_var": elbo_var, "ok": ok,
        "initialization_info": {
            "method": "standard_normal", "precision": X.dtype.name, "seed": int(seed),
            "column_order": "sampled", "loading_covariance_scale": 1 / n,
            "noise_mean": 1.0, "noise_shape": float(alpha_n),
            "noise_rate": float(beta[0]), "expected_precision": float(c[0]),
        },
    }
