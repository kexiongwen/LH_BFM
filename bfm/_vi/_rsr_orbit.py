"""Parameter expansion for the LH prior, applied to a post-CAVI state.

The pair/scale optimizers are adapted from BF_VI_RSR. All summaries S here
exclude the prior rate b_k. The caller checks the complete pushed-forward VI
state against the post-CAVI state before publishing the proposal.
"""
import jax.numpy as jnp
from jax import lax

from ._rsr_rotation import ColumnPrior, WorkingState, penalty, rotate, spectral_bound
from ._rsr_scale import scale, scale_certified


def diagnostics(M, T, S, shape_k, kneg_c2, *, scale_tol, n):
    """Return per-column scale certificates, the rotation gap and its validity."""
    prior = ColumnPrior(shape_k, kneg_c2)
    certified = scale_certified(T, S, prior, p=M.shape[0], n=n, tol=scale_tol)
    if M.shape[-1] == 1:
        valid = jnp.isfinite(S[0]) & (S[0] > 0)
        return certified, jnp.where(valid, jnp.zeros((), M.dtype), jnp.nan), valid

    lower, valid = spectral_bound(M, prior)
    objective = penalty(S, prior)
    gap = objective - lower
    # Loss differences indistinguishable from rounding represent zero; a
    # materially inverted bound must not be reported as an optimality gap.
    slack = 32 * jnp.finfo(M.dtype).eps * (jnp.abs(objective) + jnp.abs(lower))
    valid = valid & jnp.isfinite(gap) & (gap >= -slack)
    return certified, jnp.where(valid, jnp.maximum(gap, 0), jnp.nan), valid


def orbit(M, T, S, rho, shape_k, kneg_c2, *, rotation_tol, scale_tol,
          rotation_max_sweeps, polish_steps, scale_max_iter, n):
    """Propose G; return G, column scale certificates, gap, bound flag, pairs."""
    K = M.shape[-1]
    prior = ColumnPrior(shape_k, kneg_c2)
    work = WorkingState(jnp.eye(K, dtype=M.dtype), M, T, S, rho)
    rotate_options = dict(max_sweeps=rotation_max_sweeps, polish_steps=polish_steps,
                          tol=rotation_tol)
    scale_options = dict(n=n, tol=scale_tol, max_iter=scale_max_iter)
    work, first_pairs = rotate(work, prior, **rotate_options)
    work = scale(work, prior, **scale_options)
    work, second_pairs = rotate(work, prior, **rotate_options)
    certified = scale_certified(work.T, work.S, prior, p=M.shape[0], n=n, tol=scale_tol)
    work = lax.cond(jnp.all(certified), lambda w: w, lambda w: scale(w, prior, **scale_options), work)
    cert, gap, valid = diagnostics(work.M, work.T, work.S, shape_k, kneg_c2,
                                   scale_tol=scale_tol, n=n)
    return work.G, cert, gap, valid, first_pairs + second_pairs
