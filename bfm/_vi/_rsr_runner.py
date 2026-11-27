"""Parameter-expanded sweeps for the LH prior, in the estimator's precision."""
from dataclasses import dataclass
from functools import lru_cache, partial
from numbers import Integral, Real
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._linalg import cholesky_checked
from ._runner import GRAPH_COMPILER_OPTIONS, sweep
from ._state import ERR_ELBO_DROP, ERR_NONE, ERR_NONFINITE
from ._rsr_orbit import diagnostics, orbit
from .eta import second_moment
from .shrinkage import update_shrinkage
from .sigma2 import compute_beta


@dataclass(frozen=True)
class RsrOptions:
    rotation_tol: float
    scale_tol: float
    rotation_max_sweeps: int
    polish_steps: int
    scale_max_iter: int

    @classmethod
    def resolve(cls, dtype, rotation_tol, scale_tol, rotation_max_sweeps,
                polish_steps, scale_max_iter):
        single = np.dtype(dtype) == np.dtype("float32")
        if rotation_tol is None:
            rotation_tol = 1e-3 if single else 1e-8
        if scale_tol is None:
            scale_tol = 1e-4 if single else 1e-6
        for name, value in (("rotation_tol", rotation_tol), ("scale_tol", scale_tol)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or value < np.finfo(dtype).smallest_subnormal
                    or value > np.finfo(dtype).max):
                raise ValueError(f"{name} must be positive and finite")
        for name, value, minimum in (("rotation_max_sweeps", rotation_max_sweeps, 1),
                                     ("polish_steps", polish_steps, 0),
                                     ("scale_max_iter", scale_max_iter, 1)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                    or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        return cls(float(rotation_tol), float(scale_tol), int(rotation_max_sweeps),
                   int(polish_steps), int(scale_max_iter))


class SweepRecord(NamedTuple):
    cavi_gain: jax.Array
    rsr_gain: jax.Array
    accepted: jax.Array
    scale_certified: jax.Array
    rotation_gap: jax.Array
    bound_valid: jax.Array
    accepted_pairs: jax.Array


def record_buffer(size, K, dtype):
    def zeros(element_type, *shape):
        return jnp.zeros((size, *shape), dtype=element_type)
    return SweepRecord(zeros(dtype), zeros(dtype), zeros(bool), zeros(bool, K),
                       zeros(dtype), zeros(bool), zeros(jnp.int32))


def _moments(state):
    M = state.V + state.mu[:, :, None] * state.mu[:, None, :]
    T = second_moment(state.W, state.Phi)
    # Compute the pure fourth-root sum directly. Subtracting b_k from the
    # cached m_k loses precision in heavily shrunk columns.
    S = jnp.sqrt(jnp.sqrt(jnp.diagonal(M, axis1=-2, axis2=-1))).sum(axis=0)
    return M, T, S


def _pushforward(state, G, inp):
    # Solves apply the inverse coordinate map to scores, including Phi.
    mu = state.mu @ G
    V = G.T @ state.V @ G
    V = (V + V.swapaxes(-1, -2)) * 0.5
    W = jnp.linalg.solve(G, state.W.T).T
    left = jnp.linalg.solve(G, state.Phi)
    Phi = jnp.linalg.solve(G, left.T)
    Phi = (Phi + Phi.T) * 0.5
    rho, m, _ = update_shrinkage(mu, V, inp.shape_k, inp.kneg_c2)
    beta = compute_beta(inp.X, W, Phi, mu, V, inp.b_sigma)
    return state._replace(mu=mu, V=V, W=W, Phi=Phi, m=m, rho=rho, beta=beta)


def _chol_diagonals(state):
    V_chol, V_ok = cholesky_checked(state.V)
    phi_chol, phi_ok = cholesky_checked(state.Phi)
    return jnp.diagonal(V_chol, axis1=-2, axis2=-1), jnp.diag(phi_chol), V_ok & phi_ok


def _log_ratio(new, old):
    relative = (new - old) / old
    return jnp.where(jnp.abs(relative) < 0.5, jnp.log1p(relative), jnp.log(new) - jnp.log(old))


def _gain(previous, current, old_chol, new_chol, inp):
    """ELBO difference for profiled noise and shrinkage, using local log ratios."""
    n = inp.X.shape[0]
    loading_entropy = _log_ratio(new_chol[0], old_chol[0]).sum()
    score_entropy = n * _log_ratio(new_chol[1], old_chol[1]).sum()
    score_energy = ((current.W - previous.W) * (current.W + previous.W)).sum()
    score_energy += n * jnp.trace(current.Phi - previous.Phi)
    noise = -inp.alpha_n * _log_ratio(current.beta, previous.beta).sum()
    shrinkage = -(inp.shape_k * _log_ratio(current.m, previous.m)).sum()
    return loading_entropy + score_entropy - 0.5 * score_energy + noise + shrinkage


def _finite(state):
    return (jnp.isfinite(state.mu).all() & jnp.isfinite(state.W).all()
            & jnp.isfinite(state.V).all() & jnp.isfinite(state.Phi).all()
            & jnp.isfinite(state.beta).all() & (state.beta > 0).all()
            & jnp.isfinite(state.rho).all() & (state.rho > 0).all()
            & jnp.isfinite(state.m).all() & (state.m > 0).all())


def _noise_adjustment(state, inp):
    """General noise ELBO minus its profiled formula at the stored rate."""
    optimal_beta = compute_beta(inp.X, state.W, state.Phi, state.mu, state.V, inp.b_sigma)
    return inp.alpha_n * ((state.beta - optimal_beta) / state.beta).sum()


def rsr_sweep(carry, inp, *, options):
    # Reuse all four coordinate updates and numerical checks. This runner
    # evaluates the ELBO drop via differences of *stored* state moments.
    post = sweep(carry, inp._replace(drop_budget=jnp.full_like(inp.drop_budget, jnp.inf)))
    old_chol = _chol_diagonals(carry)
    post_chol = _chol_diagonals(post)
    cavi_gain = _gain(carry, post, old_chol, post_chol, inp)
    # The Gaussian initialization has unit noise means even when its rates
    # differ from b_sigma + R/2. Remove the initial noise mismatch when
    # subtracting the previous state's ELBO. This term vanishes after refresh.
    post_adjustment = _noise_adjustment(post, inp)
    cavi_gain += post_adjustment - _noise_adjustment(carry, inp)
    valid = (old_chol[2] & post_chol[2] & _finite(post) & jnp.isfinite(cavi_gain)
             & jnp.isfinite(carry.prev_elbo + cavi_gain))
    error = jnp.where(~valid, ERR_NONFINITE,
                      jnp.where(cavi_gain < -inp.drop_budget, ERR_ELBO_DROP, ERR_NONE))
    error = jnp.where(post.error != ERR_NONE, post.error, error).astype(jnp.int32)
    n, K = inp.X.shape[0], post.mu.shape[1]
    dtype = post.mu.dtype
    zero = jnp.zeros((), dtype)

    def expand(post):
        M, T, S = _moments(post)
        # If the LH shrinkage floor is active, the working power function
        # does not represent the objective optimized by the ordinary update.
        tiny = jnp.finfo(dtype).tiny
        resolved = (jnp.diagonal(M, axis1=-2, axis2=-1) >= tiny).all()
        G, _, _, _, pairs = orbit(
            M, T, S, post.rho, inp.shape_k, inp.kneg_c2, n=n,
            rotation_tol=options.rotation_tol, scale_tol=options.scale_tol,
            rotation_max_sweeps=options.rotation_max_sweeps,
            polish_steps=options.polish_steps, scale_max_iter=options.scale_max_iter)

        def evaluate(G):
            candidate = _pushforward(post, G, inp)
            chol = _chol_diagonals(candidate)
            # _pushforward recomputes beta from these same Gaussian moments.
            gain = _gain(post, candidate, post_chol, chol, inp) - post_adjustment
            second = candidate.mu**2 + jnp.diagonal(candidate.V, axis1=-2, axis2=-1)
            increment = cavi_gain + gain
            accept = (chol[2] & _finite(candidate) & (second >= tiny).all()
                      & (gain >= 0) & jnp.isfinite(increment)
                      & jnp.isfinite(carry.prev_elbo + increment))
            final = jax.tree.map(lambda a, b: jnp.where(accept, a, b), candidate, post)
            return final, jnp.where(accept, gain, zero), accept
        changes = resolved & jnp.any(G != jnp.eye(K, dtype=dtype)) & jnp.isfinite(G).all()
        state, gain, accepted = jax.lax.cond(changes, evaluate,
                                             lambda _: (post, zero, jnp.bool_(False)), G)
        certified, gap, bound_valid = diagnostics(
            *_moments(state), inp.shape_k, inp.kneg_c2, scale_tol=options.scale_tol, n=n)
        certified = certified & resolved
        bound_valid = bound_valid & resolved
        gap = jnp.where(bound_valid, gap, jnp.full_like(gap, jnp.nan))
        record = SweepRecord(cavi_gain, gain, accepted, certified, gap, bound_valid, pairs)
        increment = cavi_gain + gain
        return state._replace(prev_elbo=carry.prev_elbo + increment,
                              converged=jnp.abs(increment) < inp.tol), record

    def fail(_):
        module = jnp.where(post.error != ERR_NONE, post.error_module, jnp.int32(5))
        record = SweepRecord(zero, zero, jnp.bool_(False), jnp.zeros(K, bool),
                             jnp.full((), jnp.nan, dtype), jnp.bool_(False), jnp.int32(0))
        return carry._replace(error=error, error_module=module), record

    return jax.lax.cond(error == ERR_NONE, expand, fail, post)


@lru_cache(maxsize=16)
def make_rsr_chunk(options, graph):
    step = partial(rsr_sweep, options=options)

    def run(carry, buffer, inp, steps):
        def condition(loop):
            c, _, i = loop
            return (i < steps) & ~c.converged & (c.error == ERR_NONE)

        def body(loop):
            c, buf, i = loop
            c, record = step(c, inp)
            buf = jax.tree.map(lambda values, item: values.at[i].set(item), buf, record)
            return c, buf, i + (c.error == ERR_NONE).astype(jnp.int32)

        return jax.lax.while_loop(condition, body, (carry, buffer, jnp.int32(0)))
    return jax.jit(run, compiler_options=GRAPH_COMPILER_OPTIONS if graph else None)
