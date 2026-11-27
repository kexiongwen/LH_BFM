"""Safeguarded multi-candidate Givens rotations (main text Algorithm 1).

Adapted from BF_VI_RSR (GPL-2.0-only) for the polynomial LH prior.
The penalty and spectral bound omit the invariant ``sum(A_k log(b_k))``.
Pair candidates, including every MM polish step, use the original pair blocks.
"""
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from .shrinkage import compute_rho


class ColumnPrior(NamedTuple):
    A: jax.Array
    b: jax.Array


class WorkingState(NamedTuple):
    G: jax.Array
    M: jax.Array
    T: jax.Array
    S: jax.Array
    rho: jax.Array


def column_summaries(moments):
    return jnp.sqrt(jnp.sqrt(moments)).sum(axis=0)


def precision_moments(moments, summaries, prior):
    return compute_rho(moments, prior.b + summaries, prior.A)


def penalty(summaries, prior):
    return jnp.sum(prior.A * jnp.logaddexp(0., jnp.log(summaries) - jnp.log(prior.b)))


def _log_sum_difference(x, y, b):
    """Compute log(b+x)-log(b+y), preserving small local differences."""
    delta = x - y
    return jnp.sign(delta) * jnp.log1p(jnp.abs(delta) / (b + jnp.minimum(x, y)))


def spectral_bound(M, prior):
    """Return the shifted spectral bound and whether it is numerically usable.

    Concavity gives S_k >= diag(O.T @ sum_j M_j**(1/4) @ O)_k.
    This diagonal is a convex mixture of permutations of the eigenvalues.
    Concavity of the penalty and increasing A_k/(b_k+s) minimize its
    permutation bound at descending eigenvalues even for unequal b_k.

    Eigenvalues that are not resolved above a conservative roundoff scale make
    the bound unavailable. No eigenvalue clipping is used to manufacture a
    positive fractional power or an optimality diagnostic.
    """
    K = M.shape[-1]
    eps = jnp.finfo(M.dtype).eps
    diagonal = jnp.diagonal(M, axis1=-2, axis2=-1)
    # lambda_min <= min(diagonal), lambda_max >= max(diagonal): this
    # inexpensive rejection implies failure of the eigensolver policy below.
    plausible = (jnp.all(jnp.isfinite(M))
                 & jnp.all(jnp.min(diagonal, axis=-1)
                           > 32 * K * eps * jnp.max(diagonal, axis=-1)))

    def compute(_):
        eigenvalues, eigenvectors = jnp.linalg.eigh(M)
        scale = jnp.max(jnp.abs(eigenvalues), axis=-1)
        resolved = jnp.all(eigenvalues > (32 * K * eps * scale)[..., None])
        # Harmless placeholders only permit evaluation of the invalid branch;
        # its result is discarded and the returned bound is NaN.
        safe_values = jnp.where(resolved, eigenvalues, jnp.ones_like(eigenvalues))
        powers = jnp.sqrt(jnp.sqrt(safe_values))
        fractional = jnp.einsum("pij,pj,pkj->pik", eigenvectors, powers, eigenvectors)
        P = jnp.sum(fractional, axis=0)
        gamma = jnp.linalg.eigvalsh(P)[::-1]
        gamma_scale = jnp.max(jnp.abs(gamma))
        resolved_sum = jnp.all(gamma > 32 * K * eps * gamma_scale)
        raw = penalty(gamma, prior)
        valid = resolved & resolved_sum & jnp.isfinite(raw)
        return jnp.where(valid, raw, jnp.nan), valid

    return lax.cond(plausible, compute,
                    lambda _: (jnp.array(jnp.nan, dtype=M.dtype), jnp.array(False)),
                    operand=None)


def _congruence_pair(matrix, k, ell, c, s):
    """U.T @ matrix @ U, touching only two rows and columns."""
    first, second = matrix[..., :, k], matrix[..., :, ell]
    right = matrix.at[..., :, k].set(c * first + s * second)
    right = right.at[..., :, ell].set(-s * first + c * second)
    first, second = right[..., k, :], right[..., ell, :]
    result = right.at[..., k, :].set(c * first + s * second)
    return result.at[..., ell, :].set(-s * first + c * second)


def _mm_angle(N, rho):
    # Common positive rescalings preserve the eigendirection and keep the
    # products bounded even when the individual precisions are very large.
    rho_scale = jnp.max(jnp.abs(rho))
    block_scale = jnp.max(jnp.abs(N))
    weights = rho[:, 0] / rho_scale - rho[:, 1] / rho_scale
    D = jnp.einsum("p,pij->ij", weights, N / block_scale)
    angle = .5 * jnp.arctan2(-2 * D[0, 1], D[1, 1] - D[0, 0])
    valid = (jnp.all(jnp.isfinite(rho)) & (rho_scale > 0)
             & jnp.all(jnp.isfinite(D)))
    return jnp.where(valid, angle, jnp.nan)


def _vm_angle(N):
    mean = .5 * N[:, 0, 0] + .5 * N[:, 1, 1]
    z = jnp.stack((.5 * N[:, 0, 0] - .5 * N[:, 1, 1], N[:, 0, 1]), axis=1)
    alpha = 0.25
    # Written this way, powers with exponent alpha-2 never overflow before
    # multiplication by the compensating quadratic in z.
    normalized = z / mean[:, None]
    weights = alpha * (1 - alpha) * jnp.sqrt(jnp.sqrt(mean))
    weights = weights / jnp.max(weights)
    Q = jnp.einsum("p,pi,pj->ij", weights, normalized, normalized)
    return .25 * jnp.arctan2(2 * Q[0, 1], Q[0, 0] - Q[1, 1])


class _Candidate(NamedTuple):
    c: jax.Array
    s: jax.Array
    moments: jax.Array
    summaries: jax.Array


def _candidate(N, angle):
    c, s = jnp.cos(angle), jnp.sin(angle)
    cross = 2 * c * s * N[:, 0, 1]
    first = c * c * N[:, 0, 0] + cross + s * s * N[:, 1, 1]
    second = s * s * N[:, 0, 0] - cross + c * c * N[:, 1, 1]
    moments = jnp.stack((first, second), axis=1)
    summaries = column_summaries(moments)
    swap = summaries[1] > summaries[0]
    # The pi/2 adjustment swaps the cached moments as well as the angle.
    return _Candidate(jnp.where(swap, -s, c), jnp.where(swap, c, s),
                      jnp.where(swap, moments[:, ::-1], moments),
                      jnp.where(swap, summaries[::-1], summaries))


def _choose(best, candidate, A, b):
    gain = jnp.sum(A * _log_sum_difference(best.summaries, candidate.summaries, b))
    valid = (jnp.all(jnp.isfinite(candidate.moments))
             & jnp.all(candidate.moments > 0)
             & jnp.all(jnp.isfinite(candidate.summaries))
             & jnp.isfinite(candidate.c) & jnp.isfinite(candidate.s)
             & jnp.isfinite(gain) & (gain > 0))
    return lax.cond(valid, lambda _: candidate, lambda _: best, operand=None)


def _general_pair_candidate(N, rho, prior, polish_steps, incumbent):
    """Original four-candidate search and absolute-angle MM polish."""
    angles = jnp.stack((jnp.array(0., dtype=N.dtype),
                        _mm_angle(N, rho),
                        _vm_angle(N), jnp.array(jnp.pi / 4, dtype=N.dtype)))

    def try_angle(index, best):
        return _choose(best, _candidate(N, angles[index]), prior.A, prior.b)

    best = lax.fori_loop(0, 4, try_angle, incumbent)

    def polish(_, candidate):
        rho = precision_moments(candidate.moments, candidate.summaries, prior)
        angle = _mm_angle(N, rho)
        return _choose(candidate, _candidate(N, angle), prior.A, prior.b)

    return lax.fori_loop(0, polish_steps, polish, best)


def _select_pair_candidate(N, rho, prior, polish_steps, incumbent):
    """Solve exactly diagonal pairs by choosing identity or a column swap.

    If both off-diagonals of every pair block are exactly zero, the transformed
    moments are affine in x=sin(theta)**2. Their alpha-power sums are concave;
    composing with the increasing concave log(b+s) and adding positive weights
    leaves the pair penalty concave on [0,1]. Its minimum is therefore attained
    at identity or swap. This shortcut uses exact equality, never a tolerance.
    Any nonzero cross entry retains the full multi-candidate search.
    """
    def diagonal_candidate(_):
        swap = incumbent.summaries[1] > incumbent.summaries[0]
        return _Candidate(jnp.where(swap, jnp.array(-0., dtype=N.dtype), incumbent.c),
                          jnp.where(swap, jnp.array(1., dtype=N.dtype), incumbent.s),
                          jnp.where(swap, incumbent.moments[:, ::-1], incumbent.moments),
                          jnp.where(swap, incumbent.summaries[::-1], incumbent.summaries))

    exactly_diagonal = jnp.all(N[:, 0, 1] == 0) & jnp.all(N[:, 1, 0] == 0)
    return lax.cond(exactly_diagonal, diagonal_candidate,
                    lambda _: _general_pair_candidate(N, rho, prior, polish_steps, incumbent),
                    operand=None)


def _pair_update(state, prior, k, ell, polish_steps):
    indices = jnp.stack((k, ell))
    # Inside rotate, p is the innermost axis. A pair read is three short
    # contiguous vectors even when p is large.
    N = state.M[indices[:, None], indices[None, :], :].transpose(2, 0, 1)
    prior = ColumnPrior(prior.A[indices], prior.b[indices])
    A = prior.A
    original_moments = jnp.stack((N[:, 0, 0], N[:, 1, 1]), axis=1)
    incumbent = _Candidate(jnp.array(1., dtype=N.dtype), jnp.array(0., dtype=N.dtype),
                           original_moments, state.S[indices])
    best = _select_pair_candidate(N, state.rho[:, indices], prior, polish_steps, incumbent)
    predicted_gain = jnp.sum(A * _log_sum_difference(state.S[indices], best.summaries, prior.b))
    rejected = (state, jnp.array(0., dtype=state.M.dtype), jnp.int32(0))

    def apply_candidate(_):
        c, s = best.c, best.s
        first, second = state.M[k], state.M[ell]
        row_k = c * first + s * second
        row_l = -s * first + c * second
        diag_k = c * row_k[k] + s * row_k[ell]
        cross = -s * row_k[k] + c * row_k[ell]
        diag_l = -s * row_l[k] + c * row_l[ell]
        row_k = row_k.at[k].set(diag_k).at[ell].set(cross)
        row_l = row_l.at[k].set(cross).at[ell].set(diag_l)
        moments = jnp.stack((diag_k, diag_l), axis=1)
        summaries = column_summaries(moments)
        rho = precision_moments(moments, summaries, prior)
        gain = jnp.sum(A * _log_sum_difference(state.S[indices], summaries, prior.b))
        T = _congruence_pair(state.T, k, ell, c, s)
        first, second = state.G[:, k], state.G[:, ell]
        G = state.G.at[:, k].set(c * first + s * second)
        G = G.at[:, ell].set(-s * first + c * second)
        valid = (jnp.all(moments > 0) & jnp.all(jnp.isfinite(rho)) & jnp.all(rho > 0)
                 & jnp.all(jnp.isfinite(row_k)) & jnp.all(jnp.isfinite(row_l))
                 & jnp.all(jnp.isfinite(T[:, indices])) & jnp.all(jnp.isfinite(G[:, indices]))
                 & jnp.isfinite(gain) & (gain > 0))

        def commit(_):
            # These four slice writes touch O(pK) entries. Evaluate validity
            # first so the nested rollback never needs a copy of the full M.
            M = state.M.at[k, :, :].set(row_k).at[ell, :, :].set(row_l)
            M = M.at[:, k, :].set(row_k).at[:, ell, :].set(row_l)
            updated = WorkingState(G, M, T, state.S.at[indices].set(summaries),
                                   state.rho.at[:, indices].set(rho))
            return updated, gain, jnp.int32(1)

        return lax.cond(valid, commit, lambda _: rejected, operand=None)

    # Most pairs become inactive in sparse fits. Avoid all full-state writes
    # for these pairs; their candidates only inspected p small 2x2 blocks.
    return lax.cond(jnp.isfinite(predicted_gain) & (predicted_gain > 0),
                    apply_candidate, lambda _: rejected, operand=None)


def rotate(state, prior, *, max_sweeps=5, polish_steps=3, tol=1e-8):
    """Sort columns and perform bounded, sequential multi-candidate sweeps.

    A usable spectral gap or a small per-sweep gain stops rotation. The bound
    is only valid for this orthogonal phase; recompute it after any scaling.
    All controls can be passed through ``jax.jit`` without static annotations.
    """
    K = state.M.shape[-1]
    zero = jnp.array(0., dtype=state.M.dtype)
    if K == 1:
        return state, jnp.int32(0)

    permutation = jnp.argsort(-state.S, stable=True)
    S = state.S[permutation]
    M = state.M[:, permutation[:, None], permutation[None, :]]
    rho = precision_moments(jnp.diagonal(M, axis1=-2, axis2=-1), S, prior)
    sorted_state = WorkingState(state.G[:, permutation], M,
                                 state.T[permutation[:, None], permutation[None, :]], S, rho)
    # A_k/(b_k+s) increases with k for the LH prior. Assign the largest
    # S to the smallest k and keep A_k and b_k fixed at their destination.
    sort_gain = jnp.sum(prior.A * _log_sum_difference(state.S, S, prior.b))
    accept_sort = (jnp.isfinite(sort_gain) & (sort_gain >= 0)
                   & jnp.all(jnp.isfinite(rho)) & jnp.all(rho > 0))
    current = lax.cond(accept_sort, lambda _: sorted_state, lambda _: state, operand=None)
    bound, bound_valid = spectral_bound(current.M, prior)
    pairs = jnp.array([(k, ell) for k in range(K) for ell in range(k + 1, K)], dtype=jnp.int32)

    current = current._replace(M=current.M.transpose(1, 2, 0))

    def continue_sweeping(carry):
        working, count, _, last_gain = carry
        gap = penalty(working.S, prior) - bound
        return ((count < max_sweeps) & (last_gain > tol)
                & ((~bound_valid) | (gap > tol)))

    def sweep(carry):
        working, count, accepted, _ = carry

        def pair_body(index, pair_carry):
            working_pair, sweep_gain, pair_count = pair_carry
            k, ell = pairs[index, 0], pairs[index, 1]
            # For an exactly diagonal pair only identity/swap can minimize
            # its concave penalty. A correctly ordered pair is already optimal.
            done = ((working_pair.S[k] >= working_pair.S[ell])
                    & jnp.all(working_pair.M[k, ell] == 0)
                    & jnp.all(working_pair.M[ell, k] == 0))
            updated, increment, did_accept = lax.cond(
                done, lambda w: (w, zero, jnp.int32(0)),
                lambda w: _pair_update(w, prior, k, ell, polish_steps), working_pair)
            return updated, sweep_gain + increment, pair_count + did_accept

        working, sweep_gain, pair_count = lax.fori_loop(
            0, pairs.shape[0], pair_body, (working, zero, jnp.int32(0)))
        return working, count + 1, accepted + pair_count, sweep_gain

    final, _, accepted, _ = lax.while_loop(
        continue_sweeping, sweep,
        (current, jnp.int32(0), jnp.int32(0), jnp.array(jnp.inf, dtype=state.M.dtype)))
    return final._replace(M=final.M.transpose(2, 0, 1)), accepted
