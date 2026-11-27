"""Positive diagonal scaling (main text Algorithm 2).

Adapted from BF_VI_RSR (GPL-2.0-only) for the polynomial LH prior.
The scalar solves run together on device.  Polynomial evaluations are divided
by a common positive scale, preserving the paper's Newton step and secant
bracket without forming large powers or ``b / S``.  Exhausting the iteration
budget is distinct from numerical failure and from a final scale certificate.
"""
import jax
import jax.numpy as jnp

from ._rsr_rotation import WorkingState, column_summaries, precision_moments


def _derivative_sign(t, S, prior, d, u):
    """A positively rescaled h'(u); only its sign is used."""
    log_energy = jnp.log(t) - 2 * u
    log_pull = (jnp.log(0.5) + jnp.log(prior.A)
                - jax.nn.softplus(jnp.log(prior.b) - jnp.log(S) - 0.5 * u))
    log_d = jnp.log(jnp.abs(d))
    shift = jnp.maximum(jnp.maximum(log_energy, log_pull), log_d)
    return (jnp.sign(d) * jnp.exp(log_d - shift)
            + jnp.exp(log_energy - shift) - jnp.exp(log_pull - shift))


def scale_certified(T, S, prior, *, p, n, tol):
    """Return one certificate per column: the remaining optimum is within tol.

    This is the manuscript's h'(tol) <= 0 <= h'(-tol) check at the supplied
    working state.  It also applies after the second rotation phase.
    """
    t = jnp.diag(T)
    d = jnp.asarray(p - n, dtype=t.dtype)
    above = _derivative_sign(t, S, prior, d, tol)
    below = _derivative_sign(t, S, prior, d, -tol)
    return ((t > 0) & (S > 0) & jnp.isfinite(t)
            & jnp.isfinite(S) & jnp.isfinite(above)
            & jnp.isfinite(below) & (above <= 0) & (below >= 0))


def _polynomial(z, log_t, log_omega, log_chi, d, m):
    """Return (P, z P', chi) divided by the same positive scale."""
    log_z = jnp.log(z)
    log_first = log_t + m * log_z
    log_second = log_first + log_omega + log_z
    log_linear = jnp.log(jnp.abs(d)) + log_omega + log_z
    shift = jnp.maximum(jnp.maximum(log_first, log_second),
                        jnp.maximum(log_linear, log_chi))
    first = jnp.exp(log_first - shift)
    second = jnp.exp(log_second - shift)
    linear = jnp.sign(d) * jnp.exp(log_linear - shift)
    constant = jnp.exp(log_chi - shift)
    return (first + second + linear - constant,
            m * first + (m + 1) * second + linear, constant)


def _gain(u, t, S, prior, d):
    """Evaluate h(u)-h(0) without subtracting two complete objectives."""
    log_ratio = jnp.log(S) - jnp.log(prior.b)
    fraction = jax.nn.sigmoid(log_ratio)
    shift = 0.5 * u
    argument = fraction * jnp.expm1(shift)
    # log1p is accurate for small moves.  For extreme moves its argument can
    # round to -1 or overflow; the log-domain identity supplies that branch.
    local = jnp.log1p(argument)
    general = (jax.nn.softplus(log_ratio + shift)
               - jax.nn.softplus(log_ratio))
    penalty_change = jnp.where(jnp.isfinite(local), local, general)
    return d * u - 0.5 * t * jnp.expm1(-2 * u) - prior.A * penalty_change


def _transformed(state, prior, u):
    """Apply a diagonal transformation and check each participating column."""
    factors = jnp.exp(u)
    inverse = jnp.exp(-u)
    G = state.G * factors[None, :]
    M = state.M * factors[None, :, None] * factors[None, None, :]
    T = state.T * inverse[:, None] * inverse[None, :]
    moments = jnp.diagonal(M, axis1=-2, axis2=-1)
    summaries = column_summaries(moments)
    rho = precision_moments(moments, summaries, prior)
    unchanged = u == 0
    summaries = jnp.where(unchanged, state.S, summaries)
    rho = jnp.where(unchanged[None, :], state.rho, rho)
    valid = (jnp.isfinite(factors) & (factors > 0)
             & jnp.isfinite(inverse) & (inverse > 0)
             & jnp.isfinite(G).all(axis=0) & jnp.any(G != 0, axis=0)
             & jnp.isfinite(M).all(axis=(0, 1))
             & jnp.isfinite(M).all(axis=(0, 2))
             & (moments > 0).all(axis=0)
             & jnp.isfinite(T).all(axis=0) & jnp.isfinite(T).all(axis=1)
             & (jnp.diag(T) > 0)
             & jnp.isfinite(summaries) & (summaries > 0)
             & jnp.isfinite(rho).all(axis=0) & (rho > 0).all(axis=0))
    return WorkingState(G, M, T, summaries, rho), valid


def scale(state, prior, *, n, tol=1e-6, max_iter=50):
    """Safeguarded parallel Newton scaling, returning the transformed state.

    ``max_iter`` counts Newton proposals per column, including a proposal on
    the last budgeted iteration.  The final certificate is recomputed after
    that proposal and after rejecting any unrepresentable transformations.
    Finite-budget proposals are accepted only when their exact scalar gain
    is positive.  No moment clipping, jitter, or prior modification is used.
    """
    t, S = jnp.diag(state.T), state.S
    dtype = t.dtype
    d = jnp.asarray(state.M.shape[0] - n, dtype=dtype)
    nu = 0.5
    m = 2 / nu
    chi = nu * prior.A - d
    log_t, log_chi = jnp.log(t), jnp.log(chi)
    log_omega = jnp.log(prior.b) - jnp.log(S)
    g0 = _derivative_sign(t, S, prior, d, 0.)

    # Tightest of the four analytical upper bounds in Algorithm 2.
    log_z = (log_chi - log_t) / m
    log_z = jnp.where(g0 > 0, jnp.minimum(log_z, 0.), log_z)
    log_z = jnp.where(d >= 0, jnp.minimum(
        log_z, (log_chi - log_t - log_omega) / (m + 1)), log_z)
    positive_d = jnp.maximum(d, jnp.asarray(1., dtype=dtype))
    log_z = jnp.where(d > 0, jnp.minimum(
        log_z, log_chi - jnp.log(positive_d) - log_omega), log_z)
    z = jnp.exp(log_z)
    valid = ((t > 0) & (S > 0) & (chi > 0) & jnp.isfinite(t)
             & jnp.isfinite(S) & jnp.isfinite(chi) & jnp.isfinite(g0)
             & (z > 0) & jnp.isfinite(z))
    already = scale_certified(state.T, state.S, prior, p=state.M.shape[0], n=n, tol=tol)
    active = valid & ~already & (g0 != 0)
    iterations = jnp.zeros_like(t, dtype=jnp.int32)

    def condition(carry):
        _, counts, moving, _ = carry
        return jnp.any(moving & (counts < max_iter))

    def step(carry):
        current, counts, moving, good = carry
        P, z_derivative, constant = _polynomial(
            current, log_t, log_omega, log_chi, d, m)
        finite = (jnp.isfinite(P) & jnp.isfinite(z_derivative)
                  & (z_derivative > 0) & jnp.isfinite(constant))
        # log(1 + P / chi) from commonly scaled terms, without a huge ratio.
        error = (jnp.log(jnp.maximum(constant + P, constant))
                 - jnp.log(constant)) / nu
        needs_step = moving & (counts < max_iter) & finite & (P > 0) & (error > tol)
        lower = current * (constant / (constant + jnp.maximum(P, 0.)))
        proposed = current * (1 - P / z_derivative)
        in_bracket = (jnp.isfinite(proposed) & (proposed >= lower)
                      & (proposed <= current) & (proposed > 0))
        candidate = jnp.where(in_bracket, proposed, lower + (current - lower) / 2)
        candidate_good = jnp.isfinite(candidate) & (candidate > 0)
        take = needs_step & candidate_good
        next_z = jnp.where(take, candidate, current)
        next_counts = counts + take.astype(jnp.int32)
        next_good = good & (~moving | finite) & (~needs_step | candidate_good)
        return next_z, next_counts, take, next_good

    z, _, _, valid = jax.lax.while_loop(
        condition, step, (z, iterations, active, valid))
    proposed_u = jnp.where(already | (g0 == 0), 0., -jnp.log(z) / nu)
    gain = _gain(proposed_u, t, S, prior, d)
    valid = valid & jnp.isfinite(proposed_u) & jnp.isfinite(gain)
    u = jnp.where(valid & (gain > 0), proposed_u, 0.)

    # Reject columns participating in any nonrepresentable congruence.  Undoing
    # one column can expose an overflow previously cancelled by another scale,
    # so repeat at most K times, removing at least one proposed scale each time.
    def transform_condition(carry):
        _, changed, rounds = carry
        return changed & (rounds < state.S.shape[0] + 1)

    def transform_step(carry):
        values, _, rounds = carry
        _, representable = _transformed(state, prior, values)
        bad = ~representable
        changed = jnp.any(bad & (values != 0))
        return jnp.where(bad, 0., values), changed, rounds + 1

    u, _, _ = jax.lax.while_loop(
        transform_condition, transform_step,
        (u, jnp.asarray(True), jnp.asarray(0, jnp.int32)))
    result, _ = _transformed(state, prior, u)
    return result
