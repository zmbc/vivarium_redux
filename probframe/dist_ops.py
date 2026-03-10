"""Distribution utilities: CDF, sampling, truncation.

Wraps NumPyro distributions but only uses them transiently for computations —
the stored representation is always raw parameter arrays.
"""

import jax
import jax.numpy as jnp
from numpyro import distributions as dist

from .columns import (
    DistType, MAX_PARAMS,
    get_loc, get_scale, get_low, get_high, get_scalar_value,
    make_normal_params, make_truncnorm_params, make_scalar_params,
    get_categorical_probs, make_categorical_params,
    get_uniform_low, get_uniform_high, make_uniform_params,
)

# ── CDF ──────────────────────────────────────────────────────────────────

def normal_cdf(params, x):
    """P(X <= x) for Normal columns. Returns (n_rows,).

    Guard: non-Normal rows may have scale=0, producing NaN that
    leaks through jnp.where in the backward pass via 0*NaN=NaN.
    """
    loc, scale = get_loc(params), get_scale(params)
    safe_scale = jnp.maximum(scale, 1e-30)
    return dist.Normal(loc, safe_scale).cdf(x)


def truncnorm_cdf(params, x):
    """P(X <= x) for TruncatedNormal columns. Returns (n_rows,).

    Guard: non-TN rows may have scale=0 or low==high.
    """
    loc, scale = get_loc(params), get_scale(params)
    low, high = get_low(params), get_high(params)
    safe_scale = jnp.maximum(scale, 1e-30)
    safe_high = jnp.where(high > low, high, low + 1.0)
    # Clamp x to [low, safe_high]
    x_clamped = jnp.clip(x, low, safe_high)
    # CDF of underlying normal
    base = dist.Normal(loc, safe_scale)
    cdf_x = base.cdf(x_clamped)
    cdf_low = base.cdf(low)
    cdf_high = base.cdf(safe_high)
    return (cdf_x - cdf_low) / (cdf_high - cdf_low + 1e-30)


def uniform_cdf(params, x):
    """P(X <= x) for Uniform columns. Returns (n_rows,)."""
    lo = get_uniform_low(params)
    hi = get_uniform_high(params)
    return jnp.clip((x - lo) / (hi - lo + 1e-30), 0.0, 1.0)


def cdf(dist_type, params, x):
    """Dispatch CDF by distribution type."""
    # For scalars: CDF is 0 if x < value, 1 if x >= value
    scalar_cdf = jnp.where(x >= get_scalar_value(params), 1.0, 0.0)
    normal_cdf_val = normal_cdf(params, x)
    truncnorm_cdf_val = truncnorm_cdf(params, x)
    uniform_cdf_val = uniform_cdf(params, x)

    result = jnp.where(dist_type == DistType.SCALAR, scalar_cdf, 0.0)
    result = jnp.where(dist_type == DistType.NORMAL, normal_cdf_val, result)
    result = jnp.where(dist_type == DistType.TRUNCATED_NORMAL, truncnorm_cdf_val, result)
    result = jnp.where(dist_type == DistType.UNIFORM, uniform_cdf_val, result)
    return result


# ── Truncation ───────────────────────────────────────────────────────────

def truncate_normal_below(params, threshold):
    """Truncate Normal to (-inf, threshold]. Returns TruncatedNormal params."""
    loc, scale = get_loc(params), get_scale(params)
    return make_truncnorm_params(loc, scale, jnp.full_like(loc, -1e10), jnp.full_like(loc, threshold))


def truncate_normal_above(params, threshold):
    """Truncate Normal to [threshold, inf). Returns TruncatedNormal params."""
    loc, scale = get_loc(params), get_scale(params)
    return make_truncnorm_params(loc, scale, jnp.full_like(loc, threshold), jnp.full_like(loc, 1e10))


def truncate_truncnorm_below(params, threshold):
    """Further truncate TruncatedNormal above at threshold."""
    loc, scale = get_loc(params), get_scale(params)
    low, high = get_low(params), get_high(params)
    new_high = jnp.minimum(high, threshold)
    return make_truncnorm_params(loc, scale, low, new_high)


def truncate_truncnorm_above(params, threshold):
    """Further truncate TruncatedNormal below at threshold."""
    loc, scale = get_loc(params), get_scale(params)
    low, high = get_low(params), get_high(params)
    new_low = jnp.maximum(low, threshold)
    return make_truncnorm_params(loc, scale, new_low, high)


def truncate_uniform_below(params, threshold):
    """Truncate Uniform above at threshold: Uniform(lo, min(hi, threshold))."""
    lo = get_uniform_low(params)
    hi = get_uniform_high(params)
    return make_uniform_params(lo, jnp.minimum(hi, threshold))


def truncate_uniform_above(params, threshold):
    """Truncate Uniform below at threshold: Uniform(max(lo, threshold), hi)."""
    lo = get_uniform_low(params)
    hi = get_uniform_high(params)
    return make_uniform_params(jnp.maximum(lo, threshold), hi)


def truncate_below(dist_type, params, threshold):
    """Truncate to (-inf, threshold]. Returns (new_dist_type, new_params)."""
    normal_params = truncate_normal_below(params, threshold)
    tnorm_params = truncate_truncnorm_below(params, threshold)
    uniform_params = truncate_uniform_below(params, threshold)

    new_params = jnp.where(
        (dist_type == DistType.NORMAL)[:, None],
        normal_params, params
    )
    new_params = jnp.where(
        (dist_type == DistType.TRUNCATED_NORMAL)[:, None],
        tnorm_params, new_params
    )
    new_params = jnp.where(
        (dist_type == DistType.UNIFORM)[:, None],
        uniform_params, new_params
    )
    new_type = jnp.where(dist_type == DistType.NORMAL, DistType.TRUNCATED_NORMAL, dist_type)
    return new_type, new_params


def truncate_above(dist_type, params, threshold):
    """Truncate to [threshold, inf). Returns (new_dist_type, new_params)."""
    normal_params = truncate_normal_above(params, threshold)
    tnorm_params = truncate_truncnorm_above(params, threshold)
    uniform_params = truncate_uniform_above(params, threshold)

    new_params = jnp.where(
        (dist_type == DistType.NORMAL)[:, None],
        normal_params, params
    )
    new_params = jnp.where(
        (dist_type == DistType.TRUNCATED_NORMAL)[:, None],
        tnorm_params, new_params
    )
    new_params = jnp.where(
        (dist_type == DistType.UNIFORM)[:, None],
        uniform_params, new_params
    )
    new_type = jnp.where(dist_type == DistType.NORMAL, DistType.TRUNCATED_NORMAL, dist_type)
    return new_type, new_params


# ── Split weight ─────────────────────────────────────────────────────────

def prob_below(dist_type, params, threshold):
    """P(X <= threshold). For scalar, 0 or 1. Returns (n_rows,)."""
    return cdf(dist_type, params, threshold)


# ── Categorical split ────────────────────────────────────────────────────

def prob_category(dist_type, params, category_idx):
    """P(X == category_idx). Handles Scalar and Categorical columns.

    For scalars: 1 if value == category_idx, else 0.
    For categoricals: probs[category_idx].
    Returns (n_rows,).
    """
    scalar_prob = jnp.where(
        jnp.isclose(get_scalar_value(params), float(category_idx)), 1.0, 0.0
    )
    cat_probs = get_categorical_probs(params, 8)
    cat_prob = cat_probs[:, category_idx]

    result = jnp.where(dist_type == DistType.SCALAR, scalar_prob, 0.0)
    result = jnp.where(dist_type == DistType.CATEGORICAL, cat_prob, result)
    return result


def condition_category_match(dist_type, params, category_idx):
    """Condition column on X == category_idx.

    Returns (new_dist_type, new_params):
    - Scalar stays scalar (unchanged if matching, technically 0-weight if not)
    - Categorical becomes Scalar(category_idx) — we've observed it
    """
    n = params.shape[0]
    scalar_result = make_scalar_params(jnp.full(n, float(category_idx)))
    scalar_dt = jnp.full(n, int(DistType.SCALAR), dtype=jnp.int32)

    # For Categorical: collapse to Scalar
    new_dt = jnp.where(dist_type == DistType.CATEGORICAL, scalar_dt, dist_type)
    new_params = jnp.where(
        (dist_type == DistType.CATEGORICAL)[:, None], scalar_result, params
    )
    return new_dt, new_params


def condition_category_not_match(dist_type, params, category_idx):
    """Condition column on X != category_idx.

    Returns (new_dist_type, new_params):
    - Scalar stays scalar (unchanged — it's already not category_idx by assumption)
    - Categorical gets category_idx zeroed out and renormalized
    - If the result is a point mass (one category has all probability),
      it is converted back to Scalar.
    """
    n = params.shape[0]
    cat_probs = get_categorical_probs(params, 8)

    # Zero out the matched category and renormalize
    new_probs = cat_probs.at[:, category_idx].set(0.0)
    normalizer = jnp.sum(new_probs, axis=-1, keepdims=True)
    new_probs = new_probs / jnp.maximum(normalizer, 1e-30)

    # Detect point masses: if max prob == 1.0, convert to Scalar
    max_prob = jnp.max(new_probs, axis=-1)
    is_point_mass = max_prob >= 1.0 - 1e-7
    point_value = jnp.argmax(new_probs, axis=-1).astype(jnp.float32)
    scalar_params = make_scalar_params(point_value)
    scalar_dt = jnp.full(n, int(DistType.SCALAR), dtype=jnp.int32)

    new_cat_params = make_categorical_params(new_probs)

    is_cat = dist_type == DistType.CATEGORICAL
    # Start with: categoricals get new cat params
    new_params = jnp.where(is_cat[:, None], new_cat_params, params)
    new_dt = dist_type
    # Then override point masses with scalar
    new_params = jnp.where((is_cat & is_point_mass)[:, None], scalar_params, new_params)
    new_dt = jnp.where(is_cat & is_point_mass, scalar_dt, new_dt)

    return new_dt, new_params


def collapse_degenerate_categorical(dist_type, params):
    """Collapse degenerate categoricals (point masses) to Scalar.

    If a Categorical row has one state with P >= 1 - 1e-7, convert it
    to Scalar(state_index). This breaks the differentiable path through
    the zero-probability states, preventing NaN gradients when downstream
    operations (e.g. choose/split) create zero-weight sub-rows.
    """
    n = params.shape[0]
    cat_probs = get_categorical_probs(params, 8)
    max_prob = jnp.max(cat_probs, axis=-1)
    is_point_mass = max_prob >= 1.0 - 1e-7
    point_value = jnp.argmax(cat_probs, axis=-1).astype(jnp.float32)
    scalar_params = make_scalar_params(point_value)
    scalar_dt = jnp.full(n, int(DistType.SCALAR), dtype=jnp.int32)

    is_cat = dist_type == DistType.CATEGORICAL
    mask = is_cat & is_point_mass
    new_params = jnp.where(mask[:, None], scalar_params, params)
    new_dt = jnp.where(mask, scalar_dt, dist_type)
    return new_dt, new_params


# ── Sampling ─────────────────────────────────────────────────────────────

def sample_column(rng_key, dist_type, params, n_rows):
    """Draw one sample per row from the distribution column.

    Returns: (n_rows,) array of samples.

    Guard inputs: non-matching rows may have degenerate parameters
    (e.g. scale=0 for NONE rows) that produce NaN.  While the
    forward ``jnp.where`` masks these, ``0 * NaN = NaN`` in the
    backward pass leaks through the chain rule.  Substituting safe
    dummy values prevents this (same pattern as ``expected_value``).
    """
    k1, k2, k3 = jax.random.split(rng_key, 3)
    loc, scale = get_loc(params), get_scale(params)
    low, high = get_low(params), get_high(params)

    is_normal = dist_type == DistType.NORMAL
    is_tn = dist_type == DistType.TRUNCATED_NORMAL

    # Normal samples — guard scale for non-Normal rows
    safe_n_scale = jnp.where(is_normal, scale, 1.0)
    normal_samples = dist.Normal(loc, safe_n_scale).sample(k1)

    # TruncatedNormal samples via inverse CDF (rejection-free)
    # Guard all params for non-TN rows
    safe_tn_loc = jnp.where(is_tn, loc, 0.0)
    safe_tn_scale = jnp.where(is_tn, scale, 1.0)
    safe_low = jnp.where(is_tn, low, -1.0)
    safe_high = jnp.where(is_tn, high, 1.0)
    base = dist.Normal(safe_tn_loc, safe_tn_scale)
    u = jax.random.uniform(k2, shape=(n_rows,))
    cdf_low = base.cdf(safe_low)
    cdf_high = base.cdf(safe_high)
    # Map u from [0,1] to [cdf_low, cdf_high], then invert
    p = cdf_low + u * (cdf_high - cdf_low)
    tn_samples = dist.Normal(safe_tn_loc, safe_tn_scale).icdf(p)

    # Categorical samples — guard probs for non-Cat rows
    cat_probs = get_categorical_probs(params, 8)  # use MAX_CATEGORIES
    safe_cat_probs = jnp.where(
        (dist_type == DistType.CATEGORICAL)[:, None],
        cat_probs,
        jnp.ones_like(cat_probs) / 8.0,
    )
    cat_samples = dist.Categorical(probs=safe_cat_probs).sample(k3).astype(jnp.float32)

    # Uniform samples — guard range for non-Uniform rows
    k4 = jax.random.fold_in(k1, 1)
    u_lo = get_uniform_low(params)
    u_hi = get_uniform_high(params)
    is_uniform = dist_type == DistType.UNIFORM
    safe_u_lo = jnp.where(is_uniform, u_lo, 0.0)
    safe_u_hi = jnp.where(is_uniform, u_hi, 1.0)
    uniform_samples = safe_u_lo + jax.random.uniform(k4, shape=(n_rows,)) * (safe_u_hi - safe_u_lo)

    # Scalar: just the value
    scalar_samples = get_scalar_value(params)

    # Dispatch
    result = jnp.where(dist_type == DistType.SCALAR, scalar_samples, 0.0)
    result = jnp.where(is_normal, normal_samples, result)
    result = jnp.where(is_tn, tn_samples, result)
    result = jnp.where(dist_type == DistType.CATEGORICAL, cat_samples, result)
    result = jnp.where(is_uniform, uniform_samples, result)
    return result


# ── Shift (add constant) ────────────────────────────────────────────────

def shift_column(dist_type, params, c):
    """Add constant c to a continuous distribution column.

    Normal(mu, sigma) + c = Normal(mu + c, sigma)
    TruncatedNormal(mu, sigma, lo, hi) + c = TruncatedNormal(mu + c, sigma, lo + c, hi + c)
    Scalar(v) + c = Scalar(v + c)
    """
    n = params.shape[0]

    # Normal: shift loc
    normal_new = make_normal_params(get_loc(params) + c, get_scale(params))

    # TruncatedNormal: shift loc and bounds
    tn_new = make_truncnorm_params(
        get_loc(params) + c, get_scale(params),
        get_low(params) + c, get_high(params) + c
    )

    # Uniform: shift bounds
    uniform_new = make_uniform_params(
        get_uniform_low(params) + c, get_uniform_high(params) + c
    )

    # Scalar: shift value
    scalar_new = make_scalar_params(get_scalar_value(params) + c)

    result = params  # default: no change
    result = jnp.where((dist_type == DistType.SCALAR)[:, None], scalar_new, result)
    result = jnp.where((dist_type == DistType.NORMAL)[:, None], normal_new, result)
    result = jnp.where((dist_type == DistType.TRUNCATED_NORMAL)[:, None], tn_new, result)
    result = jnp.where((dist_type == DistType.UNIFORM)[:, None], uniform_new, result)
    return result


# ── Expected value ───────────────────────────────────────────────────────

def expected_value(dist_type, params):
    """E[X] for each row. Returns (n_rows,)."""
    loc, scale = get_loc(params), get_scale(params)
    low, high = get_low(params), get_high(params)

    # Normal: E[X] = loc
    normal_ev = loc

    # TruncatedNormal: E[X] = loc + scale * (phi(a) - phi(b)) / (Phi(b) - Phi(a))
    # where a = (low - loc)/scale, b = (high - loc)/scale
    # Guard inputs: non-TN rows may have scale=0 or low==high, which
    # produce NaN that leaks through the backward pass even though
    # jnp.where masks the forward result.  Substituting safe dummy
    # values for non-TN rows prevents this.
    is_tn = dist_type == DistType.TRUNCATED_NORMAL
    tn_loc   = jnp.where(is_tn, loc, 0.0)
    tn_scale = jnp.where(is_tn, scale, 1.0)
    tn_low   = jnp.where(is_tn, low, -1.0)
    tn_high  = jnp.where(is_tn, high, 1.0)
    a = (tn_low - tn_loc) / tn_scale
    b = (tn_high - tn_loc) / tn_scale
    phi_a = jnp.exp(dist.Normal(0, 1).log_prob(a))
    phi_b = jnp.exp(dist.Normal(0, 1).log_prob(b))
    Phi_a = dist.Normal(0, 1).cdf(a)
    Phi_b = dist.Normal(0, 1).cdf(b)
    tn_ev = tn_loc + tn_scale * (phi_a - phi_b) / (Phi_b - Phi_a + 1e-30)

    # Scalar
    scalar_ev = get_scalar_value(params)

    # Categorical: E[X] = sum(i * p_i) (index as value)
    probs = get_categorical_probs(params, 8)
    cat_ev = jnp.sum(probs * jnp.arange(8), axis=-1)

    # Uniform: E[X] = (low + high) / 2
    uniform_ev = (get_uniform_low(params) + get_uniform_high(params)) / 2.0

    result = jnp.where(dist_type == DistType.SCALAR, scalar_ev, 0.0)
    result = jnp.where(dist_type == DistType.NORMAL, normal_ev, result)
    result = jnp.where(dist_type == DistType.TRUNCATED_NORMAL, tn_ev, result)
    result = jnp.where(dist_type == DistType.CATEGORICAL, cat_ev, result)
    result = jnp.where(dist_type == DistType.UNIFORM, uniform_ev, result)
    return result
