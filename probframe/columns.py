"""Column types for ProbFrame.

Each column in a ProbFrame is stored as arrays of distribution parameters
in a fixed-size buffer (MAX_DIST rows for distributional, MAX_PART for particles).

We represent distributions as parameter arrays + a type tag, rather than
NumPyro distribution objects, so everything is a plain JAX pytree and
JIT-compatible.
"""

from enum import IntEnum
import jax.numpy as jnp


class DistType(IntEnum):
    """Distribution family tag for a univariate column."""
    NONE = 0          # Slot is unused / column doesn't exist for this row
    SCALAR = 1        # Deterministic scalar value
    NORMAL = 2        # Normal(loc, scale)
    TRUNCATED_NORMAL = 3  # TruncatedNormal(loc, scale, low, high)
    CATEGORICAL = 4   # Categorical over fixed set of categories
    UNIFORM = 5       # Uniform(low, high)  — params[0]=low, params[1]=high


# Maximum number of parameters we store per distribution per row.
# Normal: 2 (loc, scale)
# TruncatedNormal: 4 (loc, scale, low, high)
# Categorical: up to MAX_CATEGORIES probabilities
# We pad everything to a uniform param vector length for simplicity.
MAX_PARAMS = 8

# Maximum categories for a categorical column
MAX_CATEGORIES = 8


def make_scalar_params(value: jnp.ndarray) -> jnp.ndarray:
    """Pack a scalar value into the param vector. value: (n_rows,)."""
    n = value.shape[0]
    params = jnp.zeros((n, MAX_PARAMS))
    params = params.at[:, 0].set(value)
    return params


def make_normal_params(loc: jnp.ndarray, scale: jnp.ndarray) -> jnp.ndarray:
    """Pack Normal parameters. loc, scale: (n_rows,)."""
    n = loc.shape[0]
    params = jnp.zeros((n, MAX_PARAMS))
    params = params.at[:, 0].set(loc)
    params = params.at[:, 1].set(scale)
    return params


def make_truncnorm_params(
    loc: jnp.ndarray, scale: jnp.ndarray,
    low: jnp.ndarray, high: jnp.ndarray
) -> jnp.ndarray:
    """Pack TruncatedNormal parameters. All arrays: (n_rows,)."""
    n = loc.shape[0]
    params = jnp.zeros((n, MAX_PARAMS))
    params = params.at[:, 0].set(loc)
    params = params.at[:, 1].set(scale)
    params = params.at[:, 2].set(low)
    params = params.at[:, 3].set(high)
    return params


def make_categorical_params(probs: jnp.ndarray) -> jnp.ndarray:
    """Pack Categorical parameters. probs: (n_rows, n_categories)."""
    n, k = probs.shape
    params = jnp.zeros((n, MAX_PARAMS))
    params = params.at[:, :k].set(probs)
    return params


def get_loc(params):
    """Extract loc from Normal or TruncatedNormal params."""
    return params[:, 0]


def get_scale(params):
    """Extract scale from Normal or TruncatedNormal params."""
    return params[:, 1]


def get_low(params):
    """Extract low bound from TruncatedNormal params."""
    return params[:, 2]


def get_high(params):
    """Extract high bound from TruncatedNormal params."""
    return params[:, 3]


def get_scalar_value(params):
    """Extract scalar value."""
    return params[:, 0]


def get_categorical_probs(params, n_categories):
    """Extract categorical probabilities."""
    return params[:, :n_categories]


def make_uniform_params(low: jnp.ndarray, high: jnp.ndarray) -> jnp.ndarray:
    """Pack Uniform parameters. low, high: (n_rows,)."""
    n = low.shape[0]
    params = jnp.zeros((n, MAX_PARAMS))
    params = params.at[:, 0].set(low)
    params = params.at[:, 1].set(high)
    return params


def get_uniform_low(params):
    """Extract low bound from Uniform params."""
    return params[:, 0]


def get_uniform_high(params):
    """Extract high bound from Uniform params."""
    return params[:, 1]
