"""Joint (multivariate normal) column support.

When a linear combination links two univariate normal columns, they merge
into a single JointNormal column. This stores a mean vector and covariance
matrix per row.

For JIT-friendliness, we fix the maximum dimensionality of joint columns.
"""

import jax.numpy as jnp

# Maximum dimensionality of a joint column
MAX_JOINT_DIM = 8


def make_joint_params(mean: jnp.ndarray, cov: jnp.ndarray):
    """Create joint column storage.

    Args:
        mean: (n_rows, d) mean vectors
        cov: (n_rows, d, d) covariance matrices

    Returns:
        mean_buf: (n_rows, MAX_JOINT_DIM) — padded mean
        cov_buf: (n_rows, MAX_JOINT_DIM, MAX_JOINT_DIM) — padded covariance
        dim: int — actual dimensionality
    """
    n, d = mean.shape
    mean_buf = jnp.zeros((n, MAX_JOINT_DIM))
    mean_buf = mean_buf.at[:, :d].set(mean)
    cov_buf = jnp.zeros((n, MAX_JOINT_DIM, MAX_JOINT_DIM))
    cov_buf = cov_buf.at[:, :d, :d].set(cov)
    return mean_buf, cov_buf, d


def merge_two_normals(loc_x, scale_x, loc_y, scale_y):
    """Create a 2D joint normal from two independent normals.

    Args:
        loc_x, scale_x, loc_y, scale_y: (n_rows,)

    Returns:
        mean_buf, cov_buf, dim (=2)
    """
    n = loc_x.shape[0]
    mean = jnp.stack([loc_x, loc_y], axis=-1)  # (n, 2)
    # Independent: diagonal covariance
    cov = jnp.zeros((n, 2, 2))
    cov = cov.at[:, 0, 0].set(scale_x ** 2)
    cov = cov.at[:, 1, 1].set(scale_y ** 2)
    return make_joint_params(mean, cov)


def apply_linear_combination(mean_buf, cov_buf, dim, src_idx, dst_idx, alpha):
    """Apply the operation: X_dst += alpha * X_src within the joint.

    Updates mean and covariance in-place (functionally).
    This is the key operation for building dependence.

    If X_new = X_dst + alpha * X_src, then:
        new_mean[dst] = mean[dst] + alpha * mean[src]
        new_cov[dst, :] = cov[dst, :] + alpha * cov[src, :]
        new_cov[:, dst] = cov[:, dst] + alpha * cov[:, src]
        (with the dst,dst element getting both adjustments + alpha^2 * var_src)

    Args:
        mean_buf: (n_rows, MAX_JOINT_DIM)
        cov_buf: (n_rows, MAX_JOINT_DIM, MAX_JOINT_DIM)
        dim: actual dimensionality
        src_idx: index of source variable in joint
        dst_idx: index of destination variable in joint
        alpha: scalar coefficient

    Returns:
        new_mean_buf, new_cov_buf
    """
    # Mean update
    new_mean = mean_buf.at[:, dst_idx].add(alpha * mean_buf[:, src_idx])

    # Covariance update: cov[dst, j] += alpha * cov[src, j] for all j
    new_cov = cov_buf.at[:, dst_idx, :].add(alpha * cov_buf[:, src_idx, :])
    # cov[i, dst] += alpha * cov[i, src] for all i
    new_cov = new_cov.at[:, :, dst_idx].add(alpha * cov_buf[:, :, src_idx])
    # We double-counted cov[dst, dst]: the above adds alpha*cov[src,dst] twice
    # but the correct update for var(dst) is:
    # var_new(dst) = var(dst) + 2*alpha*cov(src,dst) + alpha^2 * var(src)
    # The two .add calls give: var(dst) + alpha*cov(src,dst) + alpha*cov(dst,src)
    #                        = var(dst) + 2*alpha*cov(src,dst)  ✓
    # Plus we need: alpha^2 * var(src)
    new_cov = new_cov.at[:, dst_idx, dst_idx].add(
        alpha ** 2 * cov_buf[:, src_idx, src_idx]
    )

    return new_mean, new_cov
