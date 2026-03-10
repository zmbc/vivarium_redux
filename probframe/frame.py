"""ProbFrame: a weighted mixture of distributional rows in a single unified buffer.

Each row has a weight and per-column distribution parameters.  A "particle"
is simply a row where every column is Scalar -- there is no separate particle
buffer.  All storage is fixed-size for JIT / lax.scan compatibility.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from numpyro import distributions as npdist
from numpyro.distributions.discrete import CategoricalProbs
from numpyro.distributions.truncated import TwoSidedTruncatedDistribution

from .columns import (
    DistType, MAX_PARAMS,
    make_normal_params, make_truncnorm_params, make_scalar_params,
    make_categorical_params, make_uniform_params,
    get_loc, get_scale,
)
from .joint import (
    MAX_JOINT_DIM, make_joint_params, merge_two_normals,
    apply_linear_combination,
)
from . import dist_ops


# --- Configuration --------------------------------------------------------

DEFAULT_MAX_ROWS = 1024


# --- State (enum column declaration) -------------------------------------

class State:
    """Declare an enum column with named states and initial probabilities.

    Keyword arguments define the states and their initial probability
    weights.  The probabilities are normalized automatically.

    Example::

        ProbFrame.create({
            'sick': State(healthy=1.0, sick=0.0),
            'alive': State(alive=1.0, dead=0.0),
        })

    A mixed initial population::

        State(healthy=0.8, sick=0.2)
    """

    def __init__(self, **kwargs):
        if len(kwargs) < 2:
            raise ValueError("State needs at least 2 labels")
        self.labels = tuple(kwargs.keys())
        self.mapping = {label: i for i, label in enumerate(self.labels)}
        total = sum(kwargs.values())
        self.probs = tuple(v / total for v in kwargs.values())


# --- Spec parsing helpers ------------------------------------------------

def _parse_spec_broadcast(spec, max_rows, col_name=None, enum_maps=None):
    """Parse a column spec into (DistType, params[max_rows, MAX_PARAMS]).

    Also returns an enum mapping dict if the spec is a State, else None.
    """
    # State enum declaration → categorical with explicit probs
    if isinstance(spec, State):
        probs = jnp.array(spec.probs, dtype=jnp.float32)
        params = make_categorical_params(
            jnp.broadcast_to(probs, (max_rows, len(probs))))
        return DistType.CATEGORICAL, params, spec.mapping

    # NumPyro distributions — check TwoSidedTruncatedDistribution (from
    # numpyro.distributions.TruncatedNormal factory) before Normal since
    # the base_dist is Normal.
    if isinstance(spec, TwoSidedTruncatedDistribution) and isinstance(spec.base_dist, npdist.Normal):
        loc = jnp.broadcast_to(jnp.asarray(spec.base_dist.loc, dtype=jnp.float32), (max_rows,))
        scale = jnp.broadcast_to(jnp.asarray(spec.base_dist.scale, dtype=jnp.float32), (max_rows,))
        low = jnp.broadcast_to(jnp.asarray(spec.low, dtype=jnp.float32), (max_rows,))
        high = jnp.broadcast_to(jnp.asarray(spec.high, dtype=jnp.float32), (max_rows,))
        params = make_truncnorm_params(loc, scale, low, high)
        return DistType.TRUNCATED_NORMAL, params, None

    if isinstance(spec, npdist.Normal):
        loc = jnp.broadcast_to(jnp.asarray(spec.loc, dtype=jnp.float32), (max_rows,))
        scale = jnp.broadcast_to(jnp.asarray(spec.scale, dtype=jnp.float32), (max_rows,))
        params = make_normal_params(loc, scale)
        return DistType.NORMAL, params, None

    if isinstance(spec, npdist.Uniform):
        lo = jnp.broadcast_to(jnp.asarray(spec.low, dtype=jnp.float32), (max_rows,))
        hi = jnp.broadcast_to(jnp.asarray(spec.high, dtype=jnp.float32), (max_rows,))
        params = make_uniform_params(lo, hi)
        return DistType.UNIFORM, params, None

    if isinstance(spec, CategoricalProbs):
        probs = jnp.asarray(spec.probs, dtype=jnp.float32)
        params = make_categorical_params(
            jnp.broadcast_to(probs, (max_rows, probs.shape[-1])))
        return DistType.CATEGORICAL, params, None

    # String label for an enum column
    if isinstance(spec, str):
        if enum_maps is None or col_name not in enum_maps:
            raise ValueError(
                f"String value '{spec}' but '{col_name}' is not an enum column")
        idx = float(enum_maps[col_name][spec])
        params = make_scalar_params(jnp.full(max_rows, idx))
        return DistType.SCALAR, params, None

    # Fallback: treat as scalar (handles int, float, jnp scalar, JAX tracers)
    val = jnp.asarray(spec, dtype=jnp.float32)
    params = make_scalar_params(jnp.broadcast_to(val, (max_rows,)))
    return DistType.SCALAR, params, None


def _parse_spec_single(spec, col_name=None, enum_maps=None):
    """Parse a column spec for a single row.

    Returns (DistType_int, params_row[MAX_PARAMS]).
    For State specs, also registers the enum mapping in *enum_maps*
    (if not already present) and returns the categorical params.
    """
    # State enum declaration → categorical with explicit probs
    if isinstance(spec, State):
        if enum_maps is not None and col_name is not None:
            if col_name not in enum_maps:
                enum_maps[col_name] = spec.mapping
        probs = jnp.array(spec.probs, dtype=jnp.float32)
        params = make_categorical_params(probs[None, :])
        return int(DistType.CATEGORICAL), params[0]

    # NumPyro distributions — check TwoSidedTruncatedDistribution before Normal
    if isinstance(spec, TwoSidedTruncatedDistribution) and isinstance(spec.base_dist, npdist.Normal):
        loc = jnp.asarray(spec.base_dist.loc, dtype=jnp.float32)
        scale = jnp.asarray(spec.base_dist.scale, dtype=jnp.float32)
        low = jnp.asarray(spec.low, dtype=jnp.float32)
        high = jnp.asarray(spec.high, dtype=jnp.float32)
        params = make_truncnorm_params(
            jnp.array([loc]), jnp.array([scale]),
            jnp.array([low]), jnp.array([high]))
        return int(DistType.TRUNCATED_NORMAL), params[0]

    if isinstance(spec, npdist.Normal):
        loc = jnp.asarray(spec.loc, dtype=jnp.float32)
        scale = jnp.asarray(spec.scale, dtype=jnp.float32)
        params = make_normal_params(jnp.array([loc]), jnp.array([scale]))
        return int(DistType.NORMAL), params[0]

    if isinstance(spec, npdist.Uniform):
        lo = jnp.asarray(spec.low, dtype=jnp.float32)
        hi = jnp.asarray(spec.high, dtype=jnp.float32)
        params = make_uniform_params(jnp.array([lo]), jnp.array([hi]))
        return int(DistType.UNIFORM), params[0]

    if isinstance(spec, CategoricalProbs):
        probs = jnp.asarray(spec.probs, dtype=jnp.float32)
        params = make_categorical_params(probs[None, :])
        return int(DistType.CATEGORICAL), params[0]

    # String label for an enum column
    if isinstance(spec, str):
        if enum_maps is None or col_name not in enum_maps:
            raise ValueError(
                f"String value '{spec}' but '{col_name}' is not an enum column")
        idx = float(enum_maps[col_name][spec])
        params = make_scalar_params(jnp.array([idx]))
        return int(DistType.SCALAR), params[0]

    # Fallback: scalar
    val = jnp.asarray(spec, dtype=jnp.float32)
    params = make_scalar_params(jnp.array([val]))
    return int(DistType.SCALAR), params[0]


# --- ProbFrame ------------------------------------------------------------

class ProbFrame:
    """A weighted mixture of rows, each storing per-column distributions.

    All storage lives in a single fixed-size buffer of ``max_rows`` slots.
    A row where every column is Scalar is what was previously called a
    "particle" -- no special treatment is needed.
    """

    def __init__(self, max_rows: int = DEFAULT_MAX_ROWS, rng_key=None):
        if rng_key is None:
            rng_key = jax.random.key(0)

        self.max_rows = max_rows
        self.rng_key = rng_key

        # Row state
        self.active = jnp.zeros(max_rows, dtype=jnp.bool_)
        self.weights = jnp.zeros(max_rows)

        # Univariate columns: {name: (dist_type, params)}
        self.columns: dict[str, tuple[jnp.ndarray, jnp.ndarray]] = {}

        # Joint columns (unchanged)
        self.joint_columns: dict[str, tuple[jnp.ndarray, jnp.ndarray, int, tuple]] = {}
        self._joint_membership: dict[str, str] = {}

        # Enum column mappings: {col_name: {label: index, ...}}
        self._enum_maps: dict[str, dict[str, int]] = {}

        # Column name registry
        self._col_names: list[str] = []

    # -- Construction ------------------------------------------------------

    def add_column(self, name: str, dist_type: DistType, params: jnp.ndarray) -> ProbFrame:
        """Add or overwrite a univariate column for ALL rows."""
        n = self.max_rows
        if params.shape[0] != n:
            raise ValueError(f"params must have {n} rows, got {params.shape[0]}")
        dtype_arr = jnp.full(n, int(dist_type), dtype=jnp.int32)
        self.columns[name] = (dtype_arr, params)
        if name not in self._col_names:
            self._col_names.append(name)
        return self

    @staticmethod
    def create(
        columns: dict | None = None,
        max_rows: int = DEFAULT_MAX_ROWS,
        rng_key=None,
        total_weight: float = 1.0,
        rows: list[tuple[float, dict]] | None = None,
    ) -> ProbFrame:
        """Create a ProbFrame with initial rows.

        Either provide ``columns`` (single row) or ``rows`` (multiple rows).

        Parameters
        ----------
        columns : dict, optional
            Column specs for a single initial row — NumPyro distributions,
            scalars, or ``State(...)``.
        total_weight : float
            Weight of the single initial row (used with ``columns``).
        rows : list of (weight, columns_dict), optional
            Multiple initial rows.  Each entry is a ``(weight, spec_dict)``
            pair where *spec_dict* has the same format as ``columns``.
        """
        if rows is not None and columns is not None:
            raise ValueError("Provide either 'columns' or 'rows', not both")
        if rows is not None:
            if len(rows) == 0:
                raise ValueError("'rows' must not be empty")
            first_weight, first_cols = rows[0]
            frame = ProbFrame.create(
                columns=first_cols, max_rows=max_rows,
                rng_key=rng_key, total_weight=first_weight,
            )
            for weight, cols in rows[1:]:
                frame = frame.add_row(weight, cols)
            return frame
        if columns is None:
            raise ValueError("Provide either 'columns' or 'rows'")

        frame = ProbFrame(max_rows=max_rows, rng_key=rng_key)
        frame.active = frame.active.at[0].set(True)
        frame.weights = frame.weights.at[0].set(total_weight)

        for name, spec in columns.items():
            dt, params, enum_map = _parse_spec_broadcast(
                spec, max_rows, col_name=name, enum_maps=frame._enum_maps)
            if enum_map is not None:
                frame._enum_maps[name] = enum_map
            frame.add_column(name, dt, params)

        return frame

    def add_row(self, weight, columns: dict) -> ProbFrame:
        """Add a single new row with the given weight and column specs.

        Column specs can be:
        - A NumPyro distribution: ``dist.Normal(0, 1)``
        - A plain scalar: ``0.0``
        - A string label for enum columns: ``'healthy'``
        - ``dist.Categorical(probs=...)``: categorical distribution

        Returns a new ProbFrame (or self if no free slot).
        """
        has_free = jnp.any(~self.active)
        idx = jnp.argmax(~self.active)  # first free slot (JAX scalar)

        result = self._copy()
        result.active = result.active.at[idx].set(
            jnp.where(has_free, True, result.active[idx]))
        result.weights = result.weights.at[idx].set(
            jnp.where(has_free, weight, result.weights[idx]))

        for name, spec in columns.items():
            dt_int, params_row = _parse_spec_single(
                spec, col_name=name, enum_maps=result._enum_maps)
            dt, params = result.columns[name]
            dt = dt.at[idx].set(jnp.where(has_free, dt_int, dt[idx]))
            params = params.at[idx].set(
                jnp.where(has_free, params_row, params[idx]))
            result.columns[name] = (dt, params)

        return result

    # -- Column access -----------------------------------------------------

    def __getitem__(self, col: str) -> jnp.ndarray:
        """Per-row values for a column.  Shape ``(max_rows,)``.

        Returns the expected value for distributional rows and the
        concrete value for scalar rows.  Inactive rows are 0.
        """
        if col in self.columns:
            dt, params = self.columns[col]
            return dist_ops.expected_value(dt, params) * self.active
        if col in self._joint_membership:
            jname = self._joint_membership[col]
            mean_buf, _, _, sub_names = self.joint_columns[jname]
            idx = sub_names.index(col)
            return mean_buf[:, idx] * self.active
        raise KeyError(f"Unknown column: {col!r}")

    def prob(self, col: str, value) -> jnp.ndarray:
        """Per-row probability that *col* equals *value*.

        Returns ``(max_rows,)`` array, zero for inactive rows.
        """
        if isinstance(value, str) and col in self._enum_maps:
            value = self._enum_maps[col][value]
        dt, params = self.columns[col]
        return dist_ops.prob_category(dt, params, int(value)) * self.active

    # -- Info --------------------------------------------------------------

    @property
    def n_active(self):
        return int(jnp.sum(self.active))

    @property
    def _n_active_jax(self):
        """Active count as a JAX scalar (no GPU sync)."""
        return jnp.sum(self.active)

    def __repr__(self):
        lines = [f"ProbFrame({self.n_active} rows, buffer={self.max_rows})"]
        active_idx = jnp.where(self.active)[0]
        for i in active_idx:
            i = int(i)
            w = float(self.weights[i])
            cols = []
            for name in self._col_names:
                if name in self.columns:
                    dt, params = self.columns[name]
                    labels = None
                    if name in self._enum_maps:
                        labels = {v: k for k, v in self._enum_maps[name].items()}
                    cols.append(
                        f"{name}={_format_dist(int(dt[i]), params[i], labels)}")
            lines.append(f"  Row {i} [w={w:.4f}]: {', '.join(cols)}")
        return "\n".join(lines)

    # -- Row mask resolution -----------------------------------------------

    def _resolve_mask(self, rows) -> jnp.ndarray:
        """Resolve a row selector to a boolean mask.

        - ``None``: all active rows
        - ``'col'``: active rows where col > 0.5
        - ``'~col'``: active rows where col <= 0.5
        """
        if rows is None:
            return self.active
        if isinstance(rows, str):
            if rows.startswith('~'):
                return self.active & (self[rows[1:]] < 0.5)
            return self.active & (self[rows] > 0.5)
        return rows & self.active

    # -- Split -------------------------------------------------------------

    def split(self, col: str, condition, dst=None, rows=None):
        """Split rows on a condition.

        For each active row, computes P(condition) and creates two
        weighted copies: one conditioned on the condition being true,
        one conditioned on it being false.  Rows entirely on one side
        are kept in place without creating a duplicate.

        If *dst* is given, stores a scalar column with 1.0 for match
        rows and 0.0 for nomatch rows, so the result stays aligned
        through subsequent operations.

        Automatic compaction keeps active rows within budget.

        Conditions:
        - A float threshold: split below/above threshold
        - A string label (enum column): split on equality
        - A tuple ``("==", idx)``: split on category
        """
        # Resolve enum labels to categorical conditions
        if isinstance(condition, str) and col in self._enum_maps:
            condition = ("==", self._enum_maps[col][condition])

        dt, params = self.columns[col]
        split_mask = self._resolve_mask(rows)

        if isinstance(condition, (int, float)):
            threshold = float(condition)
            p_match = dist_ops.prob_below(dt, params, threshold)
            dt_match, params_match = dist_ops.truncate_below(dt, params, threshold)
            dt_nomatch, params_nomatch = dist_ops.truncate_above(dt, params, threshold)
        elif isinstance(condition, tuple) and condition[0] == "==":
            category_idx = int(condition[1])
            p_match = dist_ops.prob_category(dt, params, category_idx)
            dt_match, params_match = dist_ops.condition_category_match(dt, params, category_idx)
            dt_nomatch, params_nomatch = dist_ops.condition_category_not_match(dt, params, category_idx)
        else:
            raise ValueError(f"Unknown condition: {condition}")

        # Identify rows that genuinely need duplication (0 < p < 1).
        EPS = 1e-15
        needs_dup = split_mask & (p_match > EPS) & (p_match < 1.0 - EPS)

        w_match = self.weights * p_match
        w_nomatch = self.weights * (1.0 - p_match)

        # Overflow check (no GPU sync — stays as JAX scalars)
        n_to_dup = jnp.sum(needs_dup)
        n_free = jnp.sum(~self.active)
        max_rows = self.max_rows

        def do_compact(frame):
            target = jnp.maximum(max_rows - n_to_dup - 1, max_rows // 2)
            return frame._resample(target_count=target)

        source = jax.lax.cond(
            n_to_dup > n_free, do_compact, lambda f: f, self)

        # After potential resample, recompute everything from source
        dt, params = source.columns[col]
        split_mask = source._resolve_mask(rows)
        if isinstance(condition, (int, float)):
            p_match = dist_ops.prob_below(dt, params, threshold)
            dt_match, params_match = dist_ops.truncate_below(dt, params, threshold)
            dt_nomatch, params_nomatch = dist_ops.truncate_above(dt, params, threshold)
        else:
            p_match = dist_ops.prob_category(dt, params, int(condition[1]))
            dt_match, params_match = dist_ops.condition_category_match(dt, params, int(condition[1]))
            dt_nomatch, params_nomatch = dist_ops.condition_category_not_match(dt, params, int(condition[1]))
        needs_dup = split_mask & (p_match > EPS) & (p_match < 1.0 - EPS)
        w_match = source.weights * p_match
        w_nomatch = source.weights * (1.0 - p_match)

        # Vectorized slot allocation — only for needs_dup rows
        inactive_mask = ~source.active

        active_rank = jnp.cumsum(needs_dup) * needs_dup
        inactive_rank = jnp.cumsum(inactive_mask) * inactive_mask

        rank_to_slot = jnp.zeros(self.max_rows + 1, dtype=jnp.int32)
        rank_to_slot = rank_to_slot.at[inactive_rank].set(jnp.arange(self.max_rows))
        new_slot_indices = rank_to_slot[active_rank]

        new_active = source.active.copy()
        # For needs_dup rows: original slot gets w_match, params_match
        # For purely-match/purely-nomatch rows: weight unchanged
        new_weights = jnp.where(needs_dup, w_match, source.weights)
        new_columns = {}

        for cname, (cdt, cparams) in source.columns.items():
            if cname == col:
                # Only modify parameters for rows that actually split
                m_dt = jnp.where(needs_dup, dt_match, cdt)
                m_params = jnp.where(needs_dup[:, None], params_match, cparams)
                n_dt = m_dt.at[new_slot_indices].set(
                    jnp.where(needs_dup, dt_nomatch, m_dt[new_slot_indices]))
                n_params = m_params.at[new_slot_indices].set(
                    jnp.where(needs_dup[:, None], params_nomatch, m_params[new_slot_indices]))
                new_columns[cname] = (n_dt, n_params)
            else:
                n_dt = cdt.at[new_slot_indices].set(
                    jnp.where(needs_dup, cdt, cdt[new_slot_indices]))
                n_params = cparams.at[new_slot_indices].set(
                    jnp.where(needs_dup[:, None], cparams, cparams[new_slot_indices]))
                new_columns[cname] = (n_dt, n_params)

        new_active = new_active.at[new_slot_indices].set(
            jnp.where(needs_dup, True, new_active[new_slot_indices]))
        new_weights = new_weights.at[new_slot_indices].set(
            jnp.where(needs_dup, w_nomatch, new_weights[new_slot_indices]))

        result = ProbFrame(self.max_rows, source.rng_key)
        result.active = new_active
        result.weights = new_weights
        result.columns = new_columns
        result.joint_columns = source.joint_columns.copy()
        result._joint_membership = dict(source._joint_membership)
        result._enum_maps = dict(source._enum_maps)
        result._col_names = list(source._col_names)

        # Build match/nomatch masks
        match_mask = split_mask & (p_match > EPS)
        nomatch_mask = split_mask & (p_match < 1.0 - EPS) & ~needs_dup
        nomatch_mask = nomatch_mask.at[new_slot_indices].set(
            jnp.where(needs_dup, True, nomatch_mask[new_slot_indices]))

        # Store match indicator in dst column if requested
        if dst is not None:
            indicator = jnp.where(match_mask, 1.0, 0.0)
            dt_dst = jnp.full(self.max_rows, int(DistType.SCALAR), dtype=jnp.int32)
            params_dst = make_scalar_params(indicator)
            result.columns[dst] = (dt_dst, params_dst)
            if dst not in result._col_names:
                result._col_names.append(dst)

        result = result._cleanup_zeros()

        # Auto-compact if buffer is getting full
        n_active_now = jnp.sum(result.active)

        def do_auto_compact(frame):
            return frame._resample(target_count=max_rows // 2)

        result = jax.lax.cond(
            n_active_now > max_rows * 3 // 4,
            do_auto_compact, lambda f: f, result)

        return result

    # -- Assign ------------------------------------------------------------

    def assign(self, col: str, value, rows=None) -> ProbFrame:
        """Assign a value/distribution to a column for selected rows.

        Accepts the same spec types as ``create`` and ``add_row``:
        NumPyro distributions, plain scalars, string labels (enum columns),
        or ``dist.Categorical(probs=...)``.
        """
        mask = self._resolve_mask(rows)

        dt_enum, new_params, _ = _parse_spec_broadcast(
            value, self.max_rows, col_name=col, enum_maps=self._enum_maps)
        new_dt = jnp.full(self.max_rows, int(dt_enum), dtype=jnp.int32)

        old_dt, old_params = self.columns.get(
            col, (jnp.full(self.max_rows, int(DistType.NONE), dtype=jnp.int32),
                  jnp.zeros((self.max_rows, MAX_PARAMS))))

        result = self._copy()
        result.columns[col] = (
            jnp.where(mask, new_dt, old_dt),
            jnp.where(mask[:, None], new_params, old_params))
        if col not in result._col_names:
            result._col_names.append(col)
        return result

    # -- Shift -------------------------------------------------------------

    def shift(self, col: str, c: float) -> ProbFrame:
        """Add constant c to a continuous column."""
        dt, params = self.columns[col]
        result = self._copy()
        result.columns[col] = (dt, dist_ops.shift_column(dt, params, c))
        return result

    # -- Linear combine ----------------------------------------------------

    def linear_combine(self, dst_col: str, src_col: str, alpha: float) -> ProbFrame:
        """dst_col += alpha * src_col.

        For independent univariate normals, merges into a joint normal.
        For scalar rows, just adds the values.
        """
        result = self._copy()
        dt_src, params_src = result.columns[src_col]
        dt_dst, params_dst = result.columns[dst_col]

        src_joint = result._joint_membership.get(src_col)
        dst_joint = result._joint_membership.get(dst_col)

        if src_joint is not None and src_joint == dst_joint:
            jname = src_joint
            mean_buf, cov_buf, dim, sub_names = result.joint_columns[jname]
            src_idx = sub_names.index(src_col)
            dst_idx = sub_names.index(dst_col)
            new_mean, new_cov = apply_linear_combination(
                mean_buf, cov_buf, dim, src_idx, dst_idx, alpha)
            result.joint_columns[jname] = (new_mean, new_cov, dim, sub_names)

        elif src_joint is None and dst_joint is None:
            loc_src, scale_src = get_loc(params_src), get_scale(params_src)
            loc_dst, scale_dst = get_loc(params_dst), get_scale(params_dst)
            mean_buf, cov_buf, dim = merge_two_normals(
                loc_src, scale_src, loc_dst, scale_dst)
            new_mean, new_cov = apply_linear_combination(
                mean_buf, cov_buf, dim, 0, 1, alpha)
            jname = f"_joint_{src_col}_{dst_col}"
            sub_names = (src_col, dst_col)
            result.joint_columns[jname] = (new_mean, new_cov, dim, sub_names)
            result._joint_membership[src_col] = jname
            result._joint_membership[dst_col] = jname
            none_dt = jnp.full(self.max_rows, int(DistType.NONE), dtype=jnp.int32)
            none_params = jnp.zeros((self.max_rows, MAX_PARAMS))
            result.columns[src_col] = (none_dt, none_params)
            result.columns[dst_col] = (none_dt, none_params)
        else:
            raise NotImplementedError(
                "Linear combination between variables in different joint columns "
                "is not yet supported.")

        return result

    # -- Sample column (vectorized) ----------------------------------------

    def sample_column(
        self,
        col_name: str,
        n_samples: int,
        rows=None,
    ) -> ProbFrame:
        """Draw concrete samples from a distributional column.

        For each row where the target column is non-scalar, creates
        n_samples new rows.  Each new row copies all other columns
        unchanged but sets the target column to Scalar(sample_i), with
        weight = original_weight / n_samples.  The original is deactivated.

        Fully vectorized — no GPU→CPU sync points.
        """
        dt, params = self.columns[col_name]
        mask = self._resolve_mask(rows)
        needs_mat = mask & (dt != int(DistType.SCALAR))

        n_to_mat = jnp.sum(needs_mat)
        # Branchless: if n_to_mat == 0, we still run but the write masks
        # are all False, so nothing changes.

        result = self._copy()
        key, sample_key = jax.random.split(result.rng_key)
        result.rng_key = key

        n_new = n_to_mat * n_samples
        n_free = jnp.sum(~result.active)
        max_rows = self.max_rows

        def do_compact(frame):
            target = jnp.maximum(max_rows - n_new - 1, max_rows // 4)
            return frame._resample(target_count=target, protect_mask=needs_mat)

        result = jax.lax.cond(
            n_new > n_free, do_compact, lambda f: f, result)

        # Full-buffer approach: rank the needs_mat rows, generate samples
        # for all of them in a padded buffer of size max_rows.
        mat_rank = jnp.cumsum(needs_mat) * needs_mat  # 1-based rank
        # Invert: rank → buffer index
        rank_to_idx = jnp.zeros(self.max_rows + 1, dtype=jnp.int32)
        rank_to_idx = rank_to_idx.at[mat_rank].set(jnp.arange(self.max_rows))

        # For sampling, gather source rows for up to max_rows sources × n_samples
        # We'll work with a flat array of size max_rows (capped by actual n_to_mat)
        src_indices = rank_to_idx[jnp.arange(1, self.max_rows + 1)]
        src_valid = jnp.arange(self.max_rows) < n_to_mat

        # Tile each source n_samples times: [s0,s0,s0,s1,s1,s1,...]
        tiled_src = jnp.repeat(src_indices, n_samples)
        tiled_valid = jnp.repeat(src_valid, n_samples)
        total_possible = self.max_rows * n_samples

        # Sample from source distributions
        src_dt = dt[tiled_src]
        src_params = params[tiled_src]
        all_samples = dist_ops.sample_column(
            sample_key, src_dt, src_params, total_possible)

        # Find free slots via cumsum
        free_mask = ~result.active
        free_rank = jnp.cumsum(free_mask) * free_mask
        rank_to_free = jnp.zeros(self.max_rows + 1, dtype=jnp.int32)
        rank_to_free = rank_to_free.at[free_rank].set(jnp.arange(self.max_rows))
        free_slots = rank_to_free[jnp.arange(1, total_possible + 1)]

        n_free_total = jnp.sum(free_mask)
        slot_valid = tiled_valid & (jnp.arange(total_possible) < n_free_total)

        # Source weights
        src_weights = result.weights[tiled_src]
        new_weights = src_weights / n_samples

        # Write new rows
        result.active = result.active.at[free_slots].set(
            jnp.where(slot_valid, True, result.active[free_slots]))
        result.weights = result.weights.at[free_slots].set(
            jnp.where(slot_valid, new_weights, result.weights[free_slots]))

        for cname, (cdt, cparams) in result.columns.items():
            if cname == col_name:
                scalar_dt = jnp.full(total_possible, int(DistType.SCALAR), dtype=jnp.int32)
                scalar_params = jnp.zeros((total_possible, MAX_PARAMS))
                scalar_params = scalar_params.at[:, 0].set(all_samples)
                new_cdt = cdt.at[free_slots].set(
                    jnp.where(slot_valid, scalar_dt, cdt[free_slots]))
                new_cparams = cparams.at[free_slots].set(
                    jnp.where(slot_valid[:, None], scalar_params, cparams[free_slots]))
            else:
                new_cdt = cdt.at[free_slots].set(
                    jnp.where(slot_valid, cdt[tiled_src], cdt[free_slots]))
                new_cparams = cparams.at[free_slots].set(
                    jnp.where(slot_valid[:, None], cparams[tiled_src], cparams[free_slots]))
            result.columns[cname] = (new_cdt, new_cparams)

        # Deactivate originals (branchless: needs_mat is False everywhere if nothing to mat)
        result.active = jnp.where(needs_mat, False, result.active)

        return result

    # -- Apply (nonlinear transform → stored column) -----------------------

    def apply(self, cols, fn, dst: str, n_samples: int = 5) -> "ProbFrame":
        """Apply a function to one or more columns and store the result.

        Distributional columns are first materialized via sampling.
        ``fn`` receives one per-row array per column and should return
        a per-row result, stored in *dst* as a scalar column.

        ``cols`` may be a single column name or a list of column names.
        """
        if isinstance(cols, str):
            cols = [cols]
        frame = self
        for c in cols:
            frame = frame.sample_column(c, n_samples=n_samples)
        values = fn(*[frame[c] for c in cols])
        result = frame._copy()
        dt = jnp.full(self.max_rows, int(DistType.SCALAR), dtype=jnp.int32)
        params = make_scalar_params(values)
        result.columns[dst] = (dt, params)
        if dst not in result._col_names:
            result._col_names.append(dst)
        return result

    # -- Lookup (table index) ----------------------------------------------

    def lookup(self, index_col: str, table, dst: str) -> "ProbFrame":
        """Look up values from a table using a column as index.

        For each active row, ``dst = table[int(index_col)]``.
        """
        values = self[index_col].astype(jnp.int32)
        table = jnp.asarray(table, dtype=jnp.float32)
        looked_up = table[values]

        result = self._copy()
        dt = jnp.full(self.max_rows, int(DistType.SCALAR), dtype=jnp.int32)
        params = make_scalar_params(looked_up)
        result.columns[dst] = (dt, params)
        if dst not in result._col_names:
            result._col_names.append(dst)
        return result

    # -- Choose (conditional column selection) -----------------------------

    def choose(self, col: str, mapping: dict, dst: str) -> "ProbFrame":
        """Choose values from source columns based on a state column.

        Splits by the state column so each row has a definite state,
        then copies the distribution from the corresponding source
        column into *dst*.

        Example::

            frame = frame.choose('sick', {
                'healthy': 'mort_healthy',
                'sick': 'mort_sick',
            }, dst='mort_rate')
        """
        frame = self
        for label in mapping:
            frame = frame.split(col, label)

        dt_dst = jnp.full(frame.max_rows, int(DistType.NONE), dtype=jnp.int32)
        params_dst = jnp.zeros((frame.max_rows, MAX_PARAMS))

        dt_col, params_col = frame.columns[col]
        for label, src_col in mapping.items():
            idx = frame._enum_maps[col][label]
            p = dist_ops.prob_category(dt_col, params_col, int(idx))
            is_state = frame.active & (p > 0.5)

            src_dt, src_params = frame.columns[src_col]
            dt_dst = jnp.where(is_state, src_dt, dt_dst)
            params_dst = jnp.where(is_state[:, None], src_params, params_dst)

        result = frame._copy()
        result.columns[dst] = (dt_dst, params_dst)
        if dst not in result._col_names:
            result._col_names.append(dst)
        return result

    # -- Remove state (extract weight for a category) ---------------------

    def remove(self, col: str, value) -> tuple["ProbFrame", jnp.ndarray]:
        """Remove weight associated with a state value and return it.

        For each row, computes ``P(col == value)`` and removes
        ``weight * P(col == value)`` from the row.  The column is
        renormalized to exclude the removed state.  Rows that become
        empty (all weight removed) are deactivated.

        ``value`` can be a string label (for enum columns) or a numeric
        category index.

        Returns ``(frame, total_weight_removed)``.

        Typical use: death as a transition state, then removing the dead::

            frame = frame.transition('alive', {
                'alive': {'dead': mortality_rate},
            })
            frame, deaths = frame.remove('alive', 'dead')
        """
        if isinstance(value, str) and col in self._enum_maps:
            value = self._enum_maps[col][value]

        dt, params = self.columns[col]

        # Probability of being in the target state
        p = dist_ops.prob_category(dt, params, int(value))

        # Weight removed
        removed = jnp.sum(self.weights * self.active * p)

        # Condition on NOT being in the target state
        new_dt, new_params = dist_ops.condition_category_not_match(
            dt, params, int(value))

        result = self._copy()
        result.columns[col] = (new_dt, new_params)
        result.weights = self.weights * jnp.where(
            self.active, 1.0 - p, 1.0)

        return result._cleanup_zeros(), removed

    # -- Cleanup -----------------------------------------------------------

    def _cleanup_zeros(self) -> ProbFrame:
        """Deactivate rows with zero weight."""
        result = self._copy()
        zero = result.active & (result.weights < 1e-15)
        result.active = result.active & ~zero
        result.weights = jnp.where(zero, 0.0, result.weights)
        return result

    # -- Resample (systematic, unified buffer) -----------------------------

    def _resample(self, target_count, protect_mask=None) -> ProbFrame:
        """Systematic resampling within the unified buffer.

        Resamples rows proportional to weight, targeting target_count
        output rows with equal weights.  Rows in protect_mask are kept
        as-is and not resampled.

        Fully vectorized — no GPU→CPU sync points.
        ``target_count`` may be a JAX scalar or Python int.
        """
        result = self._copy()
        key, subkey = jax.random.split(result.rng_key)
        result.rng_key = key

        if protect_mask is None:
            protect_mask = jnp.zeros(self.max_rows, dtype=jnp.bool_)

        resample_mask = result.active & ~protect_mask
        n_resample = jnp.sum(resample_mask)
        target_count = jnp.asarray(target_count, dtype=jnp.int32)

        # Full-buffer systematic resampling (works even when n_resample == 0):
        # zero-weight rows contribute zero cumulative weight and are never selected.
        resample_weights = self.weights * resample_mask
        total_w = jnp.sum(resample_weights)
        norm_w = resample_weights / (total_w + 1e-30)
        cumw = jnp.cumsum(norm_w)

        # Systematic resampling: target_count evenly-spaced probes
        u0 = jax.random.uniform(subkey) / jnp.maximum(target_count, 1)
        u = u0 + jnp.arange(self.max_rows) / jnp.maximum(target_count, 1)
        selected_orig = jnp.searchsorted(cumw, u)
        selected_orig = jnp.clip(selected_orig, 0, self.max_rows - 1)

        # Validity mask: only the first target_count entries are meaningful
        valid = jnp.arange(self.max_rows) < target_count

        # Per-source weight with gradient routing
        source_w = self.weights[selected_orig]
        counts = jnp.zeros(self.max_rows).at[selected_orig].add(valid.astype(jnp.float32))
        source_counts = jnp.maximum(counts[selected_orig], 1.0)
        per_source_weight = source_w / jax.lax.stop_gradient(source_counts)
        scale = jax.lax.stop_gradient(
            total_w / (jnp.sum(per_source_weight * valid) + 1e-30))
        per_source_weight = per_source_weight * scale

        # Deactivate all resample-able rows
        result.active = result.active & ~resample_mask
        result.weights = jnp.where(resample_mask, 0.0, result.weights)

        # Find free slots with vectorized cumsum ranking
        free_mask = ~result.active
        free_rank = jnp.cumsum(free_mask) * free_mask
        rank_to_slot = jnp.zeros(self.max_rows + 1, dtype=jnp.int32)
        rank_to_slot = rank_to_slot.at[free_rank].set(jnp.arange(self.max_rows))
        # Map each of the target_count entries to a free slot
        slots = rank_to_slot[jnp.arange(1, self.max_rows + 1)]
        # Only write valid entries; also gate on do_work to prevent ghost rows
        # when n_resample == 0 (nothing was deactivated, no new rows to create)
        do_work = n_resample > 0
        slot_valid = valid & (jnp.arange(self.max_rows) < jnp.sum(free_mask)) & do_work

        result.active = result.active.at[slots].set(
            jnp.where(slot_valid, True, result.active[slots]))
        result.weights = result.weights.at[slots].set(
            jnp.where(slot_valid, per_source_weight, result.weights[slots]))

        for cname, (cdt, cparams) in result.columns.items():
            new_cdt = cdt.at[slots].set(
                jnp.where(slot_valid, cdt[selected_orig], cdt[slots]))
            new_cparams = cparams.at[slots].set(
                jnp.where(slot_valid[:, None], cparams[selected_orig], cparams[slots]))
            result.columns[cname] = (new_cdt, new_cparams)

        return result

    # -- Capacity management -----------------------------------------------

    def manage_capacity(self, budget: int | None = None) -> ProbFrame:
        """Keep the frame within a row budget via cleanup + resampling."""
        if budget is None:
            budget = self.max_rows // 2

        result = self._cleanup_zeros()
        n_active = jnp.sum(result.active)
        target_budget = budget

        def do_resample(frame):
            return frame._resample(target_count=target_budget)

        return jax.lax.cond(n_active > budget, do_resample, lambda f: f, result)

    # -- Query -------------------------------------------------------------

    def expected(self, col: str) -> float:
        """Weighted expectation of a column across all rows."""
        total = jnp.float32(0.0)

        if col in self.columns:
            dt, params = self.columns[col]
            ev = dist_ops.expected_value(dt, params)
            total = total + jnp.sum(self.weights * self.active * ev)

        if col in self._joint_membership:
            jname = self._joint_membership[col]
            mean_buf, cov_buf, dim, sub_names = self.joint_columns[jname]
            idx = sub_names.index(col)
            ev = mean_buf[:, idx]
            total = total + jnp.sum(self.weights * self.active * ev)

        return total

    def total_weight(self) -> float:
        """Sum of all weights."""
        return jnp.sum(self.weights * self.active)

    # -- Bin index ---------------------------------------------------------

    def bin_index(self, col: str, edges, dst: str) -> "ProbFrame":
        """Split a continuous column into bins and store the bin index.

        Splits the column at each edge point (creating truncated
        distributions), then stores the bin index in *dst* as a scalar
        column.  Bin 0 is below ``edges[0]``, bin k is
        ``[edges[k-1], edges[k])``, etc.

        Returns the updated frame.
        """
        frame = self
        for edge in edges:
            frame = frame.split(col, float(edge))
        ev = frame[col]
        idx = jnp.zeros(frame.max_rows, dtype=jnp.float32)
        for k, edge in enumerate(edges):
            idx = jnp.where(ev >= edge, float(k + 1), idx)
        result = frame._copy()
        dt = jnp.full(frame.max_rows, int(DistType.SCALAR), dtype=jnp.int32)
        params = make_scalar_params(idx)
        result.columns[dst] = (dt, params)
        if dst not in result._col_names:
            result._col_names.append(dst)
        return result

    # -- State transition --------------------------------------------------

    def transition(self, col: str, rates: dict) -> "ProbFrame":
        """Apply transition probabilities to a state column.

        ``rates`` maps ``{current_state: {next_state: rate, ...}, ...}``
        where each ``rate`` is a scalar or a column name string
        referencing per-row values stored in the frame.

        Use ``lookup`` and ``choose`` to compute per-row rates from
        tables and conditioning variables before calling ``transition``.

        Examples::

            frame = frame.transition('sick', {
                'healthy': {'sick': 'inc_rate'},
                'sick': {'healthy': 'rem_rate'},
            })

            frame = frame.transition('alive', {
                'alive': {'dead': 'mort_rate'},
            })
        """
        frame = self

        # Resolve enum labels to numeric indices
        if col in frame._enum_maps:
            emap = frame._enum_maps[col]
            resolved = {}
            for from_key, targets in rates.items():
                from_idx = emap[from_key] if isinstance(from_key, str) else from_key
                resolved_targets = {}
                for to_key, rate in targets.items():
                    to_idx = emap[to_key] if isinstance(to_key, str) else to_key
                    resolved_targets[to_idx] = rate
                resolved[from_idx] = resolved_targets
            rates = resolved

        # Infer all states from the dict
        all_states = set(rates.keys())
        for targets in rates.values():
            all_states |= set(targets.keys())
        n_states = max(int(s) for s in all_states) + 1

        dt, params = frame.columns[col]

        # Build per-row transition matrix T[row, from, to]
        T = jnp.zeros((frame.max_rows, n_states, n_states))
        for i in range(n_states):
            T = T.at[:, i, i].set(1.0)
        for from_val, targets in rates.items():
            total_rate = jnp.zeros(frame.max_rows)
            for to_val, rate in targets.items():
                if isinstance(rate, str):
                    rate = frame[rate]
                r = jnp.broadcast_to(jnp.asarray(rate, dtype=jnp.float32),
                                     (frame.max_rows,))
                T = T.at[:, int(from_val), int(to_val)].set(r)
                total_rate = total_rate + r
            T = T.at[:, int(from_val), int(from_val)].set(1.0 - total_rate)

        # Current per-state probabilities (works for Scalar and Categorical)
        old_probs = jnp.stack([
            dist_ops.prob_category(dt, params, s)
            for s in range(n_states)
        ], axis=-1)

        # Matrix multiply: new_probs = old_probs @ T
        new_probs = jnp.einsum('bi,bij->bj', old_probs, T)

        new_params = make_categorical_params(new_probs)
        new_dt = jnp.full(frame.max_rows, int(DistType.CATEGORICAL), dtype=jnp.int32)
        new_dt, new_params = dist_ops.collapse_degenerate_categorical(new_dt, new_params)

        result = frame._copy()
        result.columns[col] = (
            jnp.where(frame.active, new_dt, dt),
            jnp.where(frame.active[:, None], new_params, params))
        return result

    # -- Internal ----------------------------------------------------------

    def _copy(self) -> ProbFrame:
        """Shallow copy (JAX arrays are immutable so this is safe)."""
        result = ProbFrame(self.max_rows, self.rng_key)
        result.active = self.active
        result.weights = self.weights
        result.columns = {k: (dt.copy(), p.copy()) for k, (dt, p) in self.columns.items()}
        result.joint_columns = {k: (m.copy(), c.copy(), d, n)
                                for k, (m, c, d, n) in self.joint_columns.items()}
        result._joint_membership = dict(self._joint_membership)
        result._enum_maps = dict(self._enum_maps)
        result._col_names = list(self._col_names)
        return result


    def groupby(self, col: str, n_groups: int | None = None) -> "GroupBy":
        """Group rows by a scalar column and compute per-group statistics.

        Returns a :class:`GroupBy` object supporting ``.prob()``,
        ``.expected()``, and ``.total_weight()``.

        The group keys are the distinct integer values of *col* across
        active rows.  ``n_groups`` is the number of groups found.

        If ``n_groups`` is provided, scatter-based aggregation is used
        with zero GPU→CPU sync points, assuming keys are in ``[0, n_groups)``.
        """
        dt, params = self.columns[col]
        ev = dist_ops.expected_value(dt, params)
        keys = jnp.round(ev).astype(jnp.int32)
        return GroupBy(self, keys, n_groups=n_groups)


class GroupBy:
    """Lazy per-group aggregation returned by :meth:`ProbFrame.groupby`.

    When ``n_groups`` is provided (recommended for JIT/GPU), all methods
    use scatter-based aggregation with zero sync points.  When omitted,
    ``jnp.unique`` is called once to discover groups (1 sync point).
    """

    def __init__(self, frame: ProbFrame, keys: jnp.ndarray, n_groups: int | None = None):
        self._frame = frame
        self._keys = keys
        if n_groups is not None:
            self._n_groups = n_groups
        else:
            active_keys = jnp.where(frame.active, keys, -1)
            self._unique = jnp.unique(active_keys[active_keys >= 0])
            self._n_groups = int(self._unique.shape[0])

    @property
    def n_groups(self) -> int:
        return self._n_groups

    @property
    def group_keys(self) -> jnp.ndarray:
        if hasattr(self, '_unique'):
            return self._unique
        return jnp.arange(self._n_groups)

    def prob(self, col: str, value) -> jnp.ndarray:
        """Weighted probability of *col* == *value* per group.

        Returns an array of shape ``(n_groups,)`` ordered by group key.
        Fully vectorized using scatter — no GPU→CPU sync.
        """
        p = self._frame.prob(col, value)
        w = self._frame.weights * self._frame.active
        keys = self._keys.astype(jnp.int32)
        n = self._n_groups
        num = jnp.zeros(n).at[keys].add(w * p)
        den = jnp.zeros(n).at[keys].add(w) + 1e-30
        return num / den

    def expected(self, col: str) -> jnp.ndarray:
        """Weighted expectation of *col* per group.

        Returns an array of shape ``(n_groups,)`` ordered by group key.
        """
        dt, params = self._frame.columns[col]
        ev = dist_ops.expected_value(dt, params)
        w = self._frame.weights * self._frame.active
        keys = self._keys.astype(jnp.int32)
        n = self._n_groups
        num = jnp.zeros(n).at[keys].add(w * ev)
        den = jnp.zeros(n).at[keys].add(w) + 1e-30
        return num / den

    def total_weight(self) -> jnp.ndarray:
        """Total weight per group.

        Returns an array of shape ``(n_groups,)`` ordered by group key.
        """
        w = self._frame.weights * self._frame.active
        keys = self._keys.astype(jnp.int32)
        n = self._n_groups
        return jnp.zeros(n).at[keys].add(w)


# -- Display helper --------------------------------------------------------

def _format_dist(dt_val: int, params_row: jnp.ndarray, labels=None) -> str:
    """Format a single distribution cell for display.

    ``labels`` is an optional {index: label_str} dict for enum columns.
    """
    if dt_val == DistType.NONE:
        return "---"
    elif dt_val == DistType.SCALAR:
        val = float(params_row[0])
        if labels is not None and int(val) in labels:
            return labels[int(val)]
        return f"{val:.3f}"
    elif dt_val == DistType.NORMAL:
        return f"Normal({float(params_row[0]):.2f}, {float(params_row[1]):.2f})"
    elif dt_val == DistType.TRUNCATED_NORMAL:
        return (
            f"TruncNorm({float(params_row[0]):.2f}, {float(params_row[1]):.2f}, "
            f"[{float(params_row[2]):.1f}, {float(params_row[3]):.1f}])")
    elif dt_val == DistType.CATEGORICAL:
        probs = params_row[:MAX_PARAMS]
        if labels is not None:
            parts = []
            for i, p in enumerate(probs):
                p = float(p)
                if p > 0:
                    lbl = labels.get(i, str(i))
                    parts.append(f"{lbl}={p:.2f}")
            return f"Cat({', '.join(parts)})"
        nonzero = probs[probs > 0]
        return f"Cat({', '.join(f'{float(p):.2f}' for p in nonzero)})"
    elif dt_val == DistType.UNIFORM:
        return f"Uniform({float(params_row[0]):.2f}, {float(params_row[1]):.2f})"
    return f"?({dt_val})"


# -- PyTree registration --------------------------------------------------
# Allows ProbFrame to flow through jax.jit, jax.grad, jax.lax.scan, etc.
# Leaf arrays: active, weights, rng_key, and all column (dt, params) pairs.
# Auxiliary (static) data: max_rows, column names, enum maps, joint metadata.

def _probframe_flatten(frame: ProbFrame):
    """Flatten ProbFrame into (children, aux_data) for JAX pytree."""
    children = [frame.active, frame.weights, frame.rng_key]
    col_names = list(frame._col_names)
    for name in col_names:
        dt, params = frame.columns[name]
        children.append(dt)
        children.append(params)
    aux = {
        'max_rows': frame.max_rows,
        'col_names': col_names,
        'enum_maps': frame._enum_maps,
        'joint_columns': frame.joint_columns,
        'joint_membership': frame._joint_membership,
    }
    return children, aux


def _probframe_unflatten(aux, children):
    """Unflatten (aux_data, children) back into a ProbFrame."""
    frame = ProbFrame.__new__(ProbFrame)
    frame.max_rows = aux['max_rows']
    frame.active = children[0]
    frame.weights = children[1]
    frame.rng_key = children[2]
    frame._enum_maps = dict(aux['enum_maps'])
    frame.joint_columns = dict(aux['joint_columns'])
    frame._joint_membership = dict(aux['joint_membership'])
    frame._col_names = list(aux['col_names'])
    frame.columns = {}
    for i, name in enumerate(aux['col_names']):
        dt = children[3 + 2 * i]
        params = children[3 + 2 * i + 1]
        frame.columns[name] = (dt, params)
    return frame


jax.tree_util.register_pytree_node(
    ProbFrame, _probframe_flatten, _probframe_unflatten)


# -- Simulation class ------------------------------------------------------

class Simulation:
    """High-level simulation runner wrapping ``jax.lax.scan``.

    Insulates users from JAX internals while enabling JIT compilation
    of the full time-step loop.

    Parameters
    ----------
    init_fn : callable ``() -> ProbFrame``
        Creates the initial population.
    step_fn : callable ``ProbFrame -> ProbFrame`` or ``ProbFrame -> (ProbFrame, aux)``
        Advances the population by one time step.  If a tuple is
        returned, the second element is collected across steps and
        available via :pyattr:`history` (stacked along a leading
        ``n_steps`` axis).

    Example::

        sim = Simulation(
            init_fn=lambda: ProbFrame.create(rows=..., max_rows=8192),
            step_fn=lambda frame: frame.shift('age', 0.5),
        )
        sim.run(n_steps=20)
        print(sim.population.groupby('age_bin', n_groups=10).prob('sick', 'sick'))
    """

    def __init__(self, init_fn, step_fn):
        self._init_fn = init_fn
        self._step_fn = step_fn
        self._population = None
        self._history = None

    @property
    def population(self) -> ProbFrame:
        """The current population after ``run()``."""
        if self._population is None:
            raise RuntimeError("Call run() first")
        return self._population

    @property
    def history(self):
        """Per-step auxiliary data returned by ``step_fn``, stacked.

        Returns ``None`` when ``step_fn`` returns only a ``ProbFrame``.
        """
        return self._history

    def run(self, n_steps: int) -> "Simulation":
        """Run the simulation for *n_steps* time steps.

        Uses ``jax.lax.scan`` internally so the entire loop can be
        traced by ``jax.grad`` / ``jax.jit``.

        On the first call, runs one warm-up step to discover all columns
        that ``step_fn`` creates, then pads the initial frame so the
        pytree structure is fixed across iterations.

        Returns self for chaining.
        """
        step_fn = self._step_fn

        # Warm-up: run one step to discover full column set & detect aux
        warmup_frame = self._init_fn()
        warmup_result = step_fn(warmup_frame)
        returns_aux = isinstance(warmup_result, tuple)
        frame_after = warmup_result[0] if returns_aux else warmup_result
        extra_col_names = list(frame_after._col_names)

        # Re-create a fresh frame0 (warm-up mutates in place)
        frame0 = self._init_fn()

        if set(extra_col_names) - set(frame0._col_names):
            # Pad frame0 with placeholder columns so pytree matches
            for col in extra_col_names:
                if col not in frame0.columns:
                    frame0.columns[col] = (
                        jnp.full(frame0.max_rows, int(DistType.NONE), dtype=jnp.int32),
                        jnp.zeros((frame0.max_rows, MAX_PARAMS)),
                    )
            frame0._col_names = list(extra_col_names)

        if returns_aux:
            def scan_body(carry, _):
                frame, aux = step_fn(carry)
                return frame, aux
        else:
            def scan_body(carry, _):
                return step_fn(carry), None

        self._population, self._history = jax.lax.scan(
            scan_body, frame0, None, length=n_steps,
        )
        return self
