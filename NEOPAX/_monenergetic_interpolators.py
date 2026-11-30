"""Monoenergetic interpolation kernels, sparse AD pullbacks and mode selection."""

import dataclasses
from typing import Any, Callable

import interpax
from interpax._coefs import A_BICUBIC
import jax
from jax import config, jit
import jax.numpy as jnp

from ._monoenergetic_databasee import (
    MONOENERGETIC_KIND_GENERIC,
    MONOENERGETIC_KIND_GENERIC_3D,
    MONOENERGETIC_KIND_GENERIC_LOGER_NO_R,
    MONOENERGETIC_KIND_PREPROCESSED_3D,
    MONOENERGETIC_KIND_PREPROCESSED_3D_NTSS1D_FIXED,
    MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL,
    MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL_NTSS1D,
    MONOENERGETIC_KIND_PREPROCESSED_NTSS,
    monoenergetic_database_kind,
)

config.update("jax_enable_x64", True)


from ._native_interpolation import (
    _cubic_apply,
    bicubic_channels,
    cubic1d,
    contract_scalar_queries,
    tricubic_channels,
)


def _interpolated_surfaces(indices, grid_nu, grid_Er, database):
    """Evaluate one local radial stencil without separate per-surface graphs."""
    values = jax.vmap(interpolator_nu_Er_general, in_axes=(0, None, None, None))(
        indices, grid_nu, grid_Er, database
    )
    return jnp.stack(values, axis=-1)


# Generic interpolation and its compact reverse-AD records.

@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MonoenergeticInterpolationStencil:
    """Compact selection record for one legacy ``get_Dij`` query.

    The legacy radial rule uses either three or four database surfaces.  Each
    selected bicubic surface query has support on at most four collisionality
    knots and four electric-field knots after transposing interpax's local C1
    slope construction.  Recording those discrete choices separately from
    the coefficient values is the first building block for a sparse database
    reverse boundary.
    """

    radial_indices: jax.Array
    radial_weights: jax.Array
    radial_weight_a_b_derivatives: jax.Array
    radial_active: jax.Array
    nu_upper_index: jax.Array
    nu_fraction: jax.Array
    er_upper_indices: jax.Array
    er_fractions: jax.Array
    grid_nu_internal: jax.Array
    grid_er_internal: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MonoenergeticSparseTableBar:
    """At most ``4 x 4 x 4`` coefficient updates for one scalar query."""

    radial_indices: jax.Array
    nu_indices: jax.Array
    er_indices: jax.Array
    values: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MonoenergeticSparseCoordinateBar:
    """Scalar scale bar and sparse ``Er_list`` updates for one query."""

    a_b: jax.Array
    radial_indices: jax.Array
    er_indices: jax.Array
    er_values: jax.Array


@jit
#####Interpolators, which should go to the _interpolators.py
def interpolator_nu_Er_general(index,grid_nu,grid_Er,database):
    return bicubic_channels(
        database.nu_log, database.Er_list[index],
        (database.D11_log[index], database.D13[index], database.D33[index]),
        grid_nu, grid_Er,
    )

@jit
def interpolation_small_r(grid_x, grid_nu, grid_Er, database):
    v0, v1, v2 = _interpolated_surfaces(jnp.arange(3, dtype=jnp.int32), grid_nu, grid_Er, database)
    r12, r22, r32 = database.r1**2, database.r2**2, database.r3**2
    r13, r23, r33 = database.r1**3, database.r2**3, database.r3**3
    a = ((v2-v1)/(r33-r23) - (v2-v0)/(r33-r13)) / ((r32-r22)/(r33-r23) - (r32-r12)/(r33-r13))
    b = ((v2-v1)/(r32-r22) - (v2-v0)/(r32-r12)) / ((r33-r23)/(r32-r22) - (r33-r13)/(r32-r12))
    return (v0 - r12*a - r13*b) + grid_x**2*a + grid_x**3*b

@jit
def interpolation_large_r(grid_x,grid_nu,grid_Er,database):
    hr0 = (grid_x-database.rnm2)*(grid_x-database.rnm1)/((database.rnm3-database.rnm2)*(database.rnm3-database.rnm1))
    hr1 = (grid_x-database.rnm3)*(grid_x-database.rnm1)/((database.rnm2-database.rnm3)*(database.rnm2-database.rnm1))
    hr2 = (grid_x-database.rnm3)*(grid_x-database.rnm2)/((database.rnm1-database.rnm3)*(database.rnm1-database.rnm2))
    indices = jnp.arange(database.rho.size - 3, database.rho.size, dtype=jnp.int32)
    v0, v1, v2 = _interpolated_surfaces(indices, grid_nu, grid_Er, database)
    return hr0*v0 + hr1*v1 + hr2*v2

@jit
def interpolation_mid_r(grid_x,grid_nu,grid_Er,database):
    arr=grid_x-database.rho[1:-1]*database.a_b
    index = jnp.argmax(jnp.where(arr <= 0, arr, -jnp.inf))+1
    indices = index + jnp.asarray((-2, -1, 0, 1), dtype=jnp.int32)
    ridx0, ridx1, ridx2, ridx3 = database.a_b * database.rho[indices]
    hr0 = (grid_x-ridx1)*(grid_x-ridx2)*(grid_x-ridx3)/((ridx0-ridx1)*(ridx0-ridx2)*(ridx0-ridx3))
    hr1 = (grid_x-ridx0)*(grid_x-ridx2)*(grid_x-ridx3)/((ridx1-ridx0)*(ridx1-ridx2)*(ridx1-ridx3))
    hr2 = (grid_x-ridx0)*(grid_x-ridx1)*(grid_x-ridx3)/((ridx2-ridx0)*(ridx2-ridx1)*(ridx2-ridx3))
    hr3 = (grid_x-ridx0)*(grid_x-ridx1)*(grid_x-ridx2)/((ridx3-ridx0)*(ridx3-ridx1)*(ridx3-ridx2))
    v0, v1, v2, v3 = _interpolated_surfaces(indices, grid_nu, grid_Er, database)
    return hr0*v0 + hr1*v1 + hr2*v2 + hr3*v3


    #return interpax.Interpolator3D(rho*a_b,nu_log,Er_list,D11_log,extrap=True)(grid_x,grid_nu_internal,grid_Er_internal)


@jit
@contract_scalar_queries(joint=True)
def get_Dij_3d(grid_x, grid_nu, grid_Er, database):
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    # A true 3D tensor grid cannot use database.Er_list directly because that
    # axis is radius-dependent (it stores log10(|Er|/r)). Reconstruct a common
    # log10(|Er|) axis from the first radius row and use that for the 3D query.
    grid_Er_internal = jnp.log10(jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er)))
    r_grid = database.rho * database.a_b
    r_ref = jnp.max(r_grid)
    er_raw_log_grid = database.Er_list[0, :] + jnp.log10(jnp.maximum(r_ref, 1.0e-30))
    return jnp.asarray(tricubic_channels(
        r_grid, database.nu_log, er_raw_log_grid,
        (database.D11_log, database.D13, database.D33),
        grid_x, grid_nu_internal, grid_Er_internal))

@jit
@contract_scalar_queries(joint=True)
def get_Dij(grid_x, grid_nu, grid_Er,database):
    grid_nu_internal=jnp.log10(jnp.maximum(1.e-12,grid_nu))
    safe_grid_x = jnp.where(grid_x == 0., 1., grid_x)
    grid_Er_internal=jnp.select(condlist=[grid_x<=database.low_limit_r,grid_x>database.low_limit_r],
                              choicelist=[jnp.log10(database.Er_lower_limit),jnp.log10(jnp.maximum(database.Er_lower_limit,jnp.abs(grid_Er/safe_grid_x)))],default=0)
    branch = jnp.where(grid_x < database.r1_lim, 0, jnp.where(grid_x < database.rmn2_lim, 1, 2))
    # A scalar radial query needs one closure, not all ten surface queries.
    # The discrete branch remains frozen by AD, as in the previous mask rule.
    return jax.lax.switch(
        branch, (interpolation_small_r, interpolation_mid_r, interpolation_large_r),
        grid_x, grid_nu_internal, grid_Er_internal, database,
    )


@jax.jit
def monoenergetic_interpolation_stencil(grid_x, grid_nu, grid_Er, database):
    """Record the active radial and bicubic intervals of legacy ``get_Dij``.

    This has the same piecewise radial contract as ``get_Dij`` but evaluates
    no coefficient table.  Three-point branches are zero-padded to four
    entries so batches of centre and face queries have one static shape.
    """

    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    safe_grid_x = jnp.where(
        jnp.abs(grid_x) > 0.0,
        grid_x,
        jnp.asarray(1.0, dtype=jnp.asarray(grid_x).dtype),
    )
    grid_er_internal = jnp.where(
        grid_x <= database.low_limit_r,
        jnp.log10(database.Er_lower_limit),
        jnp.log10(
            jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / safe_grid_x))
        ),
    )

    # Small-radius cubic-in-r closure, written as three linear weights.  This
    # is algebraically identical to ``interpolation_small_r`` and to the
    # established dense table transpose below.
    r12, r22, r32 = database.r1**2, database.r2**2, database.r3**2
    r13, r23, r33 = database.r1**3, database.r2**3, database.r3**3
    xr2, xr3 = grid_x**2, grid_x**3
    denom_a = (r32-r22)/(r33-r23) - (r32-r12)/(r33-r13)
    denom_b = (r33-r23)/(r32-r22) - (r33-r13)/(r32-r12)
    small_a = jnp.asarray((
        1.0/(r33-r13)/denom_a,
        -1.0/(r33-r23)/denom_a,
        (1.0/(r33-r23)-1.0/(r33-r13))/denom_a,
    ))
    small_b = jnp.asarray((
        1.0/(r32-r12)/denom_b,
        -1.0/(r32-r22)/denom_b,
        (1.0/(r32-r22)-1.0/(r32-r12))/denom_b,
    ))
    small_weights = jnp.concatenate((
        jnp.asarray((1.0, 0.0, 0.0))
        + (xr2-r12)*small_a
        + (xr3-r13)*small_b,
        jnp.zeros((1,), dtype=jnp.asarray(grid_x).dtype),
    ))
    small_indices = jnp.asarray((0, 1, 2, 2), dtype=jnp.int32)

    # Interior four-point Lagrange closure.  Preserve the legacy interval
    # selection exactly; its integer choice is intentionally not
    # differentiated.
    radial_offset = grid_x - database.rho[1:-1] * database.a_b
    mid_index = (
        jnp.argmax(jnp.where(radial_offset <= 0.0, radial_offset, -jnp.inf)) + 1
    )
    mid_indices = mid_index + jnp.asarray((-2, -1, 0, 1), dtype=jnp.int32)
    mid_radii = database.a_b * database.rho[mid_indices]
    mid_weights = jnp.asarray((
        (grid_x-mid_radii[1])*(grid_x-mid_radii[2])*(grid_x-mid_radii[3])
        / ((mid_radii[0]-mid_radii[1])*(mid_radii[0]-mid_radii[2])*(mid_radii[0]-mid_radii[3])),
        (grid_x-mid_radii[0])*(grid_x-mid_radii[2])*(grid_x-mid_radii[3])
        / ((mid_radii[1]-mid_radii[0])*(mid_radii[1]-mid_radii[2])*(mid_radii[1]-mid_radii[3])),
        (grid_x-mid_radii[0])*(grid_x-mid_radii[1])*(grid_x-mid_radii[3])
        / ((mid_radii[2]-mid_radii[0])*(mid_radii[2]-mid_radii[1])*(mid_radii[2]-mid_radii[3])),
        (grid_x-mid_radii[0])*(grid_x-mid_radii[1])*(grid_x-mid_radii[2])
        / ((mid_radii[3]-mid_radii[0])*(mid_radii[3]-mid_radii[1])*(mid_radii[3]-mid_radii[2])),
    ))

    # Edge three-point Lagrange closure.
    n_radius = database.rho.shape[0]
    large_indices = jnp.asarray(
        (n_radius - 3, n_radius - 2, n_radius - 1, n_radius - 1),
        dtype=jnp.int32,
    )
    large_radii = jnp.asarray((database.rnm3, database.rnm2, database.rnm1))
    large_weights = jnp.concatenate((jnp.asarray((
        (grid_x-large_radii[1])*(grid_x-large_radii[2])
        / ((large_radii[0]-large_radii[1])*(large_radii[0]-large_radii[2])),
        (grid_x-large_radii[0])*(grid_x-large_radii[2])
        / ((large_radii[1]-large_radii[0])*(large_radii[1]-large_radii[2])),
        (grid_x-large_radii[0])*(grid_x-large_radii[1])
        / ((large_radii[2]-large_radii[0])*(large_radii[2]-large_radii[1])),
    )), jnp.zeros((1,), dtype=jnp.asarray(grid_x).dtype)))

    radial_branch = jnp.where(
        grid_x < database.r1_lim,
        0,
        jnp.where(grid_x < database.rmn2_lim, 1, 2),
    )
    radial_indices = jnp.where(
        radial_branch == 0,
        small_indices,
        jnp.where(radial_branch == 1, mid_indices, large_indices),
    )
    radial_weights = jnp.where(
        radial_branch == 0,
        small_weights,
        jnp.where(radial_branch == 1, mid_weights, large_weights),
    )

    def _selected_radial_weights_for_scale(a_b):
        small_radii = a_b * database.rho[:3]
        sr12, sr22, sr32 = small_radii**2
        sr13, sr23, sr33 = small_radii**3
        scale_denom_a = (
            (sr32-sr22)/(sr33-sr23) - (sr32-sr12)/(sr33-sr13)
        )
        scale_denom_b = (
            (sr33-sr23)/(sr32-sr22) - (sr33-sr13)/(sr32-sr12)
        )
        scale_small_a = jnp.asarray((
            1.0/(sr33-sr13)/scale_denom_a,
            -1.0/(sr33-sr23)/scale_denom_a,
            (1.0/(sr33-sr23)-1.0/(sr33-sr13))/scale_denom_a,
        ))
        scale_small_b = jnp.asarray((
            1.0/(sr32-sr12)/scale_denom_b,
            -1.0/(sr32-sr22)/scale_denom_b,
            (1.0/(sr32-sr22)-1.0/(sr32-sr12))/scale_denom_b,
        ))
        scale_small_weights = jnp.concatenate((
            jnp.asarray((1.0, 0.0, 0.0))
            + (xr2-sr12)*scale_small_a
            + (xr3-sr13)*scale_small_b,
            jnp.zeros((1,), dtype=jnp.asarray(grid_x).dtype),
        ))

        scale_mid_radii = a_b * database.rho[mid_indices]
        scale_mid_weights = jnp.asarray((
            (grid_x-scale_mid_radii[1])*(grid_x-scale_mid_radii[2])*(grid_x-scale_mid_radii[3])
            / ((scale_mid_radii[0]-scale_mid_radii[1])*(scale_mid_radii[0]-scale_mid_radii[2])*(scale_mid_radii[0]-scale_mid_radii[3])),
            (grid_x-scale_mid_radii[0])*(grid_x-scale_mid_radii[2])*(grid_x-scale_mid_radii[3])
            / ((scale_mid_radii[1]-scale_mid_radii[0])*(scale_mid_radii[1]-scale_mid_radii[2])*(scale_mid_radii[1]-scale_mid_radii[3])),
            (grid_x-scale_mid_radii[0])*(grid_x-scale_mid_radii[1])*(grid_x-scale_mid_radii[3])
            / ((scale_mid_radii[2]-scale_mid_radii[0])*(scale_mid_radii[2]-scale_mid_radii[1])*(scale_mid_radii[2]-scale_mid_radii[3])),
            (grid_x-scale_mid_radii[0])*(grid_x-scale_mid_radii[1])*(grid_x-scale_mid_radii[2])
            / ((scale_mid_radii[3]-scale_mid_radii[0])*(scale_mid_radii[3]-scale_mid_radii[1])*(scale_mid_radii[3]-scale_mid_radii[2])),
        ))

        scale_large_radii = a_b * database.rho[-3:]
        scale_large_weights = jnp.concatenate((jnp.asarray((
            (grid_x-scale_large_radii[1])*(grid_x-scale_large_radii[2])
            / ((scale_large_radii[0]-scale_large_radii[1])*(scale_large_radii[0]-scale_large_radii[2])),
            (grid_x-scale_large_radii[0])*(grid_x-scale_large_radii[2])
            / ((scale_large_radii[1]-scale_large_radii[0])*(scale_large_radii[1]-scale_large_radii[2])),
            (grid_x-scale_large_radii[0])*(grid_x-scale_large_radii[1])
            / ((scale_large_radii[2]-scale_large_radii[0])*(scale_large_radii[2]-scale_large_radii[1])),
        )), jnp.zeros((1,), dtype=jnp.asarray(grid_x).dtype)))
        return jnp.where(
            radial_branch == 0,
            scale_small_weights,
            jnp.where(
                radial_branch == 1,
                scale_mid_weights,
                scale_large_weights,
            ),
        )

    _, radial_weight_a_b_derivatives = jax.jvp(
        _selected_radial_weights_for_scale,
        (jnp.asarray(database.a_b),),
        (jnp.ones_like(jnp.asarray(database.a_b)),),
    )
    radial_active = jnp.arange(4, dtype=jnp.int32) < jnp.where(
        radial_branch == 1, 4, 3
    )

    nu_upper_index = jnp.clip(
        jnp.searchsorted(database.nu_log, grid_nu_internal, side="right"),
        1,
        database.nu_log.shape[0] - 1,
    )
    nu_dx = (
        database.nu_log[nu_upper_index]
        - database.nu_log[nu_upper_index - 1]
    )
    nu_fraction = (grid_nu_internal - database.nu_log[nu_upper_index - 1]) * jnp.where(
        nu_dx == 0.0, 0.0, 1.0 / nu_dx
    )

    def _er_interval(surface_index):
        er_grid = jax.lax.dynamic_index_in_dim(
            database.Er_list, surface_index, axis=0, keepdims=False
        )
        upper = jnp.clip(
            jnp.searchsorted(er_grid, grid_er_internal, side="right"),
            1,
            er_grid.shape[0] - 1,
        )
        er_dx = er_grid[upper] - er_grid[upper - 1]
        fraction = (grid_er_internal - er_grid[upper - 1]) * jnp.where(
            er_dx == 0.0, 0.0, 1.0 / er_dx
        )
        return upper, fraction

    er_upper_indices, er_fractions = jax.vmap(_er_interval)(radial_indices)
    return MonoenergeticInterpolationStencil(
        radial_indices=radial_indices,
        radial_weights=radial_weights,
        radial_weight_a_b_derivatives=radial_weight_a_b_derivatives,
        radial_active=radial_active,
        nu_upper_index=nu_upper_index,
        nu_fraction=nu_fraction,
        er_upper_indices=er_upper_indices,
        er_fractions=er_fractions,
        grid_nu_internal=grid_nu_internal,
        grid_er_internal=grid_er_internal,
    )


@jax.jit
def evaluate_monoenergetic_interpolation_stencil(stencil, database):
    """Evaluate a legacy monoenergetic query from its selected stencil."""

    def _surface_value(surface_index):
        return jnp.asarray(
            interpolator_nu_Er_general(
                surface_index,
                stencil.grid_nu_internal,
                stencil.grid_er_internal,
                database,
            )
        )

    surface_values = jax.vmap(_surface_value)(stencil.radial_indices)
    weights = jnp.where(stencil.radial_active, stencil.radial_weights, 0.0)
    return jnp.einsum("r,rc->c", weights, surface_values)


def _cubic1_transpose(table_bar, knots, axis):
    """Transpose interpax's local C1 ``approx_df(..., "cubic")`` rule.

    The legacy ``Monoenergetic`` interpolation uses this exact derivative
    construction before its bicubic Hermite evaluation.  Keeping its
    transpose here makes the database-table reverse explicit: no VJP of an
    ``Interpolator2D`` (and consequently no interpolation tape) is built in
    the transport reverse sweep.
    """

    moved = jnp.moveaxis(table_bar, axis, 0)
    slope_bar = jnp.zeros_like(moved[:-1])
    slope_bar = slope_bar.at[0].add(moved[0])
    slope_bar = slope_bar.at[-1].add(moved[-1])
    interior = moved[1:-1]
    slope_bar = slope_bar.at[:-1].add(0.5 * interior)
    slope_bar = slope_bar.at[1:].add(0.5 * interior)
    inv_dx = jnp.where(jnp.diff(knots) == 0.0, 0.0, 1.0 / jnp.diff(knots))
    inv_dx = inv_dx.reshape((inv_dx.shape[0],) + (1,) * (slope_bar.ndim - 1))
    result = jnp.zeros_like(moved)
    result = result.at[:-1].add(-inv_dx * slope_bar)
    result = result.at[1:].add(inv_dx * slope_bar)
    return jnp.moveaxis(result, 0, axis)


def _monoenergetic_slice_table_bar(nu_grid, er_grid, grid_nu, grid_er, local_bar, table):
    """Exact table transpose of one legacy interpax bicubic surface query."""

    i = jnp.clip(jnp.searchsorted(nu_grid, grid_nu, side="right"), 1, nu_grid.shape[0] - 1)
    j = jnp.clip(jnp.searchsorted(er_grid, grid_er, side="right"), 1, er_grid.shape[0] - 1)
    dx = nu_grid[i] - nu_grid[i - 1]
    dy = er_grid[j] - er_grid[j - 1]
    tx = (grid_nu - nu_grid[i - 1]) * jnp.where(dx == 0.0, 0.0, 1.0 / dx)
    ty = (grid_er - er_grid[j - 1]) * jnp.where(dy == 0.0, 0.0, 1.0 / dy)

    # ``interpax.interp2d`` forms ``coef = A_BICUBIC @ F`` and then evaluates
    # ``sum_ij coef_ij [1,t,t^2,t^3]_i [1,u,u^2,u^3]_j``.  Materialize only
    # this 16-entry local linear map and scatter its transpose below.
    powers_x = jnp.asarray((1.0, tx, tx * tx, tx * tx * tx), dtype=table.dtype)
    powers_y = jnp.asarray((1.0, ty, ty * ty, ty * ty * ty), dtype=table.dtype)
    bicubic = jnp.asarray(A_BICUBIC, dtype=table.dtype)
    coefficient_basis = bicubic @ jnp.eye(16, dtype=table.dtype)
    coefficient_basis = jnp.reshape(coefficient_basis, (4, 4, 16), order="F")
    f_weights = local_bar * jnp.einsum(
        "ij,ijm->m", jnp.outer(powers_x, powers_y), coefficient_basis
    )

    def _scatter_corners(result, corner_bar):
        result = result.at[i - 1, j - 1].add(corner_bar[0])
        result = result.at[i, j - 1].add(corner_bar[1])
        result = result.at[i - 1, j].add(corner_bar[2])
        return result.at[i, j].add(corner_bar[3])

    direct_bar = _scatter_corners(jnp.zeros_like(table), f_weights[:4])
    fx_bar = _scatter_corners(jnp.zeros_like(table), dx * f_weights[4:8])
    fy_bar = _scatter_corners(jnp.zeros_like(table), dy * f_weights[8:12])
    fxy_bar = _scatter_corners(jnp.zeros_like(table), dx * dy * f_weights[12:])
    return (
        direct_bar
        + _cubic1_transpose(fx_bar, nu_grid, axis=0)
        + _cubic1_transpose(fy_bar, er_grid, axis=1)
        + _cubic1_transpose(
            _cubic1_transpose(fxy_bar, er_grid, axis=1), nu_grid, axis=0
        )
    )


def _cubic1_pair_transpose_weights(knots, upper_index):
    """Transpose C1 slopes at one interval's two endpoints into four slots."""

    inverse_spacing = jnp.where(
        jnp.diff(knots) == 0.0, 0.0, 1.0 / jnp.diff(knots)
    )

    def _lower_boundary():
        inverse_dx = inverse_spacing[0]
        return jnp.zeros((4,), dtype=knots.dtype).at[1].set(
            -inverse_dx
        ).at[2].set(inverse_dx)

    def _lower_interior():
        inverse_left = inverse_spacing[upper_index - 2]
        inverse_right = inverse_spacing[upper_index - 1]
        return jnp.asarray((
            -0.5 * inverse_left,
            0.5 * inverse_left - 0.5 * inverse_right,
            0.5 * inverse_right,
            0.0,
        ))

    def _upper_boundary():
        inverse_dx = inverse_spacing[upper_index - 1]
        return jnp.zeros((4,), dtype=knots.dtype).at[1].set(
            -inverse_dx
        ).at[2].set(inverse_dx)

    def _upper_interior():
        inverse_left = inverse_spacing[upper_index - 1]
        inverse_right = inverse_spacing[upper_index]
        return jnp.asarray((
            0.0,
            -0.5 * inverse_left,
            0.5 * inverse_left - 0.5 * inverse_right,
            0.5 * inverse_right,
        ))

    lower_weights = jax.lax.cond(
        upper_index == 1, _lower_boundary, _lower_interior
    )
    upper_weights = jax.lax.cond(
        upper_index == knots.shape[0] - 1,
        _upper_boundary,
        _upper_interior,
    )
    return jnp.stack((lower_weights, upper_weights))


def _monoenergetic_slice_sparse_table_bar(
    nu_grid,
    er_grid,
    nu_upper_index,
    er_upper_index,
    nu_fraction,
    er_fraction,
    local_bar,
    table,
):
    """Exact 4-by-4 table support of one bicubic surface transpose."""

    dx = nu_grid[nu_upper_index] - nu_grid[nu_upper_index - 1]
    dy = er_grid[er_upper_index] - er_grid[er_upper_index - 1]
    tx = nu_fraction
    ty = er_fraction
    powers_x = jnp.asarray((1.0, tx, tx * tx, tx * tx * tx), dtype=table.dtype)
    powers_y = jnp.asarray((1.0, ty, ty * ty, ty * ty * ty), dtype=table.dtype)
    bicubic = jnp.asarray(A_BICUBIC, dtype=table.dtype)
    coefficient_basis = bicubic @ jnp.eye(16, dtype=table.dtype)
    coefficient_basis = jnp.reshape(
        coefficient_basis, (4, 4, 16), order="F"
    )
    f_weights = local_bar * jnp.einsum(
        "ij,ijm->m", jnp.outer(powers_x, powers_y), coefficient_basis
    )

    def _corners(values):
        return jnp.asarray(((values[0], values[2]), (values[1], values[3])))

    direct_bar = _corners(f_weights[:4])
    fx_bar = dx * _corners(f_weights[4:8])
    fy_bar = dy * _corners(f_weights[8:12])
    fxy_bar = dx * dy * _corners(f_weights[12:])
    nu_slope_transpose = _cubic1_pair_transpose_weights(
        nu_grid, nu_upper_index
    )
    er_slope_transpose = _cubic1_pair_transpose_weights(
        er_grid, er_upper_index
    )

    result = jnp.zeros((4, 4), dtype=table.dtype)
    result = result.at[1:3, 1:3].add(direct_bar)
    result = result.at[:, 1:3].add(nu_slope_transpose.T @ fx_bar)
    result = result.at[1:3, :].add(fy_bar @ er_slope_transpose)
    return result + nu_slope_transpose.T @ fxy_bar @ er_slope_transpose


@jax.jit
def monoenergetic_interpolation_sparse_table_bar(
    stencil, local_bar, table, database
):
    """Return the nonzero local table transpose of one stencil query.

    The returned values have shape ``(4, 4, 4)``: radial slot,
    collisionality support, and electric-field support.  Invalid boundary
    padding and the fourth slot of a three-surface radial branch are exactly
    zero.  In particular, this function does not return a full database-sized
    cotangent for every scalar query.
    """

    support_offsets = jnp.asarray((-2, -1, 0, 1), dtype=jnp.int32)
    nu_raw_indices = stencil.nu_upper_index + support_offsets
    nu_active = (nu_raw_indices >= 0) & (nu_raw_indices < table.shape[1])
    nu_indices = jnp.clip(nu_raw_indices, 0, table.shape[1] - 1)

    def _surface_sparse_bar(slot):
        surface_index = stencil.radial_indices[slot]
        er_grid = jax.lax.dynamic_index_in_dim(
            database.Er_list, surface_index, axis=0, keepdims=False
        )
        surface_table = jax.lax.dynamic_index_in_dim(
            table, surface_index, axis=0, keepdims=False
        )
        values = _monoenergetic_slice_sparse_table_bar(
            database.nu_log,
            er_grid,
            stencil.nu_upper_index,
            stencil.er_upper_indices[slot],
            stencil.nu_fraction,
            stencil.er_fractions[slot],
            stencil.radial_weights[slot] * local_bar,
            surface_table,
        )
        er_raw_indices = stencil.er_upper_indices[slot] + support_offsets
        er_active = (er_raw_indices >= 0) & (
            er_raw_indices < surface_table.shape[1]
        )
        er_indices = jnp.clip(er_raw_indices, 0, surface_table.shape[1] - 1)
        active = (
            stencil.radial_active[slot]
            & nu_active[:, None]
            & er_active[None, :]
        )
        return er_indices, jnp.where(active, values, 0.0)

    er_indices, values = jax.vmap(_surface_sparse_bar)(
        jnp.arange(4, dtype=jnp.int32)
    )
    return MonoenergeticSparseTableBar(
        radial_indices=stencil.radial_indices,
        nu_indices=nu_indices,
        er_indices=er_indices,
        values=values,
    )


@jax.jit
def monoenergetic_interpolation_sparse_coordinate_bar(stencil, local_bar, database):
    """Transpose a recorded query using only its local cubic knot support."""
    offsets = jnp.arange(-2, 2, dtype=jnp.int32)
    nu_upper = stencil.nu_upper_index
    ix = jnp.clip(nu_upper + offsets, 0, database.nu_log.size - 1)
    spacing = jnp.diff(database.nu_log[ix])
    inverse = jnp.where(spacing == 0., 0., 1. / jnp.where(spacing == 0., 1., spacing))
    x_geometry = (inverse, spacing[1], stencil.nu_fraction,
                  nu_upper == 1, nu_upper == database.nu_log.size - 1)

    def surface(slot):
        radius = stencil.radial_indices[slot]
        upper = stencil.er_upper_indices[slot]
        iy = jnp.clip(upper + offsets, 0, database.Er_list.shape[1] - 1)
        knots = database.Er_list[radius, iy]
        tables = jnp.stack(tuple(table[radius, ix[:, None], iy[None, :]]
                                 for table in (database.D11_log, database.D13, database.D33)), axis=-1)
        values = _cubic_apply(tables, x_geometry)

        def coefficients(ys):
            spacing = jnp.diff(ys)
            inverse = jnp.where(spacing == 0., 0., 1. / jnp.where(spacing == 0., 1., spacing))
            width = spacing[1]
            t = (stencil.grid_er_internal - ys[1]) * inverse[1]
            geometry = inverse, width, t, upper == 1, upper == database.Er_list.shape[1] - 1
            value = _cubic_apply(values, geometry)
            return value, value

        jacobian, value = jax.jacfwd(coefficients, has_aux=True)(knots)
        raw = jnp.vdot(local_bar, value)
        bars = jnp.einsum("c,ck->k", local_bar, jacobian) * stencil.radial_weights[slot]
        active = stencil.radial_active[slot]
        return iy, jnp.where(active, bars, 0.), jnp.where(active, raw, 0.)

    indices, bars, raw = jax.vmap(surface)(jnp.arange(4, dtype=jnp.int32))
    return MonoenergeticSparseCoordinateBar(
        a_b=jnp.vdot(stencil.radial_weight_a_b_derivatives, raw),
        radial_indices=stencil.radial_indices, er_indices=indices, er_values=bars)


@jax.jit
def materialize_monoenergetic_sparse_coordinate_bar(coordinate_bar, database):
    """Scatter a compact coordinate cotangent for focused parity checks."""

    radial_indices = jnp.broadcast_to(
        coordinate_bar.radial_indices[:, None], coordinate_bar.er_values.shape
    )
    return (
        coordinate_bar.a_b,
        jnp.zeros_like(database.Er_list).at[
            radial_indices, coordinate_bar.er_indices
        ].add(coordinate_bar.er_values),
    )


@jax.jit
def materialize_monoenergetic_sparse_table_bar(sparse_bar, table):
    """Scatter one compact table cotangent into a dense table for parity."""

    radial_indices = jnp.broadcast_to(
        sparse_bar.radial_indices[:, None, None], sparse_bar.values.shape
    )
    nu_indices = jnp.broadcast_to(
        sparse_bar.nu_indices[None, :, None], sparse_bar.values.shape
    )
    er_indices = jnp.broadcast_to(
        sparse_bar.er_indices[:, None, :], sparse_bar.values.shape
    )
    return jnp.zeros_like(table).at[
        radial_indices, nu_indices, er_indices
    ].add(sparse_bar.values)


def monoenergetic_interpolation_table_bar(grid_x, grid_nu, grid_Er, local_bar, table, database):
    """Explicit transpose of legacy ``get_Dij`` for one coefficient table.

    This mirrors the primal's C1 bicubic slice interpolation and its legacy
    small/mid/large radial polynomials.  It is table-only by construction:
    the dynamic state query coordinates are treated as primal values.
    """

    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    grid_er_internal = jnp.where(
        grid_x <= database.low_limit_r,
        jnp.log10(database.Er_lower_limit),
        jnp.log10(jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / grid_x))),
    )

    def _surface_bar(surface_index, weight):
        er_values = jax.lax.dynamic_index_in_dim(database.Er_list, surface_index, axis=0, keepdims=False)
        surface_table = jax.lax.dynamic_index_in_dim(table, surface_index, axis=0, keepdims=False)
        local = _monoenergetic_slice_table_bar(
            database.nu_log, er_values, grid_nu_internal, grid_er_internal, weight * local_bar, surface_table
        )
        return jnp.zeros_like(table).at[surface_index].add(local)

    # Reproduce ``interpolation_small_r`` algebra exactly by evaluating its
    # three linear basis vectors.  This avoids a numerically different matrix
    # inverse in a transpose that is compared against the established VJP.
    r12, r22, r32 = database.r1**2, database.r2**2, database.r3**2
    r13, r23, r33 = database.r1**3, database.r2**3, database.r3**3
    xr2, xr3 = grid_x**2, grid_x**3
    denom_a = (r32-r22)/(r33-r23) - (r32-r12)/(r33-r13)
    denom_b = (r33-r23)/(r32-r22) - (r33-r13)/(r32-r12)
    small_a = jnp.asarray((
        1.0/(r33-r13)/denom_a,
        -1.0/(r33-r23)/denom_a,
        (1.0/(r33-r23)-1.0/(r33-r13))/denom_a,
    ))
    small_b = jnp.asarray((
        1.0/(r32-r12)/denom_b,
        -1.0/(r32-r22)/denom_b,
        (1.0/(r32-r22)-1.0/(r32-r12))/denom_b,
    ))
    small_weights = jnp.asarray((1.0, 0.0, 0.0)) + (xr2-r12)*small_a + (xr3-r13)*small_b

    index = jnp.argmax(jnp.where(grid_x - database.rho[1:-1] * database.a_b <= 0.0, grid_x - database.rho[1:-1] * database.a_b, -jnp.inf)) + 1
    mid_indices = index + jnp.asarray((-2, -1, 0, 1), dtype=jnp.int32)
    mid_radii = database.a_b * database.rho[mid_indices]
    mid_weights = jnp.asarray((
        (grid_x-mid_radii[1])*(grid_x-mid_radii[2])*(grid_x-mid_radii[3]) / ((mid_radii[0]-mid_radii[1])*(mid_radii[0]-mid_radii[2])*(mid_radii[0]-mid_radii[3])),
        (grid_x-mid_radii[0])*(grid_x-mid_radii[2])*(grid_x-mid_radii[3]) / ((mid_radii[1]-mid_radii[0])*(mid_radii[1]-mid_radii[2])*(mid_radii[1]-mid_radii[3])),
        (grid_x-mid_radii[0])*(grid_x-mid_radii[1])*(grid_x-mid_radii[3]) / ((mid_radii[2]-mid_radii[0])*(mid_radii[2]-mid_radii[1])*(mid_radii[2]-mid_radii[3])),
        (grid_x-mid_radii[0])*(grid_x-mid_radii[1])*(grid_x-mid_radii[2]) / ((mid_radii[3]-mid_radii[0])*(mid_radii[3]-mid_radii[1])*(mid_radii[3]-mid_radii[2])),
    ))
    large_radii = jnp.asarray((database.rnm3, database.rnm2, database.rnm1))
    large_weights = jnp.asarray((
        (grid_x-large_radii[1])*(grid_x-large_radii[2]) / ((large_radii[0]-large_radii[1])*(large_radii[0]-large_radii[2])),
        (grid_x-large_radii[0])*(grid_x-large_radii[2]) / ((large_radii[1]-large_radii[0])*(large_radii[1]-large_radii[2])),
        (grid_x-large_radii[0])*(grid_x-large_radii[1]) / ((large_radii[2]-large_radii[0])*(large_radii[2]-large_radii[1])),
    ))

    small = sum((_surface_bar(i, w) for i, w in zip((0, 1, 2), small_weights, strict=True)), jnp.zeros_like(table))
    mid = sum((_surface_bar(i, w) for i, w in zip(mid_indices, mid_weights, strict=True)), jnp.zeros_like(table))
    n_radius = table.shape[0]
    large = sum((_surface_bar(i, w) for i, w in zip((n_radius - 3, n_radius - 2, n_radius - 1), large_weights, strict=True)), jnp.zeros_like(table))
    return jnp.where(
        grid_x < database.r1_lim,
        small,
        jnp.where(grid_x < database.rmn2_lim, mid, large),
    )


@jit
@contract_scalar_queries(joint=True)
def get_Dij_loger_no_r(grid_x, grid_nu, grid_Er, database):
    xg = jnp.zeros(3)
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    grid_Er_internal = jnp.log10(jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er)))
    I = jnp.identity(3)
    array = jnp.select(
        condlist=[
            grid_x < database.r1_lim,
            (grid_x >= database.r1_lim) & (grid_x < database.rmn2_lim),
            grid_x >= database.rmn2_lim,
        ],
        choicelist=[I.at[0].get(), I.at[1].get(), I.at[2].get()],
        default=0,
    )
    xg = (
        array.at[0].get() * interpolation_small_r(grid_x, grid_nu_internal, grid_Er_internal, database)
        + array.at[1].get() * interpolation_mid_r(grid_x, grid_nu_internal, grid_Er_internal, database)
        + array.at[2].get() * interpolation_large_r(grid_x, grid_nu_internal, grid_Er_internal, database)
    )
    return xg


# Preprocessed interpolation and radial table transposes.

def _guarded_ratio(numerator, denominator, *, cutoff=1.0e-30):
    small = jnp.abs(denominator) <= cutoff
    return jnp.where(small, 0.0, numerator / jnp.where(small, 1.0, denominator))


def _clamped_interval_index(grid, value):
    last_left = grid.shape[0] - 2
    idx = jnp.searchsorted(grid, value, side="right") - 1
    return jnp.clip(idx, 0, last_left)


def _fraction(grid, idx, value):
    x0 = grid[idx]
    x1 = grid[idx + 1]
    denom = jnp.maximum(x1 - x0, 1.0e-30)
    return jnp.clip((value - x0) / denom, 0.0, 1.0)


def _clamped_interval_index_fixed(grid, value):
    left = grid[:-1]
    idx = jnp.sum(value >= left).astype(jnp.int32) - 1
    return jnp.clip(idx, 0, grid.shape[0] - 2)


def _bilinear(value00, value01, value10, value11, tx, ty):
    v0 = value00 * (1.0 - tx) + value10 * tx
    v1 = value01 * (1.0 - tx) + value11 * tx
    return v0 * (1.0 - ty) + v1 * ty


def _lagrange3(x, x0, x1, x2, y0, y1, y2):
    h0 = _guarded_ratio((x - x1) * (x - x2), (x0 - x1) * (x0 - x2), cutoff=0.0)
    h1 = _guarded_ratio((x - x0) * (x - x2), (x1 - x0) * (x1 - x2), cutoff=0.0)
    h2 = _guarded_ratio((x - x0) * (x - x1), (x2 - x0) * (x2 - x1), cutoff=0.0)
    return h0 * y0 + h1 * y1 + h2 * y2


def _surface_bilinear(table, er_grid, ir, inu, ty, grid_er_internal):
    ier = _clamped_interval_index(er_grid[ir], grid_er_internal)
    tz = _fraction(er_grid[ir], ier, grid_er_internal)
    return _bilinear(
        table[ir, inu, ier],
        table[ir, inu, ier + 1],
        table[ir, inu + 1, ier],
        table[ir, inu + 1, ier + 1],
        ty,
        tz,
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RadialPreprocessedInterpolationStencil:
    """Numeric table stencil for one radial-preprocessed database query.

    The forward interpolation is linear in the selected table values.  This
    compact record is therefore sufficient for its explicit transpose; no
    database object, generic VJP tape, or static scan-surface metadata is
    needed after the primal query.
    """

    radial_indices: jax.Array
    radial_weights: jax.Array
    nu_index: jax.Array
    nu_fraction: jax.Array
    er_indices: jax.Array
    er_fractions: jax.Array


def _lagrange3_weights(x, x0, x1, x2):
    return jnp.asarray((
        (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2)),
        (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2)),
        (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1)),
        0.0,
    ))


def _lagrange4_weights(x, x0, x1, x2, x3):
    return jnp.asarray((
        _guarded_ratio((x - x1) * (x - x2) * (x - x3), (x0 - x1) * (x0 - x2) * (x0 - x3), cutoff=0.0),
        _guarded_ratio((x - x0) * (x - x2) * (x - x3), (x1 - x0) * (x1 - x2) * (x1 - x3), cutoff=0.0),
        _guarded_ratio((x - x0) * (x - x1) * (x - x3), (x2 - x0) * (x2 - x1) * (x2 - x3), cutoff=0.0),
        _guarded_ratio((x - x0) * (x - x1) * (x - x2), (x3 - x0) * (x3 - x1) * (x3 - x2), cutoff=0.0),
    ))


@jax.jit
def radial_preprocessed_interpolation_stencil(grid_x, grid_nu, grid_Er, database):
    """Return the exact stencil used by ``get_Dij_preprocessed_3d_ntss_radius``."""

    arr = database.r_grid
    nr = arr.shape[0]
    xri = jax.lax.cond(nr == 1, lambda: arr[0], lambda: jnp.maximum(1.0e-2 * arr[0], grid_x))
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    # The magnetic-axis face has ``xri == 0`` when the scan includes rho=0.
    # The low-radius branch below deliberately returns a fixed Er floor, but
    # ``jnp.where`` evaluates its inactive division too.  Keep that inactive
    # expression finite so its reverse rule cannot inject 0*inf/NaN into the
    # a_b cotangent of a native face flux.
    er_denominator = jnp.maximum(
        jnp.abs(xri),
        jnp.maximum(jnp.asarray(database.low_limit_r, dtype=xri.dtype), 1.0e-30),
    )
    er_ratio = jnp.where(
        xri <= database.low_limit_r,
        database.Er_lower_limit,
        jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / er_denominator)),
    )
    grid_er_internal = jnp.log10(er_ratio)
    inu = _clamped_interval_index(database.nu_log, grid_nu_internal)
    ty = _fraction(database.nu_log, inu, grid_nu_internal)
    exact_mask = jnp.abs(xri - arr) <= database.del_r
    exact_idx = jnp.argmax(exact_mask.astype(jnp.int32))
    is_exact = jnp.any(exact_mask)
    nil = jnp.where(
        xri < arr[1], 0,
        jnp.where(xri >= arr[nr - 2], nr - 3, jnp.searchsorted(arr[2:nr - 1], xri, side="left")),
    )
    nil = jnp.where(is_exact, exact_idx, nil)
    radial_indices = jnp.minimum(nil + jnp.arange(4, dtype=jnp.int32), nr - 1)

    def _exact_weights():
        return jnp.asarray((1.0, 0.0, 0.0, 0.0))

    def _small_radius_weights():
        xr2, xr3 = xri * xri, xri * xri * xri
        r1, r2, r3 = arr[0], arr[1], arr[2]
        r12, r22, r32 = r1 * r1, r2 * r2, r3 * r3
        r13, r23, r33 = r1 * r12, r2 * r22, r3 * r32
        denom_a = (r32 - r22) / (r33 - r23) - (r32 - r12) / (r33 - r13)
        denom_b = (r33 - r23) / (r32 - r22) - (r33 - r13) / (r32 - r12)
        a = jnp.asarray((
            1.0 / (r33 - r13) / denom_a,
            -1.0 / (r33 - r23) / denom_a,
            (1.0 / (r33 - r23) - 1.0 / (r33 - r13)) / denom_a,
        ))
        b = jnp.asarray((
            1.0 / (r32 - r12) / denom_b,
            -1.0 / (r32 - r22) / denom_b,
            (1.0 / (r32 - r22) - 1.0 / (r32 - r12)) / denom_b,
        ))
        return jnp.concatenate((
            jnp.asarray((1.0, 0.0, 0.0)) + (xr2 - r12) * a + (xr3 - r13) * b,
            jnp.zeros((1,), dtype=xri.dtype),
        ))

    def _edge_weights():
        return _lagrange3_weights(xri, arr[nil], arr[nil + 1], arr[nil + 2])

    def _interior_weights():
        return _lagrange4_weights(xri, arr[nil], arr[nil + 1], arr[nil + 2], arr[nil + 3])

    radial_weights = jax.lax.cond(
        is_exact, _exact_weights,
        lambda: jax.lax.cond(
            xri < arr[1], _small_radius_weights,
            lambda: jax.lax.cond(xri >= arr[nr - 2], _edge_weights, _interior_weights),
        ),
    )
    er_indices = jax.vmap(
        lambda ir: _clamped_interval_index(database.Er_grid[ir], grid_er_internal)
    )(radial_indices)
    er_fractions = jax.vmap(
        lambda ir, ier: _fraction(database.Er_grid[ir], ier, grid_er_internal)
    )(radial_indices, er_indices)
    return RadialPreprocessedInterpolationStencil(
        radial_indices, radial_weights, inu, ty, er_indices, er_fractions
    )


@jax.jit
def radial_preprocessed_interpolation_table_bar(stencil, local_bar, table):
    """Explicit transpose of one radial-preprocessed table interpolation.

    ``local_bar`` is the cotangent of one scalar interpolated value (D11-log,
    D13, or D33).  Only the 16 possible radial/nu/Er table entries are
    updated.  This is the primitive that replaces a generic database-table
    VJP in the forthcoming transport reverse kernel.
    """

    result = jnp.zeros_like(table)
    nu_weights = jnp.asarray((1.0 - stencil.nu_fraction, stencil.nu_fraction))
    for radial_slot in range(4):
        er_weights = jnp.asarray((
            1.0 - stencil.er_fractions[radial_slot],
            stencil.er_fractions[radial_slot],
        ))
        for nu_offset in range(2):
            for er_offset in range(2):
                result = result.at[
                    stencil.radial_indices[radial_slot],
                    stencil.nu_index + nu_offset,
                    stencil.er_indices[radial_slot] + er_offset,
                ].add(
                    local_bar
                    * stencil.radial_weights[radial_slot]
                    * nu_weights[nu_offset]
                    * er_weights[er_offset]
                )
    return result


def _inpold_fixed12_er(x, xs, ys, gmix):
    pos = jnp.searchsorted(xs, x, side="left")

    def left_boundary():
        i1, i2, i3 = 0, 1, 2
        a0 = ys[i3] - ys[i2]
        a1 = xs[i3] - xs[i2]
        a2 = 0.5 * a1**2
        a3 = (2.0 / 3.0) * a1 * a2
        b0 = ys[i1] - ys[i2]
        b1 = xs[i1] - xs[i2]
        b2 = 0.5 * b1**2
        b3 = (2.0 / 3.0) * b1 * b2
        c0 = 0.0
        c1 = 1.0
        c2 = b1
        c3 = b1**2
        det = a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1) + a3 * (b1 * c2 - b2 * c1)
        g1 = jnp.where(jnp.abs(det) <= 1.0e-30, 0.0, (a0 * (b2 * c3 - b3 * c2) - a2 * (b0 * c3 - b3 * c0) + a3 * (b0 * c2 - b2 * c0)) / det)
        g2 = jnp.where(jnp.abs(det) <= 1.0e-30, 0.0, (a1 * (b0 * c3 - b3 * c0) - a0 * (b1 * c3 - b3 * c1) + a3 * (b1 * c0 - b0 * c1)) / det)
        g3 = jnp.where(jnp.abs(det) <= 1.0e-30, 0.0, (a1 * (b2 * c0 - b0 * c2) - a2 * (b1 * c0 - b0 * c1) + a0 * (b1 * c2 - b2 * c1)) / det)

        def x_le_i1():
            gx = xs[i1] - xs[i2]
            dy = g1 + (g2 + g3 * gx) * gx
            y1 = ys[i2] + (g1 + (0.5 * g2 + (1.0 / 3.0) * g3 * gx) * gx) * gx
            return y1 + dy * (x - xs[i1])

        def x_le_i2():
            gx = x - xs[i2]
            return ys[i2] + (g1 + (0.5 * g2 + (1.0 / 3.0) * g3 * gx) * gx) * gx

        return jax.lax.cond(x <= xs[i1], x_le_i1, x_le_i2)

    def right_or_interior():
        i3 = jnp.minimum(jnp.maximum(pos, 2), 11)
        i2 = i3 - 1
        i1 = i2 - 1
        xl = xs[i2]
        yl = ys[i2]
        a0 = ys[i3] - yl
        a1 = xs[i3] - xl
        a2 = 0.5 * a1**2
        b0 = ys[i1] - yl
        b1 = xs[i1] - xl
        b2 = 0.5 * b1**2
        det = a1 * b2 - a2 * b1
        dyl_raw = jnp.where(jnp.abs(det) <= 1.0e-30, 0.0, (a0 * b2 - b0 * a2) / det)
        dyl = jnp.where((yl - ys[i1]) * (yl - ys[i3]) >= 0.0, gmix * dyl_raw, dyl_raw)

        def interior():
            i4 = i3 + 1
            xu = xs[i3]
            yu = ys[i3]
            a0u = ys[i4] - yu
            a1u = xs[i4] - xu
            a2u = 0.5 * a1u**2
            b0u = ys[i2] - yu
            b1u = xs[i2] - xu
            b2u = 0.5 * b1u**2
            detu = a1u * b2u - a2u * b1u
            dyu_raw = jnp.where(jnp.abs(detu) <= 1.0e-30, 0.0, (a0u * b2u - b0u * a2u) / detu)
            dyu = jnp.where((yu - ys[i2]) * (yu - ys[i4]) >= 0.0, gmix * dyu_raw, dyu_raw)
            return xl, yl, dyl, xu, yu, dyu

        def right_boundary():
            i2r = i3
            i1r = i2r + 1
            i3r = i2r - 1
            a0r = ys[i3r] - ys[i2r]
            a1r = xs[i3r] - xs[i2r]
            a2r = 0.5 * a1r**2
            a3r = (2.0 / 3.0) * a1r * a2r
            b0r = ys[i1r] - ys[i2r]
            b1r = xs[i1r] - xs[i2r]
            b2r = 0.5 * b1r**2
            b3r = (2.0 / 3.0) * b1r * b2r
            c0 = 0.0
            c1 = 0.0
            c2 = 1.0
            c3 = 2.0 * b1r
            detr = a1r * (b2r * c3 - b3r * c2) - a2r * (b1r * c3 - b3r * c1) + a3r * (b1r * c2 - b2r * c1)
            g1r = jnp.where(jnp.abs(detr) <= 1.0e-30, 0.0, (a0r * (b2r * c3 - b3r * c2) - a2r * (b0r * c3 - b3r * c0) + a3r * (b0r * c2 - b2r * c0)) / detr)
            xu = xs[i2r]
            yu = ys[i2r]
            return xl, yl, dyl, xu, yu, g1r

        xl, yl, dyl2, xu, yu, dyu = jax.lax.cond(i3 < 11, interior, right_boundary)
        dx = xu - xl
        dx2 = dx**2
        dx3 = dx2 * dx
        a0c = yu - yl - dx * dyl2
        a2c = 0.5 * dx2
        a3c = (1.0 / 3.0) * dx3
        b0c = dyu - dyl2
        b2c = dx
        b3c = dx2
        detc = a2c * b3c - a3c * b2c
        g1c = dyl2
        g2c = jnp.where(jnp.abs(detc) <= 1.0e-30, 0.0, (a0c * b3c - a3c * b0c) / detc)
        g3c = jnp.where(jnp.abs(detc) <= 1.0e-30, 0.0, (a2c * b0c - a0c * b2c) / detc)
        gx = x - xl
        return yl + gx * (g1c + gx * (0.5 * g2c + (1.0 / 3.0) * g3c * gx))

    return jax.lax.cond(x < xs[2], left_boundary, right_or_interior)


def _surface_ntss1d(table, ir, inu, ty, grid_er_internal, database):
    xs = database.Er_grid_ntss1d[ir]
    n = database.er_count_ntss1d
    first = xs[0]
    last = xs[n - 1]

    def interp_row(row):
        ys = table[ir, row]
        ys_padded = jnp.pad(ys, (0, xs.shape[0] - ys.shape[0]), constant_values=0.0)
        return jnp.where(
            grid_er_internal <= first,
            ys_padded[0],
            jnp.where(
                grid_er_internal > last,
                ys_padded[n - 1],
                _inpold_fixed(grid_er_internal, xs, ys_padded, n, 0, 0.0, 1, 0.0, database.gmix_er_ntss1d),
            ),
        )

    v0 = interp_row(inu)
    v1 = interp_row(inu + 1)
    return v0 * (1.0 - ty) + v1 * ty


def _surface_ntss1d_fixed_er(table, ir, inu, ty, grid_er_internal, database):
    xs = database.Er_grid[ir]
    first = xs[0]
    last = xs[11]

    def interp_row(row):
        ys = table[ir, row]
        return jnp.where(
            grid_er_internal <= first,
            ys[0],
            jnp.where(
                grid_er_internal > last,
                ys[11],
                _inpold_fixed12_er(grid_er_internal, xs, ys, database.gmix_er_ntss1d),
            ),
        )

    v0 = interp_row(inu)
    v1 = interp_row(inu + 1)
    return v0 * (1.0 - ty) + v1 * ty


@jax.jit
@contract_scalar_queries(joint=True)
def get_Dij_preprocessed_3d(grid_x, grid_nu, grid_Er, database):
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    # ``where`` evaluates both operands under JAX.  Keep the inactive
    # grid_Er / r branch finite at the physical axis so an a_b VJP cannot
    # receive a 0 * inf contribution.
    er_denominator = jnp.maximum(
        jnp.abs(grid_x),
        jnp.maximum(jnp.asarray(database.low_limit_r, dtype=grid_x.dtype), 1.0e-30),
    )
    er_ratio = jnp.where(
        grid_x <= database.low_limit_r,
        database.Er_lower_limit,
        jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / er_denominator)),
    )
    grid_er_internal = jnp.log10(er_ratio)

    ir = _clamped_interval_index(database.r_grid, grid_x)
    inu = _clamped_interval_index(database.nu_log, grid_nu_internal)

    tx = _fraction(database.r_grid, ir, grid_x)
    ty = _fraction(database.nu_log, inu, grid_nu_internal)

    er_grid0 = database.Er_grid[ir]
    er_grid1 = database.Er_grid[ir + 1]
    ier0 = _clamped_interval_index(er_grid0, grid_er_internal)
    ier1 = _clamped_interval_index(er_grid1, grid_er_internal)
    tz0 = _fraction(er_grid0, ier0, grid_er_internal)
    tz1 = _fraction(er_grid1, ier1, grid_er_internal)

    d11_r0 = _bilinear(
        database.D11_log[ir, inu, ier0],
        database.D11_log[ir, inu, ier0 + 1],
        database.D11_log[ir, inu + 1, ier0],
        database.D11_log[ir, inu + 1, ier0 + 1],
        ty,
        tz0,
    )
    d11_r1 = _bilinear(
        database.D11_log[ir + 1, inu, ier1],
        database.D11_log[ir + 1, inu, ier1 + 1],
        database.D11_log[ir + 1, inu + 1, ier1],
        database.D11_log[ir + 1, inu + 1, ier1 + 1],
        ty,
        tz1,
    )
    d11 = d11_r0 * (1.0 - tx) + d11_r1 * tx

    d13_r0 = _bilinear(
        database.D13[ir, inu, ier0],
        database.D13[ir, inu, ier0 + 1],
        database.D13[ir, inu + 1, ier0],
        database.D13[ir, inu + 1, ier0 + 1],
        ty,
        tz0,
    )
    d13_r1 = _bilinear(
        database.D13[ir + 1, inu, ier1],
        database.D13[ir + 1, inu, ier1 + 1],
        database.D13[ir + 1, inu + 1, ier1],
        database.D13[ir + 1, inu + 1, ier1 + 1],
        ty,
        tz1,
    )
    d13 = d13_r0 * (1.0 - tx) + d13_r1 * tx

    d33_r0 = _bilinear(
        database.D33[ir, inu, ier0],
        database.D33[ir, inu, ier0 + 1],
        database.D33[ir, inu + 1, ier0],
        database.D33[ir, inu + 1, ier0 + 1],
        ty,
        tz0,
    )
    d33_r1 = _bilinear(
        database.D33[ir + 1, inu, ier1],
        database.D33[ir + 1, inu, ier1 + 1],
        database.D33[ir + 1, inu + 1, ier1],
        database.D33[ir + 1, inu + 1, ier1 + 1],
        ty,
        tz1,
    )
    d33 = d33_r0 * (1.0 - tx) + d33_r1 * tx

    return jnp.asarray([d11, d13, d33])


def _interpolate_radial_stencil(arr, xri, nil, noi, atc):
    """Apply the shared exact-node, near-axis and Lagrange radial rules."""
    nr = arr.shape[0]
    stencil_idx = jnp.minimum(nil + jnp.arange(4, dtype=jnp.int32), nr - 1)
    def exact():
        return atc[0]

    def small_r():
        xr2 = xri * xri
        xr3 = xr2 * xri
        r1 = arr[0]
        r2 = arr[1]
        r3 = arr[2]
        r12 = r1 * r1
        r22 = r2 * r2
        r32 = r3 * r3
        r13 = r1 * r12
        r23 = r2 * r22
        r33 = r3 * r32

        def comp(v0, v1, v2):
            ha = ((v2 - v1) / (r33 - r23) - (v2 - v0) / (r33 - r13)) / (
                (r32 - r22) / (r33 - r23) - (r32 - r12) / (r33 - r13)
            )
            hb = ((v2 - v1) / (r32 - r22) - (v2 - v0) / (r32 - r12)) / (
                (r33 - r23) / (r32 - r22) - (r33 - r13) / (r32 - r12)
            )
            hg = v0 - r12 * ha - r13 * hb
            return hg + xr2 * ha + xr3 * hb

        return jnp.asarray(
            [
                comp(atc[0, 0], atc[1, 0], atc[2, 0]),
                comp(atc[0, 1], atc[1, 1], atc[2, 1]),
                comp(atc[0, 2], atc[1, 2], atc[2, 2]),
            ]
        )

    def edge3():
        x0, x1, x2 = arr[stencil_idx[:3]]
        return jnp.asarray(
            [
                _lagrange3(xri, x0, x1, x2, atc[0, 0], atc[1, 0], atc[2, 0]),
                _lagrange3(xri, x0, x1, x2, atc[0, 1], atc[1, 1], atc[2, 1]),
                _lagrange3(xri, x0, x1, x2, atc[0, 2], atc[1, 2], atc[2, 2]),
            ]
        )

    def interior4():
        x0, x1, x2, x3 = arr[stencil_idx]

        def lagrange4(y0, y1, y2, y3):
            h0, h1, h2, h3 = _lagrange4_weights(xri, x0, x1, x2, x3)
            return h0 * y0 + h1 * y1 + h2 * y2 + h3 * y3

        return jnp.asarray(
            [
                lagrange4(atc[0, 0], atc[1, 0], atc[2, 0], atc[3, 0]),
                lagrange4(atc[0, 1], atc[1, 1], atc[2, 1], atc[3, 1]),
                lagrange4(atc[0, 2], atc[1, 2], atc[2, 2], atc[3, 2]),
            ]
        )

    return jax.lax.cond(
        noi == 1,
        exact,
        lambda: jax.lax.cond(
            xri < arr[1],
            small_r,
            lambda: jax.lax.cond((xri >= arr[nr - 2]) | (noi == 3), edge3, interior4),
        ),
    )


@jax.jit
@contract_scalar_queries(joint=True)
def get_Dij_preprocessed_3d_ntss_radius(grid_x, grid_nu, grid_Er, database):
    arr = database.r_grid
    nr = arr.shape[0]
    xri = jax.lax.cond(nr == 1, lambda: arr[0], lambda: jnp.maximum(1.0e-2 * arr[0], grid_x))
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    er_denominator = jnp.maximum(
        jnp.abs(xri),
        jnp.maximum(jnp.asarray(database.low_limit_r, dtype=xri.dtype), 1.0e-30),
    )
    er_ratio = jnp.where(
        xri <= database.low_limit_r,
        database.Er_lower_limit,
        jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / er_denominator)),
    )
    grid_er_internal = jnp.log10(er_ratio)

    inu = _clamped_interval_index(database.nu_log, grid_nu_internal)
    ty = _fraction(database.nu_log, inu, grid_nu_internal)

    exact_mask = jnp.abs(xri - arr) <= database.del_r
    exact_idx = jnp.argmax(exact_mask.astype(jnp.int32))
    is_exact = jnp.any(exact_mask)

    nil = jnp.where(
        xri < arr[1],
        0,
        jnp.where(
            xri >= arr[nr - 2],
            nr - 3,
            jnp.searchsorted(arr[2:nr - 1], xri, side="left"),
        ),
    )
    noi = jnp.where((xri < arr[1]) | (xri >= arr[nr - 2]), 3, 4)
    nil = jnp.where(is_exact, exact_idx, nil)
    noi = jnp.where(is_exact, 1, noi)

    stencil_idx = jnp.minimum(nil + jnp.arange(4, dtype=jnp.int32), nr - 1)

    def eval_surface(ir):
        d11 = _surface_bilinear(database.D11_log, database.Er_grid, ir, inu, ty, grid_er_internal)
        d13 = _surface_bilinear(database.D13, database.Er_grid, ir, inu, ty, grid_er_internal)
        d33 = _surface_bilinear(database.D33, database.Er_grid, ir, inu, ty, grid_er_internal)
        return jnp.asarray([d11, d13, d33])

    atc = jax.vmap(eval_surface)(stencil_idx)

    return _interpolate_radial_stencil(arr, xri, nil, noi, atc)


@jax.jit
@contract_scalar_queries(joint=True)
def get_Dij_preprocessed_3d_ntss_radius_ntss1d(grid_x, grid_nu, grid_Er, database):
    arr = database.r_grid
    nr = arr.shape[0]
    xri = jax.lax.cond(nr == 1, lambda: arr[0], lambda: jnp.maximum(1.0e-2 * arr[0], grid_x))
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    er_denominator = jnp.maximum(
        jnp.abs(xri),
        jnp.maximum(jnp.asarray(database.low_limit_r, dtype=xri.dtype), 1.0e-30),
    )
    er_ratio = jnp.where(
        xri <= database.low_limit_r,
        database.Er_lower_limit,
        jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / er_denominator)),
    )
    grid_er_internal = jnp.log10(er_ratio)

    inu = _clamped_interval_index(database.nu_log, grid_nu_internal)
    ty = _fraction(database.nu_log, inu, grid_nu_internal)

    exact_mask = jnp.abs(xri - arr) <= database.del_r
    exact_idx = jnp.argmax(exact_mask.astype(jnp.int32))
    is_exact = jnp.any(exact_mask)

    nil = jnp.where(
        xri < arr[1],
        0,
        jnp.where(
            xri >= arr[nr - 2],
            nr - 3,
            jnp.searchsorted(arr[2:nr - 1], xri, side="left"),
        ),
    )
    noi = jnp.where((xri < arr[1]) | (xri >= arr[nr - 2]), 3, 4)
    nil = jnp.where(is_exact, exact_idx, nil)
    noi = jnp.where(is_exact, 1, noi)

    stencil_idx = jnp.minimum(nil + jnp.arange(4, dtype=jnp.int32), nr - 1)

    def eval_surface(ir):
        d11 = _surface_ntss1d(database.D11_log, ir, inu, ty, grid_er_internal, database)
        d13 = _surface_ntss1d(database.D13, ir, inu, ty, grid_er_internal, database)
        d33 = _surface_ntss1d(database.D33, ir, inu, ty, grid_er_internal, database)
        return jnp.asarray([d11, d13, d33])

    atc = jax.vmap(eval_surface)(stencil_idx)

    return _interpolate_radial_stencil(arr, xri, nil, noi, atc)


@jax.jit
@contract_scalar_queries(joint=True)
def get_Dij_preprocessed_3d_ntss_radius_ntss1d_fixednu(grid_x, grid_nu, grid_Er, database):
    if database.Er_grid.shape[-1] != 12:
        raise ValueError("preprocessed_3d_ntss1d_fixed requires exactly 12 electric-field nodes")
    arr = database.r_grid
    nr = arr.shape[0]
    xri = jax.lax.cond(nr == 1, lambda: arr[0], lambda: jnp.maximum(1.0e-2 * arr[0], grid_x))
    grid_nu_internal = jnp.log10(jnp.maximum(1.0e-12, grid_nu))
    er_denominator = jnp.maximum(
        jnp.abs(xri),
        jnp.maximum(jnp.asarray(database.low_limit_r, dtype=xri.dtype), 1.0e-30),
    )
    er_ratio = jnp.where(
        xri <= database.low_limit_r,
        database.Er_lower_limit,
        jnp.maximum(database.Er_lower_limit, jnp.abs(grid_Er / er_denominator)),
    )
    grid_er_internal = jnp.log10(er_ratio)

    inu = _clamped_interval_index_fixed(database.nu_log, grid_nu_internal)
    ty = _fraction(database.nu_log, inu, grid_nu_internal)

    exact_mask = jnp.abs(xri - arr) <= database.del_r
    exact_idx = jnp.argmax(exact_mask.astype(jnp.int32))
    is_exact = jnp.any(exact_mask)

    nil = jnp.where(
        xri < arr[1],
        0,
        jnp.where(
            xri >= arr[nr - 2],
            nr - 3,
            jnp.searchsorted(arr[2:nr - 1], xri, side="left"),
        ),
    )
    noi = jnp.where((xri < arr[1]) | (xri >= arr[nr - 2]), 3, 4)
    nil = jnp.where(is_exact, exact_idx, nil)
    noi = jnp.where(is_exact, 1, noi)

    stencil_idx = jnp.minimum(nil + jnp.arange(4, dtype=jnp.int32), nr - 1)

    def eval_surface(ir):
        d11 = _surface_ntss1d_fixed_er(database.D11_log, ir, inu, ty, grid_er_internal, database)
        d13 = _surface_ntss1d_fixed_er(database.D13, ir, inu, ty, grid_er_internal, database)
        d33 = _surface_ntss1d_fixed_er(database.D33, ir, inu, ty, grid_er_internal, database)
        return jnp.asarray([d11, d13, d33])

    atc = jax.vmap(eval_surface)(stencil_idx)

    return _interpolate_radial_stencil(arr, xri, nil, noi, atc)


# NTSS grouped tables, boundary branches and analytical fits.

SEGMENT_WIDTH = 16


def _dkfttc(cmul, eps, xkn, xio, xrm, b0):
    a1 = 0.9733
    a2 = 0.3899
    a3 = 0.06778
    a4 = -1.75
    a5 = -1.75
    b2 = 1.0340
    b3 = -0.6689
    b4 = 0.6666667
    b6 = 0.3333333
    c1 = -0.9665
    c2 = 1.75
    d0 = 4.0 / 3.0
    d1 = 3.4229
    d2 = -2.5766
    d3 = -0.6039
    d4 = 2.0 / 3.0
    d5 = -1.1776
    d6 = 0.6756
    d7 = 1.8436

    aio = jnp.maximum(jnp.abs(xio), 1.0e-30)
    amul = jnp.maximum(jnp.abs(cmul), 1.0e-30)
    akn = jnp.maximum(jnp.abs(xkn), 1.0e-30)
    eps = jnp.maximum(eps, 1.0e-30)
    rmul = xrm * amul
    xkn2 = akn**2
    g1 = jnp.sqrt(akn / eps) / aio
    g2 = eps * xkn2
    g3 = eps * xkn2 * aio
    g4 = eps * aio

    db0 = a1 * g1
    gb = 1.0 / (eps**b4 * akn * aio**b6)
    db = db0 * (1.0 + b3 * (akn * eps) ** 2) / (1.0 + b2 * gb * jnp.sqrt(rmul))
    dpl = a2 * g2 / rmul
    dps = a3 * g3 / rmul**2
    dbp = (db**a4 + dpl**a4) ** (1.0 / a4)
    d31 = (dbp**a5 + dps**a5) ** (1.0 / a5)

    d11n_ps = d0 * (akn / aio) ** 2 * (1.0 + d1 * eps**3.6 * (1.0 + d2 * aio**1.6) + d3 * eps**2 * (1.0 - xkn2))
    g33n = 1.0 + d5 * (eps * akn) ** d7 + d6 * eps**3 * aio**2.5
    d33n_ps = d4 * g33n
    d11n_ps = jnp.where(cmul > 0.0, d11n_ps + d0, d11n_ps)

    gc4 = (1.0 + c1 * (eps * akn) ** c2) * g4
    d11 = (d11n_ps + d31 / gc4) * amul
    d33 = (d33n_ps - d31 * gc4) / amul

    d11 = -d11 / (b0**2)
    d31 = d31 * xio / (aio * b0)
    d33 = -d33
    d33 = jnp.where(xkn > 0.0, d33 / g33n, d33)
    return d11, d31, d33


def _dkftte(cmul, efield, eps, xkn, xio, xrm, b0):
    pi = 3.1415927
    pa1 = 3.733333
    pa2 = 1.408160
    pa3 = 0.469388
    pa4 = 0.333333
    pa5 = 2.333333
    pa7 = 1.600000
    pa8 = 0.380952
    pa9 = 0.177777
    pb1 = 1.333333

    d11, d31, d33 = _dkfttc(cmul, eps, xkn, xio, xrm, b0)
    fac = eps * xio
    fac_abs = jnp.maximum(jnp.abs(fac), 1.0e-30)
    a = jnp.abs(efield / fac_abs)

    def corrected():
        amul = jnp.maximum(jnp.abs(cmul), 1.0e-30)
        d11_cl = -pb1 * amul / (b0**2)
        d11_wo = jnp.where(cmul > 0.0, d11 - d11_cl, d11)
        b = jnp.abs(cmul * xrm / jnp.maximum(xio, 1.0e-30))
        a2 = a**2
        b2 = b**2

        val11_a = pa1 * (1.0 - pa3 / b2) / b2
        val31_a = -(pa7 - (pa8 - pa9 / b2) / b2) / b2

        val11_b = pa1 * (1.0 - (b2 - pa2) / a2) / a2
        val31_b = -(pa7 - (pa8 - b2) / a2) / a2

        xln = jnp.log(((1.0 + a) ** 2 + b2) / ((1.0 - a) ** 2 + b2))

        def atg_general():
            return (jnp.arctan((1.0 - a) / b) + jnp.arctan((1.0 + a) / b)) / b

        def atg_large_a():
            return jnp.arctan(2.0 * b / (a2 + b2 - 1.0)) / b

        atg = jax.lax.cond(
            b > 1.0e-6,
            lambda: jax.lax.cond(a > 2.0, atg_large_a, atg_general),
            lambda: jnp.where(a < 1.0, pi / jnp.maximum(b, 1.0e-30), 0.0),
        )

        val11_c = 2.0 * (pa5 + 3.0 * a2 - b2 - a * (1.0 + a2 - b2) * xln) + (
            1.0 + a2 * (2.0 + a2) - b2 * (2.0 - b2 + 6.0 * a2)
        ) * atg
        val31_c = 2.0 * (pa4 + 3.0 * a2 - b2 - a * (a2 - b2) * xln) - (
            1.0 - a2**2 + 6.0 * a2 * b2 - b2**2
        ) * atg

        region_ab = (a2 + b2 >= 16.0) & (b >= 1.0)
        region_a = a >= 4.0
        val11 = jnp.where(region_ab, val11_a, jnp.where(region_a, val11_b, val11_c))
        val31 = jnp.where(region_ab, val31_a, jnp.where(region_a, val31_b, val31_c))

        atg0 = jnp.arctan(1.0 / b) / b
        val110 = jnp.where(
            b > 4.0,
            pa1 * (1.0 - pa3 / b2) / b2,
            jnp.where(
                b < 1.0e-3,
                2.0 * pa5 + pi / jnp.maximum(b, 1.0e-30),
                2.0 * (pa5 - b2 + (1.0 - b2 * (2.0 - b2)) * atg0),
            ),
        )
        val310 = jnp.where(
            b > 4.0,
            -(pa7 - (pa8 - pa9 / b2) / b2) / b2,
            jnp.where(
                b < 1.0e-3,
                2.0 * pa4 - pi / jnp.maximum(b, 1.0e-30),
                2.0 * (pa4 - b2 - (1.0 - b2**2) * atg0),
            ),
        )

        d11_corr = d11_wo * val11 / val110
        d31_corr = d31 * val31 / val310
        eres1 = pa4 * fac_abs / jnp.maximum(b, 1.0e-30)
        d11_corr = d11_corr / (1.0 + (efield / jnp.maximum(eres1, 1.0e-30)) ** 2)
        d11_corr = jnp.where(cmul > 0.0, d11_corr + d11_cl, d11_corr)
        return d11_corr, d31_corr, d33

    return jax.lax.cond(a <= 1.0e-6, lambda: (d11, d31, d33), corrected)


def _butland4(x, x0, x1, x2, x3, y0, y1, y2, y3, gmix):
    dhl0 = (x1 - x2) / ((x0 - x1) * (x0 - x2))
    dhl1 = (2.0 * x1 - x0 - x2) / ((x1 - x0) * (x1 - x2))
    dhl2 = (x1 - x0) / ((x2 - x0) * (x2 - x1))
    dhu0 = (x2 - x3) / ((x1 - x2) * (x1 - x3))
    dhu1 = (2.0 * x2 - x1 - x3) / ((x2 - x1) * (x2 - x3))
    dhu2 = (x2 - x1) / ((x3 - x1) * (x3 - x2))
    dyl = dhl0 * y0 + dhl1 * y1 + dhl2 * y2
    dyu = dhu0 * y1 + dhu1 * y2 + dhu2 * y3
    same_sign = dyl * dyu > 0.0
    dyl = jnp.where(same_sign, dyl, gmix * dyl)
    dyu = jnp.where(same_sign, dyu, gmix * dyu)
    dx = x2 - x1
    xn = (x - x1) / dx
    ha = 3.0 * (y2 - y1) - (2.0 * dyl + dyu) * dx
    hb = -2.0 * (y2 - y1) + (dyl + dyu) * dx
    return y1 + xn * (dyl * dx + xn * (ha + xn * hb))


def _segment_arrays(xs_full, ys_full, start):
    width = min(SEGMENT_WIDTH, xs_full.shape[0])
    max_start = jnp.maximum(xs_full.shape[0] - width, 0)
    start = jnp.clip(start, 0, max_start)
    xs = jax.lax.dynamic_slice_in_dim(xs_full, start, width, axis=0)
    ys = jax.lax.dynamic_slice_in_dim(ys_full, start, width, axis=0)
    pad = SEGMENT_WIDTH - width
    xs = jnp.pad(xs, (0, pad), constant_values=jnp.inf)
    ys = jnp.pad(ys, (0, pad), constant_values=0.0)
    return xs, ys


def _inpold_fixed(x, xs, ys, n, icl, fcl, icu, fcu, fmix):
    # Padding is used only for storage/search. Keep inactive polynomial
    # branches finite when vmap evaluates both sides of a conditional.
    indices = jnp.arange(xs.shape[0])
    last = jnp.clip(n - 1, 0, xs.shape[0] - 1)
    xs = jnp.where(indices <= last, xs, xs[last] + indices - last)
    kcl = jnp.clip(icl, 0, 4)
    kcu = jnp.clip(icu, 0, 4)
    amix = jnp.clip(fmix, 0.0, 1.0)

    def case_n1():
        return ys[0]

    def case_n2():
        dy = (ys[1] - ys[0]) / (xs[1] - xs[0])
        return ys[0] + dy * (x - xs[0])

    def case_n3():
        left_ge3 = kcl >= 3
        right_ge3 = kcu >= 3
        a0 = jnp.where(left_ge3, ys[0], ys[0] - ys[1])
        a1 = jnp.where(left_ge3, 1.0, xs[0] - xs[1])
        a2 = jnp.where(left_ge3, xs[0] - xs[1], 0.5 * (xs[0] - xs[1]) ** 2)
        b0 = jnp.where(right_ge3, ys[2], ys[2] - ys[1])
        b1 = jnp.where(right_ge3, 1.0, xs[2] - xs[1])
        b2 = jnp.where(right_ge3, xs[2] - xs[1], 0.5 * (xs[2] - xs[1]) ** 2)
        det = a1 * b2 - a2 * b1
        g1 = _guarded_ratio(a0 * b2 - a2 * b0, det)
        g2 = _guarded_ratio(a1 * b0 - a0 * b1, det)

        def left():
            dy = g1 + g2 * (xs[0] - xs[1])
            return ys[0] + dy * (x - xs[0])

        def middle():
            gx = x - xs[1]
            return ys[1] + gx * (g1 + 0.5 * g2 * gx)

        def right():
            dy = g1 + g2 * (xs[2] - xs[1])
            return ys[2] + dy * (x - xs[2])

        return jax.lax.cond(x <= xs[0], left, lambda: jax.lax.cond(x <= xs[2], middle, right))

    def case_ngt3():
        width = xs.shape[0]
        n_eff = jnp.minimum(n, width)
        valid_mask = jnp.arange(width) < n_eff
        xs_mask = jnp.where(valid_mask, xs, jnp.inf)
        pos = jnp.searchsorted(xs_mask, x, side="left")

        def left_boundary():
            i1, i2, i3 = 0, 1, 2
            a0 = ys[i3] - ys[i2]
            a1 = xs[i3] - xs[i2]
            a2 = 0.5 * a1**2
            a3 = (2.0 / 3.0) * a1 * a2
            use_low_bc = kcl <= 2
            b0 = jnp.where(use_low_bc, ys[i1] - ys[i2], ys[i1])
            b1 = jnp.where(use_low_bc, xs[i1] - xs[i2], 1.0)
            b2 = jnp.where(use_low_bc, 0.5 * b1**2, xs[i1] - xs[i2])
            b3 = jnp.where(use_low_bc, (2.0 / 3.0) * b1 * b2, b2**2)

            def bc_vals():
                c0 = jnp.where(kcl == 0, fcl, jnp.where(kcl <= 2, fcl, fcl))
                c1 = jnp.where(kcl == 0, 1.0, 0.0)
                c2 = jnp.where(kcl == 0, b1, jnp.where(kcl == 1, 1.0, jnp.where(kcl == 2, 0.0, 1.0)))
                c3 = jnp.where(kcl == 0, b1**2, jnp.where(kcl == 1, 2.0 * b1, jnp.where(kcl == 2, 2.0, jnp.where(kcl == 3, 2.0 * b2, 2.0))))
                return c0, c1, c2, c3

            c0, c1, c2, c3 = bc_vals()
            det = a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1) + a3 * (b1 * c2 - b2 * c1)
            g1 = _guarded_ratio(a0 * (b2 * c3 - b3 * c2) - a2 * (b0 * c3 - b3 * c0) + a3 * (b0 * c2 - b2 * c0), det)
            g2 = _guarded_ratio(a1 * (b0 * c3 - b3 * c0) - a0 * (b1 * c3 - b3 * c1) + a3 * (b1 * c0 - b0 * c1), det)
            g3 = _guarded_ratio(a1 * (b2 * c0 - b0 * c2) - a2 * (b1 * c0 - b0 * c1) + a0 * (b1 * c2 - b2 * c1), det)

            def x_le_i1():
                gx = xs[i1] - xs[i2]
                dy = g1 + (g2 + g3 * gx) * gx
                y1 = ys[i2] + (g1 + (0.5 * g2 + (1.0 / 3.0) * g3 * gx) * gx) * gx
                return y1 + dy * (x - xs[i1])

            def x_le_i2():
                gx = x - xs[i2]
                return ys[i2] + (g1 + (0.5 * g2 + (1.0 / 3.0) * g3 * gx) * gx) * gx

            return jax.lax.cond(x <= xs[i1], x_le_i1, x_le_i2)

        def right_or_interior():
            i3 = jnp.minimum(jnp.maximum(pos, 2), n_eff - 1)
            i2 = i3 - 1
            i1 = i2 - 1
            xl = xs[i2]
            yl = ys[i2]
            a0 = ys[i3] - yl
            a1 = xs[i3] - xl
            a2 = 0.5 * a1**2
            b0 = ys[i1] - yl
            b1 = xs[i1] - xl
            b2 = 0.5 * b1**2
            det = a1 * b2 - a2 * b1
            dyl_raw = _guarded_ratio(a0 * b2 - b0 * a2, det)
            dyl = jnp.where((yl - ys[i1]) * (yl - ys[i3]) >= 0.0, amix * dyl_raw, dyl_raw)

            def interior():
                i4 = i3 + 1
                xu = xs[i3]
                yu = ys[i3]
                a0u = ys[i4] - yu
                a1u = xs[i4] - xu
                a2u = 0.5 * a1u**2
                b0u = ys[i2] - yu
                b1u = xs[i2] - xu
                b2u = 0.5 * b1u**2
                detu = a1u * b2u - a2u * b1u
                dyu_raw = _guarded_ratio(a0u * b2u - b0u * a2u, detu)
                dyu = jnp.where((yu - ys[i2]) * (yu - ys[i4]) >= 0.0, amix * dyu_raw, dyu_raw)
                return xl, yl, dyl, xu, yu, dyu

            def right_boundary():
                i2r = jnp.minimum(n_eff - 2, i3)
                i1r = i2r + 1
                i3r = i2r - 1
                a0r = ys[i3r] - ys[i2r]
                a1r = xs[i3r] - xs[i2r]
                a2r = 0.5 * a1r**2
                a3r = (2.0 / 3.0) * a1r * a2r
                use_up_bc = kcu <= 2
                b0r = jnp.where(use_up_bc, ys[i1r] - ys[i2r], ys[i1r])
                b1r = jnp.where(use_up_bc, xs[i1r] - xs[i2r], 1.0)
                b2r = jnp.where(use_up_bc, 0.5 * b1r**2, xs[i1r] - xs[i2r])
                b3r = jnp.where(use_up_bc, (2.0 / 3.0) * b1r * b2r, b2r**2)
                c0 = fcu
                c1 = jnp.where(kcu == 0, 1.0, 0.0)
                c2 = jnp.where(kcu == 0, b1r, jnp.where(kcu == 1, 1.0, jnp.where(kcu == 2, 0.0, 1.0)))
                c3 = jnp.where(kcu == 0, b1r**2, jnp.where(kcu == 1, 2.0 * b1r, jnp.where(kcu == 2, 2.0, jnp.where(kcu == 3, 2.0 * b2r, 2.0))))
                detr = a1r * (b2r * c3 - b3r * c2) - a2r * (b1r * c3 - b3r * c1) + a3r * (b1r * c2 - b2r * c1)
                g1r = _guarded_ratio(a0r * (b2r * c3 - b3r * c2) - a2r * (b0r * c3 - b3r * c0) + a3r * (b0r * c2 - b2r * c0), detr)
                xu = xs[i2r]
                yu = ys[i2r]
                return xl, yl, dyl, xu, yu, g1r

            xl, yl, dyl2, xu, yu, dyu = jax.lax.cond(i3 < n_eff - 1, interior, right_boundary)
            dx = xu - xl
            dx2 = dx**2
            dx3 = dx2 * dx
            a0c = yu - yl - dx * dyl2
            a2c = 0.5 * dx2
            a3c = (1.0 / 3.0) * dx3
            b0c = dyu - dyl2
            b2c = dx
            b3c = dx2
            detc = a2c * b3c - a3c * b2c
            g1c = dyl2
            g2c = _guarded_ratio(a0c * b3c - a3c * b0c, detc)
            g3c = _guarded_ratio(a2c * b0c - a0c * b2c, detc)
            gx = x - xl
            return yl + gx * (g1c + gx * (0.5 * g2c + (1.0 / 3.0) * g3c * gx))

        return jax.lax.cond(x < xs[2], left_boundary, right_or_interior)

    return jax.lax.cond(n <= 1, case_n1, lambda: jax.lax.cond(n == 2, case_n2, lambda: jax.lax.cond(n == 3, case_n3, case_ngt3)))


def _inpold_segment(x, xs_full, ys_full, start, count, icl, fcl, icu, fcu, fmix):
    xs, ys = _segment_arrays(xs_full, ys_full, start)
    local_count = jnp.minimum(count, xs.shape[0])
    return _inpold_fixed(x, xs, ys, local_count, icl, fcl, icu, fcu, fmix)


def _eval_group(ir, ic, xer, db, aref_full, ag11_full, ag13_full, ag33_full):
    start = db.inulr[ir, ic]
    n = db.inugr[ir, ic] - start + 1
    first = aref_full[start]
    last = aref_full[start + n - 1]
    x11 = jnp.where(
        xer <= first,
        ag11_full[start],
        jnp.where(xer > last, db.x11_l, _inpold_segment(xer, aref_full, ag11_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er)),
    )
    x13 = jnp.where(
        xer <= first,
        ag13_full[start],
        jnp.where(xer > last, db.x13_l, _inpold_segment(xer, aref_full, ag13_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er)),
    )
    x33 = jnp.where(
        xer <= first,
        ag33_full[start],
        jnp.where(xer > last, ag33_full[start + n - 1], _inpold_segment(xer, aref_full, ag33_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er)),
    )
    return jnp.asarray([x11, x13, x33])


def _eval_zero_field_node(ir, xnu, db, xs0, g110, g130, g330, icu0, lc_fit, ag11_0_fit):
    last0 = icu0 - 1
    high = jnp.asarray([g110[last0] - xs0[last0] + xnu, db.x13_l, g330[last0]])
    low_g11 = jnp.where(
        lc_fit & (ag11_0_fit < 0.0),
        g110[0] - xs0[0] + xnu,
        g110[0] + xs0[0] - xnu,
    )
    low = jnp.asarray([low_g11, g130[0], g330[0]])
    fc_l = jnp.where(lc_fit & (ag11_0_fit < 0.0), 1.0, -1.0)
    mid = jnp.asarray(
        [
            _inpold_segment(xnu, xs0, g110, 0, icu0, 0, fc_l, 0, 1.0, db.gmix_nu),
            _inpold_segment(xnu, xs0, g130, 0, icu0, 1, 0.0, 1, 0.0, db.gmix_nu),
            _inpold_segment(xnu, xs0, g330, 0, icu0, 0, 0.0, 0, 0.0, db.gmix_nu),
        ]
    )
    return jnp.where(xnu > xs0[last0], high, jnp.where(xnu < xs0[0], low, mid))


def _eval_low_branch(ir, xnu, xer, efield, db, avgs_full, aref_full, ag11_full, ag13_full, ag33_full, lc_fit, ag11_0_fit, ag11_sq_fit, aefld_u_fit, aex_er_fit):
    start = db.inulr[ir, 0]
    n = db.inugr[ir, 0] - start + 1
    last = aref_full[start + n - 1]
    xer_h = (avgs_full[0] - xnu) / 3.0 + xer

    def old_sqrt_nu():
        return jnp.where(
            xer_h > last,
            db.x11_l,
            _inpold_segment(xer_h, aref_full, ag11_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er),
        )

    def fit_branch():
        def tokamak_like():
            return jnp.where(
                xer_h > last,
                db.x11_l,
                _inpold_segment(xer_h, aref_full, ag11_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er) + xnu - avgs_full[0],
            )

        def stellarator_like():
            def large_efield():
                return jnp.where(
                    xer > last,
                    db.x11_l,
                    _inpold_segment(xer, aref_full, ag11_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er) + xnu - avgs_full[0],
                )

            def mixed_fit():
                xer_u = jnp.log10(jnp.maximum(db.xref_l, aefld_u_fit / jnp.maximum(db.r_grid[ir], 1.0e-30)))
                g11_u = _inpold_segment(xer_u, aref_full, ag11_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er)
                d11ad = 10.0 ** (g11_u + xnu - avgs_full[0])
                xmul = 10.0 ** xnu
                arg0 = (xmul / jnp.maximum(jnp.abs(ag11_0_fit), 1.0e-30)) ** aex_er_fit
                argsq = (efield * jnp.sqrt(efield / jnp.maximum(xmul, 1.0e-30)) / jnp.maximum(jnp.abs(ag11_sq_fit), 1.0e-30)) ** aex_er_fit
                d11ft = (arg0 + argsq) ** (-1.0 / jnp.maximum(aex_er_fit, 1.0e-30))
                return jnp.log10(jnp.maximum(1.0e-30, d11ad + d11ft))

            return jax.lax.cond(efield >= aefld_u_fit, large_efield, mixed_fit)

        return jax.lax.cond(ag11_0_fit < 0.0, tokamak_like, stellarator_like)

    x11 = jax.lax.cond(lc_fit, fit_branch, old_sqrt_nu)
    x13 = jnp.where(xer > last, db.x13_l, _inpold_segment(xer, aref_full, ag13_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er))
    x33 = jnp.where(xer > last, ag33_full[start + n - 1], _inpold_segment(xer, aref_full, ag33_full, start, n, 0, 0.0, 1, 0.0, db.gmix_er))
    return jnp.asarray([x11, x13, x33])


@jax.jit
def _eval_high_branch(ir, xnu, efield, db):
    cmul = 10.0 ** xnu
    xrm = db.xrm_fit[ir]
    eps = db.r_grid[ir] / jnp.maximum(xrm, 1.0e-30)
    d11, d13, d33 = _dkftte(-cmul, efield, eps, db.akn_fit[ir], db.air_fit[ir], xrm, 1.0)
    return jnp.asarray([jnp.log10(jnp.maximum(1.0e-30, jnp.abs(d11))), d13, jnp.abs(d33) * cmul])


def _eval_middle_branch(ir, xnu, xer, db, avgs_full, aref_full, ag11_full, ag13_full, ag33_full, icue):
    ic_l = jnp.where(
        xnu <= avgs_full[1],
        0,
        jnp.where(
            xnu >= avgs_full[icue - 2],
            icue - 3,
            jnp.sum(((jnp.arange(avgs_full.shape[0]) < icue) & (xnu >= avgs_full)).astype(jnp.int32)) - 2,
        ),
    )
    noic = jnp.where((xnu <= avgs_full[1]) | (xnu >= avgs_full[icue - 2]), 3, 4)
    ic_idx = jnp.minimum(ic_l + jnp.arange(4, dtype=jnp.int32), icue - 1)
    atc = jax.vmap(lambda ic: _eval_group(ir, ic, xer, db, aref_full, ag11_full, ag13_full, ag33_full))(ic_idx)
    no_data = jnp.asarray([db.x11_l, db.x13_l, ag33_full[db.inugr[ir, ic_l]]])

    def lag3():
        x0 = avgs_full[ic_l]
        x1 = avgs_full[ic_l + 1]
        x2 = avgs_full[ic_l + 2]
        y11 = _lagrange3(xnu, x0, x1, x2, atc[0, 0], atc[1, 0], atc[2, 0])
        y13 = _lagrange3(xnu, x0, x1, x2, atc[0, 1], atc[1, 1], atc[2, 1])
        y33 = _lagrange3(xnu, x0, x1, x2, atc[0, 2], atc[1, 2], atc[2, 2])
        interp = jnp.asarray([y11, y13, y33])
        no_data_guard = (
            (atc[2, 0] <= db.x11_l)
            | ((atc[1, 0] <= db.x11_l) & (xnu <= avgs_full[ic_l + 1]))
            | ((atc[0, 0] <= db.x11_l) & (xnu <= avgs_full[ic_l]))
        )
        return jnp.where(no_data_guard, no_data, interp)

    def but4():
        x0 = avgs_full[ic_l]
        x1 = avgs_full[ic_l + 1]
        x2 = avgs_full[ic_l + 2]
        x3 = avgs_full[ic_l + 3]
        y11 = _butland4(xnu, x0, x1, x2, x3, atc[0, 0], atc[1, 0], atc[2, 0], atc[3, 0], db.gmix_nu)
        y13 = _butland4(xnu, x0, x1, x2, x3, atc[0, 1], atc[1, 1], atc[2, 1], atc[3, 1], db.gmix_nu)
        y33 = _butland4(xnu, x0, x1, x2, x3, atc[0, 2], atc[1, 2], atc[2, 2], atc[3, 2], db.gmix_nu)
        interp = jnp.asarray([y11, y13, y33])
        return jnp.where(atc[2, 0] <= db.x11_l, no_data, interp)

    return jax.lax.cond(noic == 3, lag3, but4)


def _eval_radius_node(ir, xnu, xer, efield, db):
    icu0 = db.nval0[ir]
    icue = db.icnur[ir]
    xs0 = db.axnu0[ir]
    g110 = db.ag110[ir]
    g130 = db.ag130[ir]
    g330 = db.ag330[ir]
    avgs_full = db.axnuar[ir]
    aref_full = db.aref[ir]
    ag11_full = db.ag11[ir]
    ag13_full = db.ag13[ir]
    ag33_full = db.ag33[ir]
    lc_fit = db.lc_fit[ir]
    ag11_0_fit = db.ag11_0_fit[ir]
    ag11_sq_fit = db.ag11_sq_fit[ir]
    aefld_u_fit = db.aefld_u_fit[ir]
    aex_er_fit = db.aex_er_fit[ir]

    def zero_field():
        return _eval_zero_field_node(ir, xnu, db, xs0, g110, g130, g330, icu0, lc_fit, ag11_0_fit)

    def positive_field():
        return jax.lax.cond(
            xnu < avgs_full[0],
            lambda: _eval_low_branch(ir, xnu, xer, efield, db, avgs_full, aref_full, ag11_full, ag13_full, ag33_full, lc_fit, ag11_0_fit, ag11_sq_fit, aefld_u_fit, aex_er_fit),
            lambda: jax.lax.cond(
                xnu > avgs_full[icue - 1],
                lambda: _eval_high_branch(ir, xnu, efield, db),
                lambda: _eval_middle_branch(ir, xnu, xer, db, avgs_full, aref_full, ag11_full, ag13_full, ag33_full, icue),
            ),
        )

    return jax.lax.cond(efield <= db.xref_l, zero_field, positive_field)


@jax.jit
@contract_scalar_queries(joint=True)
def get_Dij_ntss_preprocessed(grid_x, grid_nu, grid_Er, db):
    arr = db.r_grid
    nr = arr.shape[0]
    xri = jax.lax.cond(nr == 1, lambda: arr[0], lambda: jnp.maximum(1.0e-2 * arr[0], grid_x))
    xnu = jnp.log10(jnp.maximum(1.0e-12, jnp.abs(grid_nu)))
    efield = jnp.where(xri <= 1.0e-30, 0.0, jnp.abs(grid_Er / xri))
    xer = jnp.log10(jnp.maximum(db.xref_l, efield))

    exact_mask = jnp.abs(xri - arr) <= db.del_r
    exact_idx = jnp.argmax(exact_mask.astype(jnp.int32))
    is_exact = jnp.any(exact_mask)

    nil = jnp.where(
        xri < arr[1],
        0,
        jnp.where(
            xri >= arr[nr - 2],
            nr - 3,
            jnp.searchsorted(arr[2:nr - 1], xri, side="left") + 0,
        ),
    )
    noi = jnp.where((xri < arr[1]) | (xri >= arr[nr - 2]), 3, 4)
    nil = jnp.where(is_exact, exact_idx, nil)
    noi = jnp.where(is_exact, 1, noi)

    stencil_idx = jnp.minimum(nil + jnp.arange(4, dtype=jnp.int32), nr - 1)
    atc = jax.vmap(lambda ir: _eval_radius_node(ir, xnu, xer, efield, db))(stencil_idx)

    return _interpolate_radial_stencil(arr, xri, nil, noi, atc)


# Database kind to interpolation kernel.

MONOENERGETIC_INTERPOLATION_KERNELS: dict[str, Callable[..., Any]] = {
    MONOENERGETIC_KIND_PREPROCESSED_3D_NTSS1D_FIXED: get_Dij_preprocessed_3d_ntss_radius_ntss1d_fixednu,
    MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL_NTSS1D: get_Dij_preprocessed_3d_ntss_radius_ntss1d,
    MONOENERGETIC_KIND_PREPROCESSED_NTSS: get_Dij_ntss_preprocessed,
    MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL: get_Dij_preprocessed_3d_ntss_radius,
    MONOENERGETIC_KIND_PREPROCESSED_3D: get_Dij_preprocessed_3d,
    MONOENERGETIC_KIND_GENERIC: get_Dij,
    MONOENERGETIC_KIND_GENERIC_3D: get_Dij_3d,
    MONOENERGETIC_KIND_GENERIC_LOGER_NO_R: get_Dij_loger_no_r,
}


def ntss1d_interpolation_table_bar(grid_x, grid_nu, grid_Er, local_bar, table_index, database):
    """Transpose the actual nonlinear NTSS1D rule for one coefficient table."""
    field = ("D11_log", "D13", "D33")[table_index]

    def scalar(table):
        return get_Dij_preprocessed_3d_ntss_radius_ntss1d(
            grid_x, grid_nu, grid_Er, dataclasses.replace(database, **{field: table})
        )[table_index]

    _, pullback = jax.vjp(scalar, getattr(database, field))
    return pullback(local_bar)[0]


def monoenergetic_interpolation_kernel(database: Any) -> Callable[..., Any]:
    kind = monoenergetic_database_kind(database)
    return MONOENERGETIC_INTERPOLATION_KERNELS[kind]
