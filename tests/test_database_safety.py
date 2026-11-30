from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from NEOPAX import _monoenergetic_databasee as database_module
from NEOPAX._monoenergetic_databasee import (
    D11_POSITIVE_FLOOR,
    _floor_positive_d11,
    _prepare_ntx_arrays,
    load_monoenergetic_database,
    monoenergetic_database_kind,
)
from NEOPAX._monenergetic_interpolators import monoenergetic_interpolation_kernel


@pytest.mark.parametrize("divide_by_radius", [True, False])
def test_prepare_ntx_arrays_floors_negative_d11_to_small_positive_value(divide_by_radius):
    rho = jnp.array([0.2, 0.5, 0.8])
    nu_v = jnp.array([1.0e-3, 1.0e-2])
    Er = jnp.array([[0.0, 1.0e-4]])
    drds = jnp.ones_like(rho)
    D11 = jnp.array(
        [
            [[-1.0, 2.0], [0.0, 3.0]],
            [[4.0, 5.0], [6.0, 7.0]],
            [[8.0, 9.0], [10.0, 11.0]],
        ]
    )
    D13 = jnp.zeros_like(D11)
    D33 = jnp.ones_like(D11)

    out = _prepare_ntx_arrays(1.0, rho, nu_v, Er, drds, D11, D13, D33,
                              divide_by_radius=divide_by_radius)
    d11 = 10.0 ** out["D11_log"]

    assert jnp.isfinite(out["D11_log"]).all()
    assert jnp.allclose(d11[0, 0, 0], D11_POSITIVE_FLOOR, rtol=1e-14, atol=0)
    assert jnp.allclose(d11[0, 1, 0], D11_POSITIVE_FLOOR, rtol=1e-14, atol=0)


def test_database_floor_helper_clips_negative_d11_to_small_positive_value():
    d11 = jnp.array([[-3.0, 0.0, 2.0]])
    out = _floor_positive_d11(d11)

    assert jnp.all(out > 0.0)
    assert out[0, 0] == D11_POSITIVE_FLOOR
    assert out[0, 1] == D11_POSITIVE_FLOOR
    assert jnp.allclose(out[0, 2], 2.0)


def _coefficient_table(tmp_path):
    rho = np.array([0.1, 0.25, 0.45, 0.7, 0.9])
    nu_v = np.array([1e-5, 1e-3, 1e-1, 1.0])
    er = np.array([[0.0, 1e-5, 1e-3, 1e-1, 10.0]])
    values = np.arange(rho.size * nu_v.size * er.size).reshape(rho.size, nu_v.size, er.size)
    arrays = {
        "rho": rho, "nu_v": nu_v, "Er": er, "drds": 1.0 + rho,
        "D11": 1e-4 * (1.0 + values), "D13": 0.2 + 0.001 * values,
        "D33": 0.3 + 0.002 * values, "Es": er, "Er_tilde": er[0],
        "Er_to_Ertilde": np.ones_like(er),
    }
    path = tmp_path / "coefficients.h5"
    with h5py.File(path, "w") as stream:
        for name, value in arrays.items():
            stream[name] = value
    geometry = SimpleNamespace(
        a_b=2.0, rho_grid=rho, r_grid=2.0 * rho, epsilon_t=rho / 4.0,
        curvature=1.0 + rho, iota=-0.5 - 0.1 * rho, R0=8.0,
    )
    return path, geometry, arrays


@pytest.mark.parametrize("mode,class_name,kernel_name", [
    ("generic", "Monoenergetic", "get_Dij"),
    ("generic_3d", "Monoenergetic3D", "get_Dij_3d"),
    ("generic_loger_no_r", "MonoenergeticLogErNoR", "get_Dij_loger_no_r"),
    ("preprocessed_3d", "PreprocessedMonoenergetic3D", "get_Dij_preprocessed_3d"),
    ("preprocessed_3d_radial", "PreprocessedMonoenergetic3DNTSSRadius", "get_Dij_preprocessed_3d_ntss_radius"),
    ("preprocessed_3d_radial_ntss1d", "PreprocessedMonoenergetic3DNTSSRadiusNTSS1D", "get_Dij_preprocessed_3d_ntss_radius_ntss1d"),
    ("preprocessed_3d_ntss1d_fixed", "PreprocessedMonoenergetic3DNTSSRadiusNTSS1DFixedNU", "get_Dij_preprocessed_3d_ntss_radius_ntss1d_fixednu"),
    ("preprocessed_ntss", "NTSSPreprocessedMonoenergetic", "get_Dij_ntss_preprocessed"),
])
def test_database_formats_preserve_loading_scaling_and_dispatch(tmp_path, mode, class_name, kernel_name):
    path, geometry, arrays = _coefficient_table(tmp_path)
    with h5py.File(path, "a") as stream:
        for unused in ("Es", "Er_tilde", "Er_to_Ertilde"):
            del stream[unused]
    database = load_monoenergetic_database(geometry, path, mode)
    assert type(database) is getattr(database_module, class_name)
    assert type(database).__module__ == "NEOPAX._monoenergetic_databasee"
    assert monoenergetic_database_kind(database) == mode
    assert monoenergetic_interpolation_kernel(database).__name__ == kernel_name

    d11 = np.log10(arrays["D11"] * arrays["drds"][:, None, None] ** 2)
    d13 = arrays["D13"] * arrays["drds"][:, None, None]
    d33 = arrays["D33"] * arrays["nu_v"][None, :, None]
    if mode == "preprocessed_ntss":
        actual = (database.ag11.reshape(d11.shape), database.ag13.reshape(d13.shape),
                  database.ag33.reshape(d33.shape))
        np.testing.assert_array_equal(database.nval0, np.full(5, 4))
        np.testing.assert_array_equal(database.nvale, np.full(5, 20))
    else:
        actual = (database.D11_log, database.D13, database.D33)
    for value, expected in zip(actual, (d11, d13, d33), strict=True):
        np.testing.assert_allclose(value, expected, rtol=1e-14, atol=0)

    leaves, structure = jax.tree_util.tree_flatten(database)
    rebuilt = jax.tree_util.tree_unflatten(structure, leaves)
    assert type(rebuilt) is type(database)
    for before, after in zip(leaves, jax.tree_util.tree_leaves(rebuilt), strict=True):
        np.testing.assert_array_equal(before, after)
    if mode != "preprocessed_ntss":
        inputs = {name: arrays[name] for name in ("rho", "nu_v", "Er", "drds", "D11", "D13", "D33")}
        from_arrays = type(database).read_data(geometry.a_b, **inputs)
        for before, after in zip(leaves, jax.tree_util.tree_leaves(from_arrays), strict=True):
            np.testing.assert_array_equal(before, after)
    with h5py.File(path) as stream:
        np.testing.assert_array_equal(stream["D11"][()], arrays["D11"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_array_readers_preserve_inputs_dtypes_and_scale_derivatives(tmp_path, dtype):
    _, geometry, arrays = _coefficient_table(tmp_path)
    inputs = {name: arrays[name].astype(dtype) for name in ("rho", "nu_v", "Er", "drds", "D11", "D13", "D33")}
    snapshots = {name: value.copy() for name, value in inputs.items()}
    for value in inputs.values():
        value.setflags(write=False)

    def coordinates(a_b):
        generic = database_module.Monoenergetic3D.read_data(a_b, **inputs)
        prepared = database_module.PreprocessedMonoenergetic3D.read_data(a_b, **inputs)
        return jnp.stack((generic.Er_list.sum(), prepared.Er_grid.sum(), prepared.r_grid.sum()))

    derivative = jax.jit(jax.jacrev(coordinates))(jnp.asarray(geometry.a_b))
    # The zero-field column is floored; each other log-Er coordinate has
    # derivative -1/(a_b*ln(10)). The radial coordinates are a_b*rho.
    count = inputs["rho"].size * (inputs["Er"].size - 1)
    slope = -count / (geometry.a_b * np.log(10.0))
    # A weak scalar scale follows float32 table arithmetic before the stored
    # log-Er coordinates are widened to float64.
    rtol = max(2e-13, 5 * np.finfo(dtype).eps)
    np.testing.assert_allclose(derivative, (slope, slope, inputs["rho"].astype(float).sum()), rtol=rtol, atol=0)
    for cls in (database_module.Monoenergetic3D, database_module.PreprocessedMonoenergetic3D):
        database = cls.read_data(geometry.a_b, **inputs)
        for name in ("D11_log", "D13", "D33"):
            assert getattr(database, name).dtype == dtype
    for name, value in inputs.items():
        np.testing.assert_array_equal(value, snapshots[name])
