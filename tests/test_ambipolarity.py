"""Small scalar/analytic-flux checks; no equilibrium or NTX solve is required."""

import dataclasses
from functools import partial
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from NEOPAX import _ambipolarity as amb
from NEOPAX._entropy_models import thermodynamic_entropy_production
from NEOPAX._state import TransportState


def case(axis=False):
    geometry = SimpleNamespace(r_grid=jnp.array([0. if axis else .2, .5, .8]),
                               r_grid_half=jnp.linspace(0., 1., 4))
    state = TransportState(jnp.ones((2, 3)), jnp.ones((2, 3)) * 2., jnp.zeros(3))
    params = {"species": SimpleNamespace(charge_qp=jnp.array([-1., 1.])),
              "geometry": geometry, "energy_grid": None, "database": None, "solver_parameters": {}}

    class Flux:
        def __init__(self):
            self.geometry = geometry

        def build_local_particle_flux_evaluator(self, state):
            return lambda i, er: jnp.array([2. + er, 2. + er + (er * er - 1.)])

        def build_local_flux_evaluator(self, state):
            particle = self.build_local_particle_flux_evaluator(state)
            return lambda i, er: {"Gamma": particle(i, er), "Q": jnp.ones(2) * 2000. * (3. - er),
                                  "A1": jnp.zeros(2), "A2": -jnp.ones(2), "temperature": jnp.ones(2) * 2.}

        def __call__(self, state):
            er = state.Er
            return {"Gamma": jnp.stack((2. + er, 2. + er + er * er - 1.)),
                    "Q": jnp.broadcast_to(2000. * (3. - er), (2, 3))}

    config = {"er_ambipolar_scan_min": -2., "er_ambipolar_scan_max": 2.,
              "er_ambipolar_n_coarse": 5, "er_ambipolar_n_refine": 8}
    return state, params, Flux(), config


def test_batching_and_flux_contracts():
    x = jnp.arange(7.)
    for mode, size in ((None, None), ("full_vmap", None), ("map", None),
                       ("laxmap", None), ("lax.map", None), ("hybrid", None),
                       ("chunked", 1), ("batch", 2), ("hybrid", 8)):
        out = amb._map_er_scan_axis(lambda value: {"x": value ** 2}, x, batch_mode=mode, batch_size=size)
        np.testing.assert_array_equal(out["x"], x ** 2)
    for mode in (None, "", "local", "center", "centered", "ambipolar_center", "ambipolar_centered"):
        cfg = {} if mode is None else {"er_initialization_flux_mode": mode}
        if mode == "":
            with pytest.raises(ValueError):
                amb._normalize_ambipolar_flux_mode(cfg)
        else:
            assert amb._normalize_ambipolar_flux_mode(cfg) == "ambipolar_local"
    for mode in ("transport", "transport_based", "transport_center", "transport_centered"):
        assert amb._normalize_ambipolar_flux_mode({}, {"solver_parameters": {"Er_source_mode": mode}}) == "transport_centered"
    with pytest.raises(ValueError):
        amb._normalize_er_scan_batch_mode("bad")
    with pytest.raises(ValueError):
        amb._normalize_ambipolar_flux_mode({"er_ambipolar_flux_mode": "bad"})
    for key in ("Gamma", "Gamma_total", "Gamma_faces", "Gamma_total_faces"):
        faces = "faces" in key
        values = jnp.ones((2, 4 if faces else 3))
        np.testing.assert_array_equal(amb._center_flux({key: values}, "Gamma"), np.ones((2, 3)))
    with pytest.raises(ValueError, match="fluxes"):
        amb._center_flux({"Q": None}, "Q")
    assert not amb._ambipolar_root_grid_has_axis_state_entry(None)
    assert amb._radial_batch_size({}, 3) == 3
    assert amb._radial_batch_size({"er_ambipolar_blocksize": "0"}, 3) == 3
    with pytest.raises(ValueError):
        amb._radial_batch_size({"er_ambipolar_blocksize": -1}, 3)


def test_root_accuracy_failures_and_legacy_golden_values():
    solve = amb.find_ambipolar_Er_min_entropy_jit_multires
    # Frozen pre-cleanup golden case: a single refinement already converged.
    for iterations in (1, 2, 8):
        roots, entropies, best, count = solve(lambda x: x - .7, lambda x: x*x,
            Er_range=(-2., 2.), n_coarse=6, n_refine=iterations, tol=1e-8)
        np.testing.assert_allclose(roots, [.7, np.nan, np.nan], atol=1e-12)
        np.testing.assert_allclose(entropies, [.49, np.nan, np.nan], atol=1e-12)
        assert count == 1 and abs(float(best) - .7) < 1e-12
    # Entropy uses the same batching controls as the flux scan. Padding must
    # not evaluate log at an unrelated negative scan point under vectorization.
    for mode, size in (("vmap", None), ("lax_map", None), ("hybrid", 2)):
        roots, scores, best, count = jax.jit(lambda: solve(
            lambda x: x - .7, jnp.log, Er_range=(-2., 2.), n_coarse=6,
            er_scan_batch_mode=mode, er_scan_batch_size=size))()
        np.testing.assert_allclose(roots, [.7, np.nan, np.nan], atol=1e-12)
        np.testing.assert_allclose(scores, [np.log(.7), np.nan, np.nan], atol=1e-12)
        assert int(count) == 1 and abs(float(best) - .7) < 1e-12
    # Nonlinear roots independently checked against SciPy's bracket solver.
    gamma = lambda x: (x + .8) * (x - .3) * (x - 1.2)
    roots, entropies, best, count = solve(gamma, lambda x: (x - 1.)**2,
        Er_range=(-2., 2.), n_coarse=13, n_refine=60, tol=1e-11, x_tol=1e-11)
    expected = [brentq(gamma, lo, hi) for lo, hi in ((-1., -.5), (.1, .5), (1., 1.5))]
    np.testing.assert_allclose(roots, expected, atol=2e-10)
    assert count == 3 and abs(float(best) - 1.2) < 2e-10
    # Scan-point roots, including both endpoints, must each occupy one slot.
    roots, _, _, count = solve(lambda x: x * (x*x - 1.), lambda x: x*x,
        Er_range=(-1., 1.), n_coarse=5)
    np.testing.assert_array_equal(roots, [-1., 0., 1.])
    assert count == 3
    # A fixed refinement budget retains its finite bracketed approximation,
    # as before cleanup, even when neither stopping tolerance was reached.
    roots, _, best, count = solve(lambda x: x*x - 2., lambda x: x*x,
        Er_range=(0., 3.), n_coarse=4, n_refine=1)
    assert count == 1 and 1. < float(best) < 2. and float(roots[0]) == float(best)
    for gamma, entropy, kwargs in (
        (lambda x: x*x + 1., lambda x: x*x, {}),
        (lambda x: x - .7, lambda x: jnp.nan, {}),
        (lambda x: jnp.where(jnp.abs(x) < .5, jnp.nan, x), lambda x: x*x, {"n_coarse": 4}),
    ):
        roots, _, best, count = solve(gamma, entropy, **kwargs)
        assert count == 0 and np.isnan(best) and np.isnan(roots).all()
    for kwargs in ({"n_coarse": 1}, {"n_refine": 0}, {"max_roots": 0}, {"tol": -1},
                   {"x_tol": 0}, {"Er_range": (1., -1.)}, {"Er_range": (-np.inf, 1.)},
                   {"refinement": "invalid"}):
        with pytest.raises(ValueError):
            solve(lambda x: x, lambda x: x*x, **kwargs)


def test_radial_proxy_full_entropy_and_shared_execution(capsys):
    for axis in (False, True):
        state, params, flux, cfg = case(axis)
        for selection in ("proxy", "full"):
            options = {**cfg, "er_ambipolar_entropy": selection}
            expected = np.full(3, -1. if selection == "proxy" else 1.)
            if axis:
                expected[0] = 0.
            for block in (None, 1, 2):
                options["er_ambipolar_blocksize"] = block
                jax_rows = amb.solve_ambipolarity_roots_radial_jax(state, {}, params, "two_stage", flux, None, options)
                host_rows = amb.solve_ambipolarity_roots_radial(state, {}, params, "two_stage", flux, None, options)
                for jax_row, host_row in zip(jax_rows, host_rows):
                    np.testing.assert_allclose(jax_row, host_row, equal_nan=True)
                np.testing.assert_allclose(host_rows[2], expected)
            # Dynamic geometry arrays must remain valid inside the AD stage JIT.
            def dynamic_grid(grid):
                dynamic_flux = type(flux)()
                dynamic_flux.geometry = SimpleNamespace(r_grid=grid, r_grid_half=params["geometry"].r_grid_half)
                return amb.solve_ambipolarity_roots_radial_jax(state, {}, params, "two_stage", dynamic_flux, None, options)[2]
            np.testing.assert_allclose(jax.jit(dynamic_grid)(params["geometry"].r_grid), expected)
        params["solver_parameters"]["debug_stage_markers"] = True
        amb.solve_ambipolarity_roots_radial(state, {}, params, "two_stage", case(axis)[2], None, cfg)
        assert "block_size" in capsys.readouterr().out
    for invalid in (SimpleNamespace(), dataclasses.replace(state, Er=jnp.zeros((2, 2))),
                    dataclasses.replace(state, Er=jnp.zeros(0))):
        with pytest.raises(ValueError, match="Er profile"):
            amb._ambipolarity_local_charge_flux_setup(invalid, params, flux)
    with pytest.raises(ValueError, match="proxy or full"):
        amb._ambipolarity_local_charge_flux_setup(state, params, flux, {"er_ambipolar_entropy": "bad"})
    with pytest.raises(ValueError, match="two_stage"):
        amb._ambipolarity_root_solver(state, params, flux, cfg, "adaptive")


def test_thermodynamic_entropy_forces_units_and_fallbacks(monkeypatch):
    from NEOPAX import _entropy_models as entropy_models

    proxy = entropy_models.get_entropy_model("ntx_database")
    assert proxy is entropy_models.proxy_entropy is entropy_models.ntx_database_entropy
    assert float(proxy(None, {"Gamma_total": jnp.array([-2., 3.])})) == 5.
    assert float(proxy(None, {"Gamma_total": None, "Gamma": jnp.array([-2., 3.])})) == 5.
    np.testing.assert_allclose(jax.jit(lambda x: proxy(None, {"Gamma": x}))(
        jnp.array([-2., 3.])), 5.)
    np.testing.assert_allclose(jax.grad(lambda x: proxy(None, {"Gamma": x}))(
        jnp.array([-2., 3.])), [-1., 1.])
    with pytest.raises(ValueError):
        entropy_models.get_entropy_model("unknown")
    with pytest.raises(ValueError):
        proxy(None, {})
    with pytest.raises(ValueError, match="proxy or full"):
        entropy_models.get_entropy_model("ntx_database", "bad")
    # Positive Onsager matrix: flux-force contraction equals n A^T L A.
    t = jnp.array([2., 4.])
    a1, a2 = jnp.array([-.3, .2]), jnp.array([-.2, -.1])
    matrix = np.array([[2., .4], [.4, 1.]])
    forces = np.stack((a1, a2), axis=1)
    moments = -forces @ matrix.T
    gamma, q = moments[:, 0], moments[:, 1] * 1000. * t
    expected = np.einsum("si,ij,sj->", forces, matrix, forces)
    np.testing.assert_allclose(thermodynamic_entropy_production(gamma, q, t, a1, a2), expected)
    np.testing.assert_allclose(jax.jit(thermodynamic_entropy_production)(gamma, q, t, a1, a2), expected)
    payload = {"Gamma": gamma, "Q": q, "temperature": t, "A1": a1, "A2": a2}
    for family in ("ntx_database", "ntx_scan_runtime", "ntx_exact_lij_runtime", "fluxes_r_file"):
        assert entropy_models.get_entropy_model(family) is proxy
        full = entropy_models.get_entropy_model(f" {family.upper()} ", " FULL ")
        np.testing.assert_allclose(jax.jit(full)(None, payload), expected)
        np.testing.assert_allclose(jax.grad(lambda value: full(None, {**payload, "Q": value}))(q),
                                   -a2 / (1000. * t))
        with pytest.raises(ValueError, match="Q"):
            full(None, {"Gamma": gamma})
    # Equivalent conductive-heat form, Q_cond = Q - (5/2) T Gamma.
    pressure_force = a1 + 2.5 * a2
    conductive_q = q - 2.5 * 1000. * t * gamma
    np.testing.assert_allclose(-jnp.sum(gamma * pressure_force + conductive_q / (1000.*t) * a2), expected)
    state, params, flux, cfg = case()
    for mode in ("proxy", "full"):
        options = {**cfg, "er_ambipolar_entropy": mode, "er_ambipolar_flux_mode": "transport_centered"}
        _, _, particle, gamma, entropy = amb._ambipolarity_local_charge_flux_setup(state, params, flux, options)
        assert particle is None
        np.testing.assert_allclose(gamma(1)(.4), .4**2 - 1.)
        assert np.isfinite(entropy(1)(.4))
    # A plain callable without local evaluator hooks remains supported.
    _, _, _, gamma, entropy = amb._ambipolarity_local_charge_flux_setup(
        state, params, flux.__call__, {**cfg, "er_ambipolar_entropy": "full"})
    assert np.isfinite(entropy(0)(.4)) and np.isfinite(gamma(0)(.4))
    # Registration must actually control radial root selection, including the
    # candidate field in state.Er. A resolved model may not be discarded.
    monkeypatch.setattr(entropy_models, "ENTROPY_MODEL_REGISTRY",
                        dict(entropy_models.ENTROPY_MODEL_REGISTRY))
    entropy_models.register_entropy_model("test_entropy", lambda state, fluxes:
        -state.Er[fluxes["radius_index"]])
    entropy_models.register_entropy_model("test_entropy", lambda state, fluxes:
        state.Er[fluxes["radius_index"]], "full")
    for selection, expected_root in (("proxy", 1.), ("full", -1.)):
        options = {**cfg, "er_ambipolar_entropy": selection}
        config = {"neoclassical": {"entropy_model": "test_entropy"}}
        for solve in (amb.solve_ambipolarity_roots_radial, amb.solve_ambipolarity_roots_radial_jax):
            result = solve(state, config, params, "two_stage", flux, None, options)
            np.testing.assert_allclose(result[2], expected_root)
        from NEOPAX._reverse_ad_initial_er import initial_er_root_setup
        runtime = SimpleNamespace(species=params["species"], geometry=params["geometry"],
                                  energy_grid=None, database=None, solver_parameters={})
        resolved = initial_er_root_setup({**config, "ambipolarity": options}, runtime)[2]
        assert resolved is entropy_models.get_entropy_model("test_entropy", selection)
        # The shared setup and public radial drivers must resolve the same
        # family/selection; an explicit callable must override that lookup.
        for metric in (None, resolved):
            _, _, _, _, entropy = amb._ambipolarity_local_charge_flux_setup(
                state, params, flux, options, metric, config)
            np.testing.assert_allclose(entropy(1)(.4), -.4 if selection == "proxy" else .4)


def test_local_flux_hooks_preserve_particle_results_and_boundary_forces(monkeypatch):
    from NEOPAX import _transport_flux_models as models
    from NEOPAX._boundary_conditions import BoundaryConditionModel
    from NEOPAX._species import Species

    state, params, analytic, _ = case()
    species = Species(2, jnp.array([0, 1]), jnp.array([.000545, 2.]),
                      jnp.array([-1., 1.]), names=("e", "D"))
    geometry = params["geometry"]
    geometry.dr = jnp.array(1./3.)
    geometry.full_grid_indices = jnp.arange(3)
    bc = BoundaryConditionModel(dr=geometry.dr, right_type="dirichlet", right_value=jnp.array([2., 1.5]))
    matrix = jnp.array([[2., .4, 0.], [.4, 1., 0.], [0., 0., 1.]])
    monkeypatch.setattr(models, "get_Lij_matrix_local", lambda *args: matrix)
    database = models.NTXDatabaseTransportModel(species, None, geometry, None, bc_density=bc)
    local = database.build_local_flux_evaluator(state)
    for i in (0, 2):
        row = local(i, .3)
        np.testing.assert_allclose(database.build_local_particle_flux_evaluator(state)(i, .3), row["Gamma"])
        expected_gamma = -1.e20 * state.density[:, i] * (2. * row["A1"] + .4 * row["A2"])
        expected_q = -2000. * 1.e20 * state.density[:, i] * (.4 * row["A1"] + row["A2"])
        np.testing.assert_allclose(row["Gamma"], expected_gamma)
        np.testing.assert_allclose(row["Q"], expected_q)
    assert not np.allclose(local(0, .3)["A1"], local(2, .3)["A1"])
    runtime = object.__new__(models.NTXRuntimeScanTransportModel)
    monkeypatch.setattr(models.NTXRuntimeScanTransportModel, "_database_model", lambda self: database)
    np.testing.assert_array_equal(runtime.build_local_flux_evaluator(state)(1, .3)["Gamma"], local(1, .3)["Gamma"])

    class Analytic(models.TransportFluxModelBase):
        def __call__(self, state):
            return analytic(state)

    inherited = Analytic().build_local_flux_evaluator(state)
    np.testing.assert_array_equal(inherited(1, .3)["Gamma"], analytic.build_local_particle_flux_evaluator(state)(1, .3))
    for include in (False, True):
        combined = models.CombinedTransportFluxModel(database, Analytic(), models.ZeroTransportModel(),
                                                     include_turbulent_particle_flux=include, geometry=geometry)
        row = combined.build_local_flux_evaluator(state)(2, .3)
        np.testing.assert_allclose(row["Gamma"], local(2, .3)["Gamma"] + (inherited(2, .3)["Gamma"] if include else 0.))
        np.testing.assert_allclose(row["Q"], local(2, .3)["Q"] + inherited(2, .3)["Q"])

    # Exact-Lij route: prepared systems are mocked, not solved.
    exact = object.__new__(models.NTXExactLijRuntimeTransportModel)
    for name, value in dict(species=species, geometry=geometry, bc_density=bc, bc_temperature=None,
                            density_floor=1.e-6, temperature_floor=None, collisionality_model="default").items():
        object.__setattr__(exact, name, value)
    support = SimpleNamespace(center_prepared=jnp.zeros((3, 1)), center_channels=SimpleNamespace(drds=jnp.ones(3)))
    monkeypatch.setattr(models.NTXExactLijRuntimeTransportModel, "_static_support", lambda self: support)
    monkeypatch.setattr(models.NTXExactLijRuntimeTransportModel, "_solve_lij_prepared_local", lambda *args, **kwargs: matrix)
    row = exact.build_local_flux_evaluator(state)(2, .3)
    np.testing.assert_allclose(exact.build_local_particle_flux_evaluator(state)(2, .3), row["Gamma"])
    np.testing.assert_allclose(row["Q"], -2000. * 1.e20 * (.4 * row["A1"] + row["A2"]))


def test_output_and_config_driver(tmp_path, monkeypatch, capsys):
    state, params, flux, options = case()
    cfg = {"general": {"mode": "ambipolarity"}, "ambipolarity": options}
    result = amb.solve_ambipolarity_roots_from_config(state, cfg, params, flux)
    assert len(result) == 7 and result[-3:] == (False, False, None)
    monkeypatch.setattr(amb, "get_transport_flux_model", lambda name: lambda *args: flux)
    monkeypatch.setattr(amb, "build_transport_flux_model", lambda *args, **kwargs: flux)
    automatic = amb.solve_ambipolarity_roots_from_config(state, cfg, params)
    for a, b in zip(result[:4], automatic[:4]):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(RuntimeError):
        amb.solve_ambipolarity_roots_from_config(state, {}, params, flux)
    padded = amb.pad_and_sort_roots_for_plotting(*result[:2], result[3], result[2])
    no_best = amb.pad_and_sort_roots_for_plotting(*result[:2], result[3])
    np.testing.assert_array_equal(padded[0], no_best[0])
    empty = np.full((1, 3), np.nan)
    assert np.isnan(amb.pad_and_sort_roots_for_plotting(empty, empty, [0], [0.])[2]).all()
    path = amb.write_ambipolarity_hdf5([.2, .5, .8], *padded, tmp_path)
    with h5py.File(path) as handle:
        assert set(handle) == {"rho", "roots_3", "entropies_3", "best_root"}
    rho = np.array([.2, .5, .8])
    assert amb.plot_roots(rho, *padded, tmp_path, overlay_reference_er=False).is_file()
    reference = tmp_path / "reference.h5"
    with h5py.File(reference, "w") as handle:
        handle["r"], handle["Er"] = rho, np.zeros(3)
    assert amb.plot_roots(rho, *padded, tmp_path, reference_er_file=reference,
                          reference_er_label="reference", debug=True).is_file()
    assert "DEBUG" in capsys.readouterr().out
    with h5py.File(reference, "w") as handle:
        handle["r"], handle["Er"] = np.zeros((1, 3)), np.zeros(3)
    with pytest.raises(ValueError, match="Reference Er"):
        amb.plot_roots(rho, *padded, tmp_path, reference_er_file=reference)


def test_early_stopping_and_chunked_workspace(capsys):
    calls = []

    def gamma(value):
        jax.debug.callback(lambda x: calls.append(float(x)), value)
        return value - .7

    evaluations = []
    for iterations in (1, 64):
        calls.clear()
        result = amb.find_ambipolar_Er_min_entropy_jit_multires(
            gamma, lambda x: x*x, Er_range=(-2., 2.), n_coarse=6, n_refine=iterations)
        result[2].block_until_ready()
        jax.effects_barrier()
        evaluations.append(len(calls))
        np.testing.assert_allclose(result[2], .7, atol=1e-12)
    assert evaluations[0] == evaluations[1] == 12

    # Small linear-system workload stands in for a flux query's workspace.
    # Check numerical parity; report the actual compiler estimate rather than
    # imposing a hardware/compiler-dependent memory threshold in the test.
    values = jnp.linspace(.1, 1., 64)
    matrix = jnp.eye(16) * 2. + jnp.ones((16, 16)) * .01
    def query(er):
        solution = jnp.linalg.solve(matrix + jnp.diag(jnp.arange(16.) * er), jnp.ones(16))
        return jnp.sum(solution ** 2)
    programs = [jax.jit(lambda x, mode=mode, size=size: amb._map_er_scan_axis(
        query, x, batch_mode=mode, batch_size=size)).lower(values).compile()
        for mode, size in (("vmap", None), ("hybrid", 4))]
    np.testing.assert_allclose(programs[0](values), programs[1](values), rtol=1e-12)
    workspace = [program.memory_analysis().temp_size_in_bytes for program in programs]
    with capsys.disabled():
        print(f"ambipolarity-workspace: vmap={workspace[0]} chunk4={workspace[1]} bytes; early_stop_queries=12")


@pytest.mark.parametrize("root_solver", ["secant", "chandrupatla"])
def test_selected_root_implicit_ad_agrees_with_finite_differences(monkeypatch, root_solver):
    from NEOPAX._reverse_ad_transport import state_with_initial_er_root_ad
    monkeypatch.setattr(amb, "find_ambipolar_Er_min_entropy_jit_multires",
                        partial(amb.find_ambipolar_Er_min_entropy_jit_multires, refinement=root_solver))

    state, params, original, options = case()
    if root_solver == "chandrupatla":
        options.update(er_ambipolar_n_coarse=65, er_ambipolar_scan_batch_mode="hybrid",
                       er_ambipolar_scan_batch_size=32)
    class DensityDependent(type(original)):
        def build_local_particle_flux_evaluator(self, state):
            return lambda i, er: jnp.array([2. + er, 2. + er + er*er - state.density[1, i]])

    model = DensityDependent()
    runtime = SimpleNamespace(species=params["species"], geometry=params["geometry"],
                              database=None, energy_grid=None, solver_parameters={},
                              models=SimpleNamespace(flux=model))
    for selection, sign in (("proxy", -1.), ("full", 1.)):
        config = {"profiles": {"er_initialization_mode": "ambipolar_min_entropy"},
                  "ambipolarity": {**options, "er_ambipolar_entropy": selection,
                                    "er_ambipolar_n_refine": 60, "er_ambipolar_tol": 1e-12,
                                    "er_ambipolar_x_tol": 1e-12}}
        def objective(density):
            varied = dataclasses.replace(state, density=state.density.at[1].set(density))
            result = state_with_initial_er_root_ad(varied, config=config, runtime=runtime, mode="jax_selected_root")
            return jnp.sum(result.Er)
        np.testing.assert_allclose(objective(1.), sign * 3.)
        derivative = jax.grad(objective)(1.)
        fd = (objective(1.0001) - objective(.9999)) / .0002
        np.testing.assert_allclose(derivative, sign * 1.5, atol=1e-12)
        np.testing.assert_allclose(derivative, fd, rtol=1e-7, atol=1e-7)
    class NoRoot(DensityDependent):
        def build_local_particle_flux_evaluator(self, state):
            return lambda i, er: jnp.array([1., 2. + er*er])
    runtime.models.flux = NoRoot()
    config["ambipolarity"]["er_ambipolar_entropy"] = "proxy"
    def fallback(er):
        varied = dataclasses.replace(state, Er=jnp.full(3, er))
        return jnp.sum(state_with_initial_er_root_ad(
            varied, config=config, runtime=runtime, mode="jax_selected_root").Er)
    np.testing.assert_allclose(fallback(.4), 1.2)
    np.testing.assert_allclose(jax.grad(fallback)(.4), 3.)


def test_refiners_platform_selection_and_benchmark_controls():
    from examples.benchmarks import benchmark_ambipolarity_solvers as benchmark

    for case_name in ("affine", "cubic", "steep", "endpoints", "none"):
        gamma, entropy, truth = benchmark.synthetic_queries(case_name, 1, 0)
        for method in ("illinois", "bisection", "secant", "chandrupatla"):
            solver = {"secant": benchmark.secant_two_stage,
                      "chandrupatla": benchmark.chandrupatla_two_stage}.get(method)
            if solver is None:
                solver = lambda g, s, **kw: benchmark.experimental_two_stage(g, s, method=method, **kw)
            result = solver(lambda x: gamma(0, x), lambda x: entropy(0, x),
                Er_range=(-2., 2.), n_coarse=24, n_refine=64, max_roots=3, tol=1e-10, x_tol=1e-10)
            roots, _, best, count = result
            np.testing.assert_allclose(roots[:int(count)], truth[0], atol=2e-8)
            assert int(count) == truth.shape[1]
            assert np.isfinite(best) if truth.size else np.isnan(best)
    # Zeros at both grid ends and a tile boundary, including a one-point tail.
    for solver in (amb.find_ambipolar_Er_min_entropy_jit_multires, benchmark.chandrupatla_two_stage):
        for tile in (32, 64):
            roots, _, _, count = solver(lambda x: x*(x*x-4.), lambda x: x*x,
                Er_range=(-2., 2.), n_coarse=65, er_scan_batch_mode="hybrid", er_scan_batch_size=tile)
            np.testing.assert_array_equal(roots, [-2., 0., 2.])
            assert int(count) == 3
    roots, _, _, count = benchmark.chandrupatla_two_stage(lambda x: 1e20*(x-.7), lambda x: x*x,
        Er_range=(-2., 2.), n_refine=64, x_tol=1e-12)
    assert int(count) == 1 and abs(float(roots[0])-.7) < 1e-12
    # Auto dispatch follows the actual compilation target, including CPU on
    # a machine whose default backend is GPU. A short budget distinguishes
    # the two algorithms without depending on compiler operation names.
    def run(refinement):
        return amb.find_ambipolar_Er_min_entropy_jit_multires(
            lambda x: x*x - 2., lambda x: x*x, Er_range=(0., 3.),
            n_coarse=4, n_refine=1, refinement=refinement)
    for device in (jax.devices()[0], jax.devices("cpu")[0]):
        with jax.default_device(device):
            automatic = jax.jit(lambda: run("auto"))()
            expected = run("chandrupatla" if device.platform == "gpu" else "secant")
            for actual, reference in zip(automatic, expected):
                np.testing.assert_allclose(actual, reference, equal_nan=True)
    # Invalid mid-refinement fluxes and nonfinite entropy must remain rejected
    # by the GPU refiner, and a finite candidate is retained at a short cap.
    for gamma, entropy in (
        (lambda x: jnp.where(jnp.abs(x) < .5, jnp.nan, x), lambda x: x*x),
        (lambda x: x - .7, lambda x: jnp.nan),
    ):
        roots, _, best, count = benchmark.chandrupatla_two_stage(
            gamma, entropy, Er_range=(-2., 2.), n_coarse=4)
        assert count == 0 and np.isnan(best) and np.isnan(roots).all()
