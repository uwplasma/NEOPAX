"""Two-stage ambipolar roots: CPU secant/bisection, GPU Chandrupatla.

Root selection uses the historical particle-flux proxy by default. ``full``
uses radial particle-plus-energy entropy production in units of k_B m^-3 s^-1.
The root search is JAX-compatible; implicit root AD is supplied by the caller.
"""

import dataclasses
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from ._entropy_models import get_entropy_model
from ._fem import cell_centered_from_faces
from ._state import DEFAULT_TRANSPORT_DENSITY_FLOOR, safe_density, safe_temperature
from ._transport_flux_models import (
    _center_profile_gradient,
    build_transport_flux_model,
    get_transport_flux_model,
)


def _normalize_er_scan_batch_mode(mode):
    mode = "vmap" if mode in (None, "") else str(mode).strip().lower()
    mode = {"full_vmap": "vmap", "map": "lax_map", "laxmap": "lax_map",
            "lax.map": "lax_map", "chunked": "hybrid", "batch": "hybrid"}.get(mode, mode)
    if mode not in {"vmap", "lax_map", "hybrid"}:
        raise ValueError("er_ambipolar_scan_batch_mode must be vmap, lax_map or hybrid.")
    return mode


def _map_er_scan_axis(fn, values, *, batch_mode="vmap", batch_size=None):
    mode = _normalize_er_scan_batch_mode(batch_mode)
    if mode == "vmap":
        return jax.vmap(fn)(values)
    size = None if mode == "lax_map" or batch_size is None or int(batch_size) <= 1 else int(batch_size)
    if size is not None and values.shape[0] <= size:
        return jax.vmap(fn)(values)
    return jax.lax.map(fn, values, batch_size=size)


def _normalize_ambipolar_flux_mode(amb_cfg=None, params=None):
    amb_cfg, params = amb_cfg or {}, params or {}
    mode = amb_cfg.get("er_ambipolar_flux_mode", amb_cfg.get(
        "er_initialization_flux_mode", params.get("solver_parameters", {}).get("Er_source_mode", "ambipolar_local")))
    mode = str(mode).strip().lower()
    mode = {"local": "ambipolar_local", "center": "ambipolar_local", "centered": "ambipolar_local",
            "ambipolar_center": "ambipolar_local", "ambipolar_centered": "ambipolar_local",
            "transport": "transport_centered", "transport_based": "transport_centered",
            "transport_center": "transport_centered"}.get(mode, mode)
    if mode not in {"ambipolar_local", "transport_centered"}:
        raise ValueError("er_ambipolar_flux_mode must be ambipolar_local or transport_centered.")
    return mode


def _center_flux(fluxes, name):
    for key in (f"{name}_total", name):
        if fluxes.get(key) is not None:
            return jnp.asarray(fluxes[key])
    for key in (f"{name}_total_faces", f"{name}_faces"):
        if fluxes.get(key) is not None:
            return jax.vmap(cell_centered_from_faces)(fluxes[key])
    raise ValueError(f"Flux model did not return centre or face {name} fluxes.")


def _refine_secant(evaluate, left, right, gl, gr, present, n_refine, tol, x_tol):
    """Retain the measured CPU refiner and its midpoint-plus-n_refine budget."""
    x = 0.5 * (left + right)
    gx = evaluate(x)
    valid = present & jnp.isfinite(gx)
    active = valid & (jnp.abs(gx) > tol) & ((right - left) > x_tol)

    def condition(carry):
        iteration, _, _, _, _, _, _, active, _ = carry
        return (iteration < n_refine) & jnp.any(active)

    def refine(carry):
        iteration, x, gx, left, right, gl, gr, active, valid = carry
        slope = (gr - gl) / (right - left + 1e-12)
        secant = x - gx / (slope + 1e-12)
        inside = jnp.isfinite(secant) & (secant > left) & (secant < right)
        trial = jnp.where(active, jnp.where(inside, secant, 0.5 * (left + right)), x)
        gtrial = evaluate(trial)
        finite = jnp.isfinite(gtrial)
        same_sign = jnp.signbit(gl) == jnp.signbit(gtrial)
        move_left = active & finite & same_sign
        move_right = active & finite & ~same_sign
        left, gl = jnp.where(move_left, trial, left), jnp.where(move_left, gtrial, gl)
        right, gr = jnp.where(move_right, trial, right), jnp.where(move_right, gtrial, gr)
        x, gx = jnp.where(active, trial, x), jnp.where(active, gtrial, gx)
        valid = valid & (~active | finite)
        active = valid & active & (jnp.abs(gx) > tol) & ((right - left) > x_tol)
        return iteration + 1, x, gx, left, right, gl, gr, active, valid

    _, roots, _, _, _, _, _, _, valid = jax.lax.while_loop(
        condition, refine, (0, x, gx, left, right, gl, gr, active, valid))
    return roots, valid


def _refine_chandrupatla(evaluate, a, b, fa, fb, present, n_refine, tol, x_tol):
    """Safeguarded inverse-quadratic/bisection refiner; same query budget."""
    best = jnp.where(jnp.abs(fa) <= jnp.abs(fb), a, b)
    fbest = jnp.where(jnp.abs(fa) <= jnp.abs(fb), fa, fb)
    active = present & (jnp.abs(fbest) > tol) & (jnp.abs(b - a) > x_tol)

    def condition(carry):
        return (carry[0] < n_refine + 1) & jnp.any(carry[-2])

    def refine(carry):
        iteration, a, b, c, fa, fb, fc, fraction, best, active, valid = carry
        trial = jnp.where(active, a + fraction * (b - a), best)
        ft = evaluate(trial)
        moving = active & jnp.isfinite(ft)
        same = jnp.signbit(ft) == jnp.signbit(fa)
        # a is the new point, b the opposite-sign point, c the discarded point.
        c = jnp.where(moving, jnp.where(same, a, b), c)
        fc = jnp.where(moving, jnp.where(same, fa, fb), fc)
        b, fb = jnp.where(moving & ~same, a, b), jnp.where(moving & ~same, fa, fb)
        a, fa = jnp.where(moving, trial, a), jnp.where(moving, ft, fa)
        best = jnp.where(jnp.abs(fa) <= jnp.abs(fb), a, b)
        fbest = jnp.where(jnp.abs(fa) <= jnp.abs(fb), fa, fb)
        valid = valid & (~active | jnp.isfinite(ft))
        active = active & valid & (jnp.abs(fbest) > tol) & (jnp.abs(b - a) > x_tol)
        divide = lambda x, y: x / jnp.where(y != 0., y, 1.)
        xi, phi = divide(a - b, c - b), divide(fa - fb, fc - fb)
        admissible = ((xi > 0.) & (xi < 1.)
                      & (phi > 1. - jnp.sqrt(jnp.maximum(1. - xi, 0.)))
                      & (phi < jnp.sqrt(jnp.maximum(xi, 0.)))
                      & (fa != fb) & (fa != fc) & (fb != fc))
        quadratic = (divide(fa, fa - fb) * divide(fc, fc - fb)
                     - divide(c - a, b - a) * divide(fa, fc - fa) * divide(fb, fb - fc))
        fraction = jnp.where(admissible & jnp.isfinite(quadratic), quadratic, .5)
        margin = .5 * x_tol / jnp.where(jnp.abs(b - a) > x_tol, jnp.abs(b - a), x_tol)
        fraction = jnp.clip(fraction, margin, 1. - margin)
        return iteration + 1, a, b, c, fa, fb, fc, fraction, best, active, valid

    result = jax.lax.while_loop(condition, refine,
        (0, a, b, a, fa, fb, fa, jnp.full_like(a, .5), best, active, present))
    return result[8], result[-1]


def find_ambipolar_Er_min_entropy_jit_multires(
    Gamma_func, entropy_func, Er_range=(-20.0, 20.0), n_coarse=24,
    n_refine=8, max_roots=3, tol=1e-6, x_tol=1e-6, maxiter=12,
    er_scan_batch_mode="vmap", er_scan_batch_size=None, *, refinement="auto",
):
    """Bracket roots, refine for the execution platform, then minimize entropy.

    ``auto`` selects Chandrupatla on CUDA/ROCm, secant/bisection elsewhere.
    Python callers can force either refiner for comparison. TOML parameters
    and the ``two_stage`` method name are unchanged. ``n_refine`` allows the
    initial midpoint plus that many further flux queries; ``maxiter`` is an
    unused compatibility argument. Finite bracketed candidates are retained
    at the cap, so tolerances are stopping criteria, not a guarantee. Missing
    roots/best are NaN; outputs have fixed ``max_roots`` size.
    """
    del maxiter
    if n_coarse < 2 or n_refine < 1 or max_roots < 1 or tol < 0 or x_tol <= 0:
        raise ValueError("Require n_coarse>=2, n_refine>=1, max_roots>=1, tol>=0 and x_tol>0.")
    if not np.isfinite(Er_range).all() or Er_range[0] >= Er_range[1]:
        raise ValueError("Er_range must have finite increasing endpoints.")
    if refinement not in {"auto", "secant", "chandrupatla"}:
        raise ValueError("refinement must be auto, secant or chandrupatla.")
    grid = jnp.linspace(Er_range[0], Er_range[1], n_coarse, dtype=jnp.float64)
    evaluate = lambda fn, xs: _map_er_scan_axis(
        fn, xs, batch_mode=er_scan_batch_mode, batch_size=er_scan_batch_size)
    values = evaluate(Gamma_func, grid)
    zeros = jnp.isfinite(values) & (jnp.abs(values) <= tol)
    crossings = (jnp.isfinite(values[:-1]) & jnp.isfinite(values[1:])
                 & (jnp.signbit(values[:-1]) != jnp.signbit(values[1:]))
                 & ~zeros[:-1] & ~zeros[1:])
    candidates = zeros | jnp.concatenate((crossings, jnp.asarray([False])))
    indices = jnp.nonzero(candidates, size=max_roots, fill_value=0)[0]
    present = jnp.arange(max_roots) < jnp.sum(candidates)
    left, gl = grid[indices], values[indices]
    right_indices = jnp.minimum(indices + 1, n_coarse - 1)
    right = jnp.where(zeros[indices], left, grid[right_indices])
    gr = jnp.where(zeros[indices], gl, values[right_indices])
    arguments = (left, right, gl, gr, present)
    secant = lambda *xs: _refine_secant(
        lambda xs: evaluate(Gamma_func, xs), *xs, n_refine, tol, x_tol)
    chandrupatla = lambda *xs: _refine_chandrupatla(
        lambda xs: evaluate(Gamma_func, xs), *xs, n_refine, tol, x_tol)
    if refinement == "auto":
        roots, valid = jax.lax.platform_dependent(
            *arguments, cuda=chandrupatla, rocm=chandrupatla, default=secant)
    else:
        roots, valid = (secant if refinement == "secant" else chandrupatla)(*arguments)
    # Keep finite brackets at the budget limit: the physical residual can be
    # large even near a root. Entropy uses the configured scan batching, with
    # invalid padding replaced by a valid field before vectorization.
    any_valid = jnp.any(valid)
    fallback = jnp.where(any_valid, roots[jnp.argmax(valid)],
                         0.5 * Er_range[0] + 0.5 * Er_range[1])
    safe_roots = jnp.where(valid, roots, fallback)
    entropies = jax.lax.cond(
        any_valid, lambda _: evaluate(entropy_func, safe_roots),
        lambda _: jnp.full_like(roots, jnp.inf), None)
    valid = valid & jnp.isfinite(entropies)
    order = jnp.argsort(jnp.where(valid, roots, jnp.inf))
    roots = jnp.where(valid, roots, jnp.nan)[order]
    entropies = jnp.where(valid, entropies, jnp.nan)[order]
    count = jnp.sum(valid, dtype=jnp.int32)
    best = roots[jnp.argmin(jnp.where(jnp.isfinite(entropies), entropies, jnp.inf))]
    return roots, entropies, best, count


def _ambipolar_root_grid_has_axis_state_entry(geometry):
    """Skip index zero only when the state/centre grid itself contains the axis."""
    grid = getattr(geometry, "r_grid", None)
    return False if grid is None else jnp.abs(jnp.asarray(grid)[0]) <= 1e-14


def _ambipolarity_local_charge_flux_setup(
    state, params, flux_model, amb_cfg=None, entropy_model=None, config=None,
):
    """Build residual and entropy closures once for all radii and scan points."""
    amb_cfg = amb_cfg or {}
    if getattr(state, "Er", None) is None or state.Er.ndim != 1 or not state.Er.size:
        raise ValueError("State must have a nonempty one-dimensional Er profile.")
    mode = str(amb_cfg.get("er_ambipolar_entropy", "proxy")).strip().lower()
    if mode not in {"proxy", "full"}:
        raise ValueError("er_ambipolar_entropy must be proxy or full.")
    if entropy_model is None:
        name = (config or {}).get("neoclassical", {}).get("entropy_model",
            params.get("solver_parameters", {}).get("neoclassical_flux_model", "ntx_database"))
        entropy_model = get_entropy_model(name, mode)
    charge = jnp.asarray(params["species"].charge_qp)
    local = _normalize_ambipolar_flux_mode(amb_cfg, params) == "ambipolar_local"
    particle_builder = getattr(flux_model, "build_local_particle_flux_evaluator", lambda _: None)
    particle = particle_builder(state) if local else None

    def state_at(i, er):
        return dataclasses.replace(state, Er=state.Er.at[i].set(er))

    def gamma(i, er):
        if particle is not None:
            return particle(i, er)
        return _center_flux(flux_model(state_at(i, er)), "Gamma")[:, i]

    geometry = getattr(flux_model, "geometry", None)
    if geometry is None:
        geometry = params.get("geometry")
    if mode == "full":
        builder = getattr(flux_model, "build_local_flux_evaluator", lambda _: None)
        local_flux = builder(state) if local else None
        neo = getattr(flux_model, "neoclassical_model", flux_model)
        density = safe_density(state.density, getattr(neo, "density_floor", DEFAULT_TRANSPORT_DENSITY_FLOOR))
        temperature = safe_temperature(state.pressure / density, getattr(neo, "temperature_floor", None))
        dn = _center_profile_gradient(density, geometry.r_grid_half, getattr(neo, "bc_density", None))
        dt = _center_profile_gradient(temperature, geometry.r_grid_half, getattr(neo, "bc_temperature", None))

        def entropy(i, er):
            if local_flux is None:
                raw = flux_model(state_at(i, er))
                fluxes = {name: _center_flux(raw, name)[:, i] for name in ("Gamma", "Q")}
            else:
                fluxes = local_flux(i, er)
            t = fluxes.get("temperature", temperature[:, i])
            a2 = fluxes["A2"] if "A2" in fluxes else dt[:, i] / t
            a1 = fluxes["A1"] if "A1" in fluxes else dn[:, i] / density[:, i] - 1.5 * a2 - charge * er / t
            payload = {**fluxes, "Gamma_total": fluxes["Gamma"], "Q_total": fluxes["Q"],
                       "temperature": t, "A1": a1, "A2": a2, "radius_index": i}
            return entropy_model(state_at(i, er), payload)
    else:
        def entropy(i, er):
            particle_flux = gamma(i, er)
            return entropy_model(state_at(i, er), {
                "Gamma": particle_flux, "Gamma_total": particle_flux, "radius_index": i})
    return (state.Er.size, _ambipolar_root_grid_has_axis_state_entry(geometry), particle,
            lambda i: lambda er: jnp.sum(charge * gamma(i, er)),
            lambda i: lambda er: entropy(i, er))


def _ambipolarity_root_solver(state, params, flux_model, amb_cfg, model_name="two_stage",
                             entropy_model=None, config=None):
    """Shared scalar-radius kernel for host initialization and implicit-root AD."""
    if str(model_name).strip().lower() != "two_stage":
        raise ValueError("Only ambipolarity method 'two_stage' is supported.")
    n_radial, skip_axis, _, gamma, entropy = _ambipolarity_local_charge_flux_setup(
        state, params, flux_model, amb_cfg, entropy_model, config)
    arguments = {
        "Er_range": (float(amb_cfg.get("er_ambipolar_scan_min", -20.)),
                     float(amb_cfg.get("er_ambipolar_scan_max", 20.))),
        "n_coarse": int(amb_cfg.get("er_ambipolar_n_coarse", 24)),
        "n_refine": int(amb_cfg.get("er_ambipolar_n_refine", 8)),
        "max_roots": int(amb_cfg.get("er_ambipolar_max_roots", 3)),
        "tol": float(amb_cfg.get("er_ambipolar_tol", 1e-6)),
        "x_tol": float(amb_cfg.get("er_ambipolar_x_tol", 1e-6)),
        "er_scan_batch_mode": amb_cfg.get("er_ambipolar_scan_batch_mode", "vmap"),
        "er_scan_batch_size": amb_cfg.get("er_ambipolar_scan_batch_size"),
    }

    def solve(i):
        def run(_):
            return find_ambipolar_Er_min_entropy_jit_multires(gamma(i), entropy(i), **arguments)
        size = arguments["max_roots"]
        axis_result = (jnp.full(size, jnp.nan).at[0].set(0.),
                       jnp.full(size, jnp.nan).at[0].set(0.), jnp.asarray(0.), jnp.int32(1))
        return jax.lax.cond(skip_axis & (i == 0), lambda _: axis_result, run, None)
    return solve, n_radial


def _radial_batch_size(amb_cfg, n_radial):
    value = amb_cfg.get("er_ambipolar_blocksize")
    size = n_radial if value in (None, "", 0, "0") else int(value)
    if size <= 0:
        raise ValueError("er_ambipolar_blocksize must be nonnegative.")
    return min(size, n_radial)


def solve_ambipolarity_roots_radial_jax(state, config, params, model_name, flux_model, entropy_model, amb_cfg):
    """Return traced arrays using the configured or explicitly supplied entropy model."""
    solve, n_radial = _ambipolarity_root_solver(
        state, params, flux_model, amb_cfg, model_name, entropy_model, config)
    size = _radial_batch_size(amb_cfg, n_radial)
    indices = jnp.arange(n_radial, dtype=jnp.int32)
    if size == n_radial:
        return jax.vmap(solve)(indices)
    return jax.lax.map(solve, indices, batch_size=None if size == 1 else size)


def solve_ambipolarity_roots_radial(state, config, params, model_name, flux_model, entropy_model, amb_cfg):
    """Return NumPy arrays, transferring each bounded radial block immediately."""
    solve, n_radial = _ambipolarity_root_solver(
        state, params, flux_model, amb_cfg, model_name, entropy_model, config)
    size = _radial_batch_size(amb_cfg, n_radial)
    evaluate = jax.jit(jax.vmap(solve))
    blocks = []
    for start in range(0, n_radial, size):
        result = evaluate(jnp.minimum(jnp.arange(start, start + size, dtype=jnp.int32), n_radial - 1))
        blocks.append(tuple(np.asarray(value)[:min(size, n_radial - start)] for value in result))
    if params.get("solver_parameters", {}).get("debug_stage_markers", False):
        print(f"[NEOPAX] ambipolar two_stage: n_radial={n_radial} block_size={size}")
    return tuple(np.concatenate(values) for values in zip(*blocks))


def pad_and_sort_roots_for_plotting(roots_all, entropies_all, n_roots_all, best_roots=None, max_roots=3):
    """Transpose sorted finite candidates to plotting layout (root, radius)."""
    n_radial = roots_all.shape[0]
    roots = np.full((max_roots, n_radial), np.nan)
    entropies = np.full_like(roots, np.nan)
    best = np.full(n_radial, np.nan) if best_roots is not None else None
    for i in range(n_radial):
        valid = np.flatnonzero(np.isfinite(roots_all[i]))
        indices = valid[np.argsort(roots_all[i][valid])][:max_roots]
        roots[:indices.size, i], entropies[:indices.size, i] = roots_all[i][indices], entropies_all[i][indices]
        if best is not None and n_roots_all[i] > 0:
            best[i] = best_roots[i]
    return (roots, entropies, best) if best is not None else (roots, entropies)


def plot_roots(rho, roots_3, entropies_3, best_root, output_dir, overlay_reference_er=True,
               reference_er_file=None, reference_er_label=None, debug=False):
    """Plot root branches and their selection metric, with an optional reference."""
    import matplotlib.pyplot as plt

    if debug:
        print("[DEBUG] ambipolar roots:", np.asarray(roots_3))
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 8.), sharex=True)
    for k in range(len(roots_3)):
        axes[0].plot(rho, roots_3[k], label=f"root {k + 1}")
        axes[1].plot(rho, entropies_3[k], label=f"root {k + 1}")
    axes[0].plot(rho, best_root, "k--", label="selected root")
    reference = Path(reference_er_file or "./examples/inputs/NTSS_Initial_Er_Opt.h5")
    if overlay_reference_er and reference.is_file():
        with h5py.File(reference, "r") as handle:
            r, er = np.asarray(handle["r"]), np.asarray(handle["Er"])
        if r.ndim != 1 or er.ndim != 1 or not r.size or r.size != er.size:
            raise ValueError("Reference Er requires matching nonempty 1D r and Er arrays.")
        axes[0].plot(rho, np.interp(rho, r / max(float(r[-1]), 1e-12), er),
                     "r:", label=reference_er_label or "reference Er")
    axes[0].set_ylabel(r"$E_r$")
    axes[1].set(xlabel=r"$\rho$", ylabel="root selection metric")
    for axis in axes:
        axis.grid(True, alpha=.3)
        axis.legend(loc="best")
    out = Path(output_dir) / "Er_ambipolar_roots.png"
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def write_ambipolarity_hdf5(rho, roots_3, entropies_3, best_root, output_dir):
    out = Path(output_dir) / "Er_ambipolar_roots.h5"
    with h5py.File(out, "w") as handle:
        for name, data in (("rho", rho), ("roots_3", roots_3),
                           ("entropies_3", entropies_3), ("best_root", best_root)):
            handle.create_dataset(name, data=np.asarray(data))
    return out


def solve_ambipolarity_roots_from_config(state, config, params, flux_model=None, entropy_model=None):
    """Configure models and return roots plus the existing output options."""
    general = config.get("general", {})
    if general.get("mode", config.get("mode", "transport")).lower() != "ambipolarity":
        raise RuntimeError("solve_ambipolarity_roots_from_config requires mode='ambipolarity'.")
    amb_cfg = config.get("ambipolarity", {})
    if flux_model is None:
        components = [get_transport_flux_model(config.get(section, {}).get("flux_model", default))(
            params["species"], params["energy_grid"], params["geometry"], params["database"])
            for section, default in (("neoclassical", "ntx_database"), ("turbulence", "none"), ("classical", "none"))]
        flux_model = build_transport_flux_model(*components, geometry=params["geometry"])
    result = solve_ambipolarity_roots_radial(
        state, config, params, amb_cfg.get("er_ambipolar_method", "two_stage"), flux_model, entropy_model, amb_cfg)
    return (*result, amb_cfg.get("er_ambipolar_plot", False),
            amb_cfg.get("er_ambipolar_write_hdf5", False), amb_cfg.get("er_ambipolar_output_dir"))
