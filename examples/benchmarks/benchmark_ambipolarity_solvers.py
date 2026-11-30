"""Old/new two_stage accuracy and synchronized CPU/GPU timings.

Defaults to small synthetic fluxes. --config is opt-in and builds a physics
runtime once, without evolving transport. No production solver is replaced.
Methods are compiled and warmed before randomized, synchronized timings.
Outputs are CSV plus plain-text environment metadata, never JSON.
"""

import argparse
import ast
import csv
import hashlib
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def load_legacy(reference="en/v0_main", source_path=None):
    """Extract the actual old numerical functions, without importing old NEOPAX."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    source = (Path(source_path).read_bytes() if source_path else subprocess.check_output(
        ["git", "show", f"{reference}:NEOPAX/_ambipolarity.py"], cwd=ROOT))
    names = {"_normalize_er_scan_batch_mode", "_map_er_scan_axis",
             "find_ambipolar_Er_min_entropy_jit_multires"}
    nodes = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("Reference source does not contain the historical two_stage helpers.")
    namespace = dict(jax=jax, jnp=jnp, np=np, lax=jax.lax)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<legacy-two-stage>", "exec"), namespace)
    return namespace["find_ambipolar_Er_min_entropy_jit_multires"], hashlib.sha256(source).hexdigest()


def experimental_two_stage(gamma, entropy, *, method, Er_range, n_coarse, n_refine,
                           max_roots, tol, x_tol, er_scan_batch_mode="vmap", er_scan_batch_size=None):
    """Benchmark-only bisection/Illinois refinement; no NTX derivative required.

    Illinois halves the retained endpoint's interpolation weight after that
    endpoint is retained twice. Bracket endpoints keep their true residuals.
    Reference: Dowell & Jarratt, BIT 11 (1971), doi:10.1007/BF01934364.
    """
    import jax
    import jax.numpy as jnp
    from NEOPAX._ambipolarity import _map_er_scan_axis

    evaluate = lambda xs: _map_er_scan_axis(gamma, xs, batch_mode=er_scan_batch_mode,
                                           batch_size=er_scan_batch_size)
    grid = jnp.linspace(*Er_range, n_coarse, dtype=jnp.float64)
    values = evaluate(grid)
    zero = jnp.isfinite(values) & (jnp.abs(values) <= tol)
    crossing = (jnp.isfinite(values[:-1]) & jnp.isfinite(values[1:]) & ~zero[:-1] & ~zero[1:]
                & (jnp.signbit(values[:-1]) != jnp.signbit(values[1:])))
    candidates = zero | jnp.concatenate((crossing, jnp.array([False])))
    indices = jnp.nonzero(candidates, size=max_roots, fill_value=0)[0]
    left, fl = grid[indices], values[indices]
    right_indices = jnp.minimum(indices + 1, n_coarse - 1)
    right = jnp.where(zero[indices], left, grid[right_indices])
    fr = jnp.where(zero[indices], fl, values[right_indices])
    x = (left + right) * .5
    fx = evaluate(x)
    valid = (jnp.arange(max_roots) < jnp.sum(candidates)) & jnp.isfinite(fx)
    active = valid & (jnp.abs(fx) > tol) & ((right - left) > x_tol)

    def condition(carry):
        return (carry[0] < n_refine) & jnp.any(carry[-2])

    def step(carry):
        iteration, left, right, fl, fr, wl, wr, side, x, fx, active, valid = carry
        middle = .5 * (left + right)
        if method == "illinois":
            denominator = wr - wl
            proposal = (left * wr - right * wl) / jnp.where(denominator != 0., denominator, 1.)
            proposal = jnp.where(jnp.isfinite(proposal) & (proposal > left) & (proposal < right), proposal, middle)
        elif method == "bisection":
            proposal = middle
        else:
            raise ValueError(method)
        trial = jnp.where(active, proposal, x)
        ftrial = evaluate(trial)
        moving_left = active & (jnp.signbit(fl) == jnp.signbit(ftrial))
        moving_right = active & ~moving_left
        # Update true endpoint values separately from Illinois weights.
        wl = jnp.where(moving_left, ftrial, jnp.where(moving_right & (side == -1), wl * .5, fl))
        wr = jnp.where(moving_right, ftrial, jnp.where(moving_left & (side == 1), wr * .5, fr))
        side = jnp.where(moving_left, 1, jnp.where(moving_right, -1, side))
        left, fl = jnp.where(moving_left, trial, left), jnp.where(moving_left, ftrial, fl)
        right, fr = jnp.where(moving_right, trial, right), jnp.where(moving_right, ftrial, fr)
        x, fx = jnp.where(active, trial, x), jnp.where(active, ftrial, fx)
        valid = valid & (~active | jnp.isfinite(ftrial))
        active = active & valid & (jnp.abs(fx) > tol) & ((right - left) > x_tol)
        return iteration + 1, left, right, fl, fr, wl, wr, side, x, fx, active, valid

    result = jax.lax.while_loop(condition, step,
        (0, left, right, fl, fr, fl, fr, jnp.zeros(max_roots, dtype=jnp.int32), x, fx, active, valid))
    roots, active, valid = result[8], result[-2], result[-1]
    valid = valid & ~active
    scores = jax.lax.map(lambda pair: jax.lax.cond(pair[1], entropy,
                          lambda _: jnp.array(jnp.inf), pair[0]), (roots, valid))
    valid = valid & jnp.isfinite(scores)
    order = jnp.argsort(jnp.where(valid, roots, jnp.inf))
    roots, scores = jnp.where(valid, roots, jnp.nan)[order], jnp.where(valid, scores, jnp.nan)[order]
    best = roots[jnp.argmin(jnp.where(jnp.isfinite(scores), scores, jnp.inf))]
    return roots, scores, best, jnp.sum(valid, dtype=jnp.int32)


def chandrupatla_two_stage(*args, **kwargs):
    """Force the production Chandrupatla refiner for an explicit comparison."""
    from NEOPAX._ambipolarity import find_ambipolar_Er_min_entropy_jit_multires
    return find_ambipolar_Er_min_entropy_jit_multires(*args, **kwargs, refinement="chandrupatla")


def secant_two_stage(*args, **kwargs):
    """Keep a CPU-refiner control even when production auto-selects GPU code."""
    from NEOPAX._ambipolarity import find_ambipolar_Er_min_entropy_jit_multires
    return find_ambipolar_Er_min_entropy_jit_multires(*args, **kwargs, refinement="secant")


def synthetic_queries(case, n_radial, query_size):
    """Known roots; an optional positive dense-solve factor adds query work."""
    import jax.numpy as jnp
    import numpy as np

    shifts = jnp.linspace(-.025, .025, n_radial) if case not in {"endpoints", "none"} else jnp.zeros(n_radial)
    known = {"affine": [.7], "cubic": [-1.1, .23, 1.34], "steep": [.7],
             "endpoints": [-2., 0., 2.], "none": []}[case]
    expected = np.asarray(shifts)[:, None] + np.asarray(known)[None, :]
    matrix = jnp.eye(query_size) * 2. + jnp.ones((query_size, query_size)) * .01

    def gamma(radius, er):
        x = er - shifts[radius]
        if case in {"affine", "steep"}:
            value = x - .7 if case == "affine" else jnp.expm1(4. * (x - .7))
        elif case == "cubic":
            value = (x + 1.1) * (x - .23) * (x - 1.34)
        elif case == "endpoints":
            value = x * (x*x - 4.)
        else:
            value = x*x + 1.
        if query_size:
            solved = jnp.linalg.solve(matrix + jnp.eye(query_size) * (er*er + .01*(radius + 1)), jnp.ones(query_size))
            value = value * (1. + .01 * jnp.sum(solved*solved))
        return value

    return gamma, lambda radius, er: (er - shifts[radius] - .6)**2, expected


def scipy_profile(gamma, entropy, indices, arguments, method, prepared=None):
    """Host bracket methods, with identical coarse grid and root cap."""
    import numpy as np
    import jax
    from scipy.optimize import root_scalar

    gamma_scalar, scan = prepared if prepared is not None else (
        jax.jit(gamma), jax.jit(lambda i, xs: jax.vmap(lambda x: gamma(i, x))(xs)))
    grid = np.linspace(*arguments["Er_range"], arguments["n_coarse"])
    output = []
    for index in indices:
        index = np.int32(index)
        values = np.asarray(scan(index, grid))
        roots = []
        for j, value in enumerate(values):
            if np.isfinite(value) and abs(value) <= arguments["tol"]:
                roots.append(grid[j])
            elif (j + 1 < grid.size and np.isfinite(value) and np.isfinite(values[j + 1])
                  and abs(values[j + 1]) > arguments["tol"] and value * values[j + 1] < 0.):
                result = root_scalar(lambda x: float(gamma_scalar(index, np.float64(x))), bracket=(grid[j], grid[j + 1]),
                    method=method, xtol=arguments["x_tol"], maxiter=arguments["n_refine"])
                if result.converged:
                    roots.append(result.root)
            if len(roots) == arguments["max_roots"]:
                break
        padded = np.full(arguments["max_roots"], np.nan)
        padded[:len(roots)] = roots
        scores = np.array([float(entropy(index, x)) if np.isfinite(x) else np.nan for x in padded])
        best = padded[np.nanargmin(scores)] if roots else np.nan
        output.append((padded, scores, best, len(roots)))
    return tuple(np.stack([row[k] for row in output]) for k in range(4))


def accuracy(result, expected, gamma, indices, expected_best=None):
    import numpy as np

    roots, _, best, counts = (np.asarray(value) for value in result)
    errors, residuals, complete = [], [], []
    for row, index in enumerate(indices):
        returned = roots[row, :int(counts[row])]
        residuals.extend(abs(float(gamma(index, x))) for x in returned)
        if expected is not None:
            truth = np.asarray(expected[row])
            truth = truth[np.isfinite(truth)]
            distances = abs(returned[:, None] - truth[None, :])
            complete.append(bool(returned.size == truth.size and np.all(np.any(distances <= 2e-6, axis=0))) if truth.size else
                            bool(not returned.size and np.isnan(best[row])))
            if returned.size and truth.size:
                errors.extend(np.min(distances, axis=1))
    selected_errors = (abs(best - expected_best) if expected_best is not None else np.array([]))
    selected_errors = selected_errors[np.isfinite(selected_errors)]
    return dict(roots=int(np.sum(counts)), correct_radii=sum(complete) if expected is not None else "",
                max_root_error=max(errors, default=float("nan")),
                max_selected_root_error=max(selected_errors, default=float("nan")),
                max_abs_residual=max(residuals, default=float("nan")))


def run_worker(args):
    # Import after selecting the backend; the parent process allocates no GPU memory.
    os.environ["JAX_PLATFORMS"] = "cpu" if args.device == "cpu" else "cuda"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, str(ROOT))
    import jax
    import jax.numpy as jnp
    import numpy as np
    from NEOPAX import _ambipolarity as amb

    legacy, source_hash = (load_legacy(args.reference, args.legacy_source)
                           if "legacy" in args.methods.split(",") else (None, "unused"))
    device = jax.devices()[0]
    print(f"[amb-benchmark] device={device} JAX={jax.__version__} legacy_source_sha256={source_hash}", flush=True)
    folder = Path(args.out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{args.device}_environment.txt").write_text(
        f"Python={sys.version}\nExecutable={sys.executable}\nJAX={jax.__version__}\n"
        f"Platform={platform.platform()}\nLogical CPUs={os.cpu_count()}\nDevice={device}\nReference={args.reference}\n"
        f"Reference source SHA256={source_hash}\nArguments={vars(args)}\n"
        f"Current module SHA256={hashlib.sha256((ROOT / 'NEOPAX/_ambipolarity.py').read_bytes()).hexdigest()}\n"
        f"Benchmark SHA256={hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}\n"
        + "\n".join(f"{key}={os.environ.get(key, '')}" for key in (
            "JAX_PLATFORMS", "XLA_FLAGS", "XLA_PYTHON_CLIENT_PREALLOCATE", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")))
    jobs = []
    if args.config:
        if args.device == "cpu" and not args.allow_physics_cpu:
            raise ValueError("Physics CPU runs require --allow-physics-cpu; synthetic runs are the local default.")
        from NEOPAX._orchestrator import build_runtime_context, load_config
        config = load_config(args.config)
        config.setdefault("general", {}).update(mode="ambipolarity", device=args.device)
        config.setdefault("profiles", {})["er_initialization_mode"] = "analytical"
        started = time.perf_counter()
        runtime, state = build_runtime_context(config)
        print(f"[amb-benchmark] physics runtime built once in {time.perf_counter()-started:.3f}s; no transport solve", flush=True)
        _, _, _, gamma_factory, entropy_factory = amb._ambipolarity_local_charge_flux_setup(
            state, {"species": runtime.species, "geometry": runtime.geometry,
                    "solver_parameters": runtime.solver_parameters}, runtime.models.flux, config.get("ambipolarity", {}))
        jobs.append(("physics", lambda i, x: gamma_factory(i)(x), lambda i, x: entropy_factory(i)(x), None, state.Er.size))
    else:
        for case in args.cases.split(","):
            gamma, entropy, expected = synthetic_queries(case, args.n_radial, args.query_size)
            jobs.append((case, gamma, entropy, expected, args.n_radial))

    coarse_size = args.n_coarse or (int(config.get("ambipolarity", {}).get("er_ambipolar_n_coarse", 24)) if args.config else 24)
    flux_tol = float(config.get("ambipolarity", {}).get("er_ambipolar_tol", 1e-6)) if args.config else 1e-8
    field_tol = float(config.get("ambipolarity", {}).get("er_ambipolar_x_tol", 1e-6)) if args.config else 1e-8
    rows, raw_rows, timing_rows = [], [], []
    ordering = np.random.default_rng(args.timing_seed)
    for case, gamma, entropy, expected, n_radial in jobs:
        indices = np.arange(n_radial) if args.radii is None else np.array([int(x) for x in args.radii.split(",")])
        if np.any(indices < 0) or np.any(indices >= n_radial):
            raise ValueError("Requested radius index is outside the state grid.")
        gamma_check = jax.jit(gamma)
        reference_best = None
        if args.verify_roots and expected is None:
            print("[amb-benchmark] independent Brent reference; flux queries stay on the selected device", flush=True)
            ref_arguments = dict(Er_range=(
                float(config.get("ambipolarity", {}).get("er_ambipolar_scan_min", -20.)),
                float(config.get("ambipolarity", {}).get("er_ambipolar_scan_max", 20.))),
                n_coarse=coarse_size, n_refine=128, max_roots=3, tol=flux_tol, x_tol=1e-10)
            reference = scipy_profile(gamma, jax.jit(entropy), indices, ref_arguments, "brentq")
            expected, reference_best = reference[0], reference[2]
            with (folder / f"{args.device}_reference.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["radius", "slot", "root", "entropy", "best", "count"])
                for row, index in enumerate(indices):
                    for slot in range(3):
                        writer.writerow([index, slot, reference[0][row, slot], reference[1][row, slot],
                                         reference[2][row], reference[3][row]])
            print(f"[amb-benchmark] reference ready roots={np.sum(reference[3])}", flush=True)
        truth = None if expected is None else (expected if reference_best is not None else expected[indices])
        for budget in [int(value) for value in args.iterations.split(",")]:
            prepared_methods = []
            for layout in args.layouts.split(","):
                tiled = layout.startswith("tile")
                scan_mode, batch_size = (("hybrid", int(layout[4:])) if tiled else
                    (("vmap", None) if layout == "vmap" else ("hybrid", args.chunk_size)))
                arguments = dict(Er_range=(-2., 2.) if not args.config else (
                    float(config.get("ambipolarity", {}).get("er_ambipolar_scan_min", -20.)),
                    float(config.get("ambipolarity", {}).get("er_ambipolar_scan_max", 20.))),
                    n_coarse=coarse_size, n_refine=budget, max_roots=3, tol=flux_tol, x_tol=field_tol,
                    er_scan_batch_mode=scan_mode, er_scan_batch_size=batch_size)
                for method in args.methods.split(","):
                    if method in {"brentq", "toms748"}:
                        if args.device != "cpu" or layout != "vmap":
                            continue
                        started = time.perf_counter()
                        scalar = gamma_check.lower(jnp.int32(indices[0]), jnp.float64(.5)).compile()
                        scan = jax.jit(lambda i, xs: jax.vmap(lambda x: gamma(i, x))(xs)).lower(
                            jnp.int32(indices[0]), jnp.linspace(*arguments["Er_range"], coarse_size)).compile()
                        compile_seconds, temporary = time.perf_counter() - started, ""
                        operation = lambda method=method, prepared=(scalar, scan): scipy_profile(
                            gamma, entropy, indices, arguments, method, prepared)
                    else:
                        solver = {"legacy": legacy, "new": amb.find_ambipolar_Er_min_entropy_jit_multires,
                                  "secant": secant_two_stage,
                                  "chandrupatla": chandrupatla_two_stage}.get(method)
                        if solver is None:
                            solver = lambda g, s, **kw: experimental_two_stage(g, s, method=method, **kw)
                        def profile(radius_indices):
                            one = lambda i: solver(lambda x: gamma(i, x), lambda x: entropy(i, x), **arguments)
                            if args.radial_batch_size:
                                size = min(args.radial_batch_size, len(indices))
                                return jax.lax.map(one, radius_indices, batch_size=None if size == 1 else size)
                            return jax.vmap(one)(radius_indices) if layout == "vmap" or tiled else jax.lax.map(
                                one, radius_indices, batch_size=min(args.chunk_size, len(indices)))
                        index_array = jnp.asarray(indices, dtype=jnp.int32)
                        started = time.perf_counter()
                        executable = jax.jit(profile).lower(index_array).compile()
                        compile_seconds = time.perf_counter() - started
                        temporary = executable.memory_analysis().temp_size_in_bytes
                        operation = lambda executable=executable: executable(index_array)
                    started = time.perf_counter()
                    result = jax.block_until_ready(operation())
                    first_seconds = time.perf_counter() - started
                    for _ in range(2):
                        jax.block_until_ready(operation())
                    prepared_methods.append(dict(method=method, layout=layout, operation=operation, result=result,
                        compile_s=compile_seconds, first_s=first_seconds, temporary_bytes=temporary, timings=[]))
                    print(f"[amb-benchmark] compiled {method}/{layout} budget={budget}", flush=True)
            # Randomize the common warm window to avoid periodic scheduling
            # effects correlating with a method's position in a fixed order.
            for repeat in range(args.repeat):
                for position, entry_index in enumerate(ordering.permutation(len(prepared_methods))):
                    entry = prepared_methods[entry_index]
                    started = time.perf_counter()
                    entry["result"] = jax.block_until_ready(entry["operation"]())
                    elapsed = time.perf_counter() - started
                    entry["timings"].append(elapsed)
                    timing_rows.append(dict(case=case, method=entry["method"], layout=entry["layout"],
                        iterations=budget, repeat=repeat, position=position, elapsed_ms=elapsed*1000.))
            for entry in prepared_methods:
                timings, result, method, layout = (entry[key] for key in ("timings", "result", "method", "layout"))
                record = dict(device=args.device, case=case, query_size=args.query_size, method=method,
                    layout=layout, n_radial=len(indices), n_coarse=coarse_size, iterations=budget,
                    radial_batch_size=args.radial_batch_size or (
                        min(args.chunk_size, len(indices)) if layout == "chunked" else len(indices)),
                    compile_s=entry["compile_s"], first_s=entry["first_s"],
                    warm_median_ms=statistics.median(timings)*1000.,
                    warm_min_ms=min(timings)*1000., warm_max_ms=max(timings)*1000.,
                    warm_p25_ms=float(np.quantile(timings, .25))*1000.,
                    warm_p75_ms=float(np.quantile(timings, .75))*1000.,
                    temporary_bytes=entry["temporary_bytes"],
                    **accuracy(result, truth, gamma_check, indices, reference_best))
                rows.append(record)
                print("[amb-result] " + " ".join(f"{k}={v}" for k, v in record.items()), flush=True)
                arrays = tuple(np.asarray(value) for value in result)
                for row, index in enumerate(indices):
                    for slot in range(3):
                        raw_rows.append(dict(device=args.device, case=case, method=method, layout=layout,
                            iterations=budget, radius=int(index), slot=slot, root=arrays[0][row, slot],
                            entropy=arrays[1][row, slot], best=arrays[2][row], count=arrays[3][row]))
    for suffix, records in (("results", rows), ("roots", raw_rows), ("timings", timing_rows)):
        with (folder / f"{args.device}_{suffix}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu", "both"), default="cpu")
    parser.add_argument("--reference", default="en/v0_main")
    parser.add_argument("--legacy-source", help="Optional trusted local old _ambipolarity.py, instead of git show.")
    parser.add_argument("--out-dir", default="outputs/ambipolarity_solver_comparison")
    parser.add_argument("--cases", default="affine,cubic,steep,endpoints,none")
    parser.add_argument("--methods", default="legacy,new,illinois,bisection,brentq,toms748")
    parser.add_argument("--layouts", default="vmap,chunked", help="vmap, chunked or tileN (scan tiles, radii vectorized).")
    parser.add_argument("--iterations", default="8,48")
    parser.add_argument("--n-radial", type=int, default=4)
    parser.add_argument("--n-coarse", type=int, help="Default: TOML value for physics, 24 for synthetic cases.")
    parser.add_argument("--query-size", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--timing-seed", type=int, default=20261109)
    parser.add_argument("--radial-batch-size", type=int, default=0, help="Override radial batching independently of scan tiles; 0 uses the layout.")
    parser.add_argument("--config", help="Opt-in physics configuration; no time integration is performed.")
    parser.add_argument("--radii", help="Optional comma-separated state-centre indices.")
    parser.add_argument("--allow-physics-cpu", action="store_true")
    parser.add_argument("--verify-roots", action="store_true", help="Polish physics brackets independently with Brent on device flux queries.")
    args = parser.parse_args(argv)
    if min(args.repeat, args.n_radial, (args.n_coarse or 24) - 1, args.chunk_size) <= 0 or args.query_size < 0 or args.radial_batch_size < 0:
        parser.error("Require positive repeat/radial/chunk sizes, n_coarse>=2, query_size>=0.")
    for value, allowed in ((args.methods, {"legacy", "new", "secant", "chandrupatla", "illinois", "bisection", "brentq", "toms748"}),
                           (args.cases, {"affine", "cubic", "steep", "endpoints", "none"})):
        if not set(value.split(",")) <= allowed:
            parser.error(f"Unknown value in {value}.")
    if any(layout not in {"vmap", "chunked"} and not (
            layout.startswith("tile") and layout[4:].isdigit() and int(layout[4:]) > 0)
           for layout in args.layouts.split(",")):
        parser.error("Layouts must be vmap, chunked or tileN with N>0.")
    if args.device == "both":
        tail = list(sys.argv[1:] if argv is None else argv)
        for device in ("cpu", "gpu"):
            environment = {**os.environ, "JAX_PLATFORMS": "cpu" if device == "cpu" else "cuda"}
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *tail, "--device", device],
                           env=environment, check=True)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()
