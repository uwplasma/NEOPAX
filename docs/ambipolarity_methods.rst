Ambipolarity: Equation and Methods
==================================

The ambipolarity calculation finds a radial electric field independently at
each state radius. It is used in ``mode = "ambipolarity"`` and when transport
or optimization requests an ambipolar initial electric field.

Equation solved
---------------

For fixed geometry, densities and temperatures, NEOPAX solves

.. math::

   G(r,E_r;p) = \sum_s Z_s\,\Gamma_s(r,E_r;p) = 0,
   \qquad j_r=eG=0.

Here :math:`Z_s=q_s/e` is the signed charge number, :math:`\Gamma_s` is
the radial particle flux, and :math:`p` denotes the profiles and geometry.
:math:`E_r` is in kV/m. The residual used by the solver is :math:`G`, without
the common factor :math:`e`.

With ``er_ambipolar_flux_mode = "ambipolar_local"`` (the default), the flux
model evaluates a local trial field at that state centre, using its configured
profile boundary conditions. ``"transport_centered"`` instead uses the
transport model's centre flux, or its face-to-centre reconstruction.
The configured neoclassical, turbulent and classical contributions determine
the particle flux that enters :math:`G`.

This is a local algebraic root problem. It does not advance the time-dependent
electric-field equation or impose the electric-field diffusion term.

Two-stage search and automatic CPU/GPU refinement
-------------------------------------------------

The supported TOML method remains ``er_ambipolar_method = "two_stage"``.
Existing input files need no changes to select the GPU refiner.

1. Evaluate :math:`G` on a uniform coarse electric-field grid. Record finite
   scan points satisfying the residual tolerance and adjacent finite samples
   with opposite signs. Scan-point roots are counted once. Keep at most
   ``er_ambipolar_max_roots`` candidates, in increasing scan order.
2. Refine each bracket, stopping converged candidates individually:

   - **CPU:** the existing safeguarded secant/bisection algorithm. A secant
     trial outside the bracket is replaced by its midpoint.
   - **GPU (CUDA or ROCm):** Chandrupatla's safeguarded inverse-quadratic
     interpolation and bisection algorithm. It retains an opposite-sign
     bracket and uses bisection when the interpolation is unsuitable.

The refiner is selected for the actual compiled execution platform through
`jax.lax.platform_dependent
<https://docs.jax.dev/en/latest/_autosummary/jax.lax.platform_dependent.html>`_.
Choosing CPU on a GPU-equipped machine still uses the CPU refiner. Other
platforms currently use the CPU algorithm. The GPU integration follows
`Chandrupatla (1997) <https://doi.org/10.1016/S0965-9978(96)00051-8>`_;
it does not call a SciPy root solver at runtime.

Both refiners share coarse bracketing, entropy selection, fixed-size outputs,
nonfinite handling and the same flux-query budget. The optional Python-only
``refinement="secant"`` or ``refinement="chandrupatla"`` argument of
``find_ambipolar_Er_min_entropy_jit_multires`` is available for explicit
comparisons; normal callers use ``"auto"``. This adds no TOML selector.

Parameters and termination
--------------------------

.. code-block:: toml

   [ambipolarity]
   er_ambipolar_method = "two_stage"
   er_ambipolar_entropy = "proxy"
   er_ambipolar_scan_min = -50.0
   er_ambipolar_scan_max = 50.0
   er_ambipolar_n_coarse = 80
   er_ambipolar_n_refine = 8
   er_ambipolar_max_roots = 3
   er_ambipolar_tol = 1.0e-6
   er_ambipolar_x_tol = 1.0e-6

``n_coarse`` is the number of uniform scan points. ``n_refine`` allows the
initial midpoint query plus at most that many additional refinement queries.
Chandrupatla uses the same total budget of ``n_refine + 1`` queries per active
bracket. The older ``er_ambipolar_maxiter`` key is accepted for compatibility
but does not override this budget.

The stopping criteria are :math:`|G|\leq\mathrm{tol}` or a bracket width
no larger than ``x_tol``. The latter is in kV/m; ``tol`` applies to the raw
charge-number-weighted particle flux and therefore depends on its physical
scale. Finite bracketed estimates are retained at the budget limit, even if
neither tolerance has been reached. Thus a finite output is not itself a
convergence guarantee. Two refiners may return different finite-budget
estimates of the same root.

Nonfinite refinement or selection values invalidate a candidate. Missing
entries are NaN, and a search without valid candidates returns a zero count
and a NaN selected root. Initialization then retains its incoming field.
Only a state point actually on the axis receives the axis special case;
the first finite-volume cell centre is solved normally.

The coarse grid must resolve the required branches: a sign-change search can
miss two crossings inside one interval, or a root that touches zero without
changing sign between samples. The root limit can also truncate candidates.
The existing scan/radial batching options are unchanged; GPU selection does
not enable new batching or change any physical resolution.

Selection among roots
---------------------

The chosen root minimizes the configured entropy metric over valid candidates:

.. math::

   E_r^*=\mathop{\rm arg\,min}_{E_r\in\{\text{roots}\}} S(E_r).

``[neoclassical].entropy_model`` names the registered family, while
``[ambipolarity].er_ambipolar_entropy`` selects ``"proxy"`` (the default)
or ``"full"``. Both are available for database and realtime NTX families.
The formulas, units, scope and extension contract are documented in
:doc:`entropy_models`. Entropy ranks the candidate roots; it is not a second
equation solved by the root finder or a proof of dynamical stability.

The private floating outer-edge initializer uses its established nearest-root
tracking policy rather than the entropy minimum.

Derivatives
------------

The transport/optimization selected-root AD path uses the implicit derivative
of a selected simple root:

.. math::

   \frac{\partial E_r^*}{\partial p}
   =-\frac{\partial G/\partial p}{\partial G/\partial E_r}
     \bigg|_{E_r=E_r^*}.

It does not differentiate through the coarse search, refinement iterations
or discrete root-selection decision. The GPU refiner changes how the primal
root is located; it does not replace this derivative rule. The no-root
fallback preserves the input field and its identity derivative. Branch
changes and degenerate roots are not smooth simple-root problems, and a
small iteration budget may leave an insufficiently converged primal root.

The saved-table GPU timing and memory measurements, their hardware limits,
and reproduction commands are in
``docs/benchmarks/ambipolarity_gpu_candidates_2026-11-09.md``. They do not
measure a complete transport reverse pass or establish an NTX solve speedup.
