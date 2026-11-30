Entropy Models and Root Selection
=================================

``NEOPAX/_entropy_models.py`` contains the entropy calculations and their
registry. These models evaluate a scalar selection metric from particle and
energy fluxes produced by the configured transport model. They do not
calculate NTX coefficients, rebuild geometry or advance a transport solution.

What is solved
---------------

At each radius, the ambipolarity solver first finds candidate electric fields
that satisfy zero radial charge flux:

.. math::

   G(r,E_r;p)=\sum_s Z_s\Gamma_s(r,E_r;p)=0.

Here :math:`Z_s=q_s/e`, :math:`\Gamma_s` is the radial particle flux and
:math:`p` denotes profiles and geometry. The entropy model then ranks the
valid candidates:

.. math::

   E_r^*=\mathop{\rm arg\,min}_{E_r\in\{\text{candidate roots}\}}S(r,E_r;p).

Thus the nonlinear equation being solved is ambipolarity. NEOPAX does not
solve :math:`S=0`, :math:`\partial S/\partial E_r=0`, or a separate entropy
evolution equation in this workflow. Minimization is a comparison over the
candidate roots, not a continuous search over all electric fields. This is
the implemented branch-selection policy; it does not establish dynamical
stability or uniqueness of the selected root.
Geometry/profile optimization objectives are configured separately; entropy
here selects the ambipolar branch.

Available families
-------------------

Each registry entry is identified by a flux-model family and a selection.
The built-in entries share their metric definitions; each implementation
supplies its own fluxes in the same units.

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Family
     - Proxy
     - Full
   * - ``ntx_database``
     - Available
     - Available
   * - ``ntx_scan_runtime``
     - Available
     - Available
   * - ``ntx_exact_lij_runtime``
     - Available
     - Available
   * - ``fluxes_r_file``
     - Available
     - Available

``ntx_scan_runtime`` builds a coefficient table from the current geometry
and interpolates it for flux evaluation. ``ntx_exact_lij_runtime`` instead
solves NTX on the local energy-grid queries. Entropy uses the supplied
fluxes in either case. The composed flux model and its configuration determine
which neoclassical, turbulent and classical contributions enter the metric.

Particle-flux proxy
-------------------

The default ``"proxy"`` selection, implemented by ``proxy_entropy``, is

.. math::

   S_{\rm proxy}=\sum_s|\Gamma_s|.

It retains the historical selection rule and requires only particle flux.
Its units are :math:`\mathrm{m}^{-2}\mathrm{s}^{-1}`. It is a transport proxy rather than
a thermodynamic entropy production rate. ``ntx_database_entropy`` remains
an alias for older Python callers, including callers using realtime fluxes.

Radial particle-plus-energy entropy
-----------------------------------

The ``"full"`` selection, implemented by ``full_entropy`` using
``thermodynamic_entropy_production``, evaluates

.. math::

   S_{\rm full}=\frac{\sigma_{\rm radial}}{k_B}
   =-\sum_s\left[\Gamma_s A_{1s}
          +\frac{Q_s}{1000\,T_s}A_{2s}\right],

.. math::

   A_{1s}=\frac{n_s'}{n_s}-\frac{3T_s'}{2T_s}-\frac{Z_sE_r}{T_s},
   \qquad A_{2s}=\frac{T_s'}{T_s}.

Primes denote physical radial derivatives. The numerical units are
:math:`T_s` in keV, :math:`E_r` in kV/m, :math:`\Gamma_s` in
:math:`\mathrm{m}^{-2}\mathrm{s}^{-1}`, and :math:`Q_s` in
:math:`\mathrm{eV}\,\mathrm{m}^{-2}\mathrm{s}^{-1}`. The factor 1000
converts temperature to eV, so the result has units
:math:`\mathrm{m}^{-3}\mathrm{s}^{-1}`. The thermodynamic expression and
the proxy therefore have different units and numerical scales.

NEOPAX's :math:`Q_s` is the kinetic-energy flux. If a model provides a
conductive heat flux :math:`q_s`, use the conversion

.. math::

   q_s=Q_s-\frac{5}{2}(1000\,T_s)\Gamma_s.

An equivalent expression in that convention is

.. math::

   S_{\rm full}=-\sum_s\left[
       \Gamma_s\left(A_{1s}+\frac{5}{2}A_{2s}\right)
       +\frac{q_s}{1000\,T_s}A_{2s}\right].

``"full"`` includes both radial particle and energy transport in the
selection metric. It is not a complete plasma entropy budget: external
heating, interspecies temperature exchange, parallel electric work and
viscous contributions are outside this calculation. It does not evolve the
thermodynamic entropy density. For background on the fluid entropy balance,
see `Entropy Production
<https://farside.ph.utexas.edu/teaching/plasma/lectures1/node51.html>`_; the
formula above uses NEOPAX's particle and kinetic-energy flux conventions.

No absolute value or clipping is applied to this metric. A negative value
remains visible for validation; flux/force conventions and omitted terms must
be considered before interpreting it as a complete entropy budget. Positive
temperatures are required; the flux/state preparation owns the temperature
floor. Full entropy requests heat flux at candidate roots, not across the
entire coarse electric-field scan.

Configuration and extension
---------------------------

The existing TOML keys select the family and metric independently:

.. code-block:: toml

   [neoclassical]
   flux_model = "ntx_exact_lij_runtime"
   entropy_model = "ntx_exact_lij_runtime"

   [ambipolarity]
   er_ambipolar_method = "two_stage"
   er_ambipolar_entropy = "full"  # "proxy" is the default

The same selection is used in standalone ambipolarity, transport
initialization and selected-root optimization. The private floating
outer-edge initializer retains its nearest-root tracking policy.

``get_entropy_model(family, selection="proxy")`` returns a registered
callable. Python extensions can override a family/selection pair using
``register_entropy_model(family, callable, selection="full")``. This does
not change the other selection or the other families.

A callable takes ``(state, fluxes)`` and returns a JAX scalar. During radial
selection, ``state.Er`` contains the candidate field and
``fluxes["radius_index"]`` identifies the current centre. Local payloads
provide ``Gamma`` and ``Gamma_total``; full entropy also receives ``Q``,
``Q_total``, ``temperature`` in keV and the forces ``A1`` and ``A2``.
Built-in calculations prefer the total-flux key when it is present and
non-None. They sum all supplied entries; callers preparing batched radii
must map the local calculation rather than accidentally reduce over radii.

Keep custom models JIT-compatible and avoid converting their result to a
Python ``float``. The selected-root AD rule differentiates the ambipolar
equation implicitly on the selected simple-root branch. It does not
differentiate through the entropy ``argmin``; ties and branch changes can
make the selected field nonsmooth. See :doc:`ambipolarity_methods` for the
root search, failure handling and derivative equation.
