"""JAX entropy calculations registered by flux-model family and selection.

Models take (state, fluxes) and return a scalar. Local flux payloads include
radius_index; full entropy additionally requires temperature, A1 and A2.
"""

from typing import Callable
import jax.numpy as jnp

ENTROPY_MODEL_REGISTRY: dict[tuple[str, str], Callable] = {}


def _entropy_key(name, selection):
    selection = str(selection).strip().lower()
    if selection not in {"proxy", "full"}:
        raise ValueError("er_ambipolar_entropy must be proxy or full.")
    return str(name).strip().lower(), selection


def register_entropy_model(name: str, builder: Callable, selection="proxy") -> None:
    ENTROPY_MODEL_REGISTRY[_entropy_key(name, selection)] = builder


def get_entropy_model(name: str, selection="proxy") -> Callable:
    key = _entropy_key(name, selection)
    if key not in ENTROPY_MODEL_REGISTRY:
        raise ValueError(f"Unknown entropy model '{name}' with selection '{key[1]}'.")
    return ENTROPY_MODEL_REGISTRY[key]


def _flux_component(fluxes, name):
    for key in (f"{name}_total", name):
        value = fluxes.get(key)
        if value is not None:
            return value
    raise ValueError(f"Flux model did not return '{name}' or '{name}_total'.")


def proxy_entropy(state, fluxes, **kwargs):
    """Particle-flux proxy, shared by database and realtime flux families."""
    return jnp.sum(jnp.abs(_flux_component(fluxes, "Gamma")))


ntx_database_entropy = proxy_entropy  # Compatibility with older Python callers.


def thermodynamic_entropy_production(gamma, energy_flux, temperature_keV, a1, a2):
    """Radial transport entropy production divided by k_B, in m^-3 s^-1.

    NEOPAX's Q is the kinetic-energy flux in eV m^-2 s^-1, not the
    conductive heat flux with enthalpy subtracted. Its conjugate forces are
    A1 = dln(n)/dr - 3/2 dln(T)/dr - Z Er[kV/m]/T[keV] and A2 = dln(T)/dr.
    Thus sigma/k_B = -sum(Gamma*A1 + Q/(1000*T[keV])*A2). No absolute value
    or clipping is applied; negative values remain visible for validation.
    Parallel work, collisional temperature equilibration and external sources
    are not included in this radial particle-plus-energy transport metric.
    """
    return -jnp.sum(gamma * a1 + energy_flux / (1.0e3 * temperature_keV) * a2)


def full_entropy(state, fluxes, **kwargs):
    """Full radial particle-plus-energy metric from a local flux payload."""
    return thermodynamic_entropy_production(
        _flux_component(fluxes, "Gamma"), _flux_component(fluxes, "Q"),
        fluxes["temperature"], fluxes["A1"], fluxes["A2"])


for _family in ("ntx_database", "ntx_exact_lij_runtime", "ntx_scan_runtime", "fluxes_r_file"):
    register_entropy_model(_family, proxy_entropy, "proxy")
    register_entropy_model(_family, full_entropy, "full")
