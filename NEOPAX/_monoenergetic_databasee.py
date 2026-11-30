"""Monoenergetic coefficient tables, NTX/NTSS preparation and database selection.

Interpolation kernels and their AD pullbacks live in _monenergetic_interpolators.
"""

from collections.abc import Callable
import dataclasses
from functools import partial
from typing import Any

import h5py as h5
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

jax.config.update("jax_enable_x64", True)

D11_POSITIVE_FLOOR = 1.0e-20
DEL_R = 1.0e-3
NTSS1D_WIDTH = 16
DXNU = 0.05
XREF_L = 1.0e-8
GMIX_ER = 0.1
GMIX_NU = 0.2
X11_L = -12.0
X13_L = 0.0


def _floor_positive_d11(D11):
    d11 = jnp.asarray(D11)
    floor = jnp.asarray(D11_POSITIVE_FLOOR, dtype=d11.dtype)
    return jnp.where(d11 > floor, d11, floor)


def _read_ntx_arrays(file):
    """Read only the scan arrays consumed by coefficient preparation."""
    return {name: file[name][()] for name in ("rho", "nu_v", "Er", "drds", "D11", "D13", "D33")}


def _scaled_ntx_coefficients(nu_v, drds, D11, D13, D33):
    """Apply radial-coordinate and collision scaling without modifying input arrays."""
    d11, d13, d33 = map(jnp.asarray, (D11, D13, D33))
    drds = jnp.asarray(drds)[:, None, None]
    nu_v = jnp.asarray(nu_v)[None, :, None]
    return (
        _floor_positive_d11((d11 * jnp.square(drds)).astype(d11.dtype)),
        (d13 * drds).astype(d13.dtype),
        (d33 * nu_v).astype(d33.dtype),
    )


def _prepare_ntx_arrays(a_b, rho, nu_v, Er, drds, D11, D13, D33, *, divide_by_radius: bool = True):
    rho, nu_v, Er = map(jnp.asarray, (rho, nu_v, Er))
    d11, d13, d33 = _scaled_ntx_coefficients(nu_v, drds, D11, D13, D33)
    er_base = jnp.abs(Er[0, :])
    er_grid = jax.lax.cond(
        divide_by_radius,
        lambda: jnp.log10(jnp.maximum(1e-8, er_base[None, :] / jnp.maximum(a_b * rho[:, None], 1e-30))),
        lambda: jnp.broadcast_to(jnp.log10(jnp.maximum(1e-8, er_base)), (rho.size, er_base.size)),
    )
    return {
        "a_b": a_b, "rho": rho, "r_grid": a_b * rho, "nu_log": jnp.log10(nu_v),
        "Er_grid": er_grid.astype(jnp.float64), "D11_log": jnp.log10(d11),
        "D13": d13, "D33": d33, "Er_lower_limit": jnp.array(1e-8),
        "low_limit_r": jnp.array(1e-3 * a_b), "del_r": jnp.array(DEL_R),
    }


def _add_ntss1d_padding(data: dict) -> dict:
    er_grid = data["Er_grid"]
    d11 = data["D11_log"]
    d13 = data["D13"]
    d33 = data["D33"]
    n_er = int(er_grid.shape[1])
    width = max(NTSS1D_WIDTH, n_er)
    pad = max(0, width - n_er)
    data = dict(data)
    data["er_count_ntss1d"] = jnp.array(n_er, dtype=jnp.int32)
    data["gmix_er_ntss1d"] = jnp.array(0.1)
    data["Er_grid_ntss1d"] = jnp.pad(er_grid, ((0, 0), (0, pad)), constant_values=jnp.inf)
    data["D11_log_ntss1d"] = jnp.pad(d11, ((0, 0), (0, 0), (0, pad)), constant_values=0.0)
    data["D13_ntss1d"] = jnp.pad(d13, ((0, 0), (0, 0), (0, pad)), constant_values=0.0)
    data["D33_ntss1d"] = jnp.pad(d33, ((0, 0), (0, 0), (0, pad)), constant_values=0.0)
    return data


class _NTXTableReader:
    @classmethod
    def read_ntx(cls, a_b, ntx_file):
        """Load monoenergetic coefficients from an NTX HDF5 scan."""
        with h5.File(ntx_file, "r") as file:
            arrays = _read_ntx_arrays(file)
        return cls.read_data(a_b, **arrays)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class Monoenergetic(_NTXTableReader):
    """Generic coefficient table with legacy radial interpolation limits."""

    # note: assumes (psi, theta, zeta) coordinates, not (rho, theta, zeta)
    a_b: float  #int = eqx.field(static=True)
    D11_lower_limit: float
    Er_lower_limit: float
    Er_lower_limit_log : float
    low_limit_r : float
    r1_lim : float
    rmn2_lim: float
    r1 : float
    r2: float
    r3: float
    rnm3: float
    rnm2 : float
    rnm1: float
    rho: Float[Array,'...']
    nu_log : Float[Array,'...']
    Er_list: Float[Array,'...']
    D11_log: Float[Array,'...']
    D13 : Float[Array,'...']
    D33 : Float[Array,'...']

    def __init__(
        self,
        a_b: float,
        rho: Float[Array,'...'],
        nu_log : Float[Array,'...'],
        Er_list: Float[Array,'...'],
        D11_log: Float[Array,'...'],
        D13 : Float[Array,'...'],
        D33 : Float[Array,'...'],
        **kwargs,
    ):

        self.a_b=a_b
        self.rho=rho
        self.nu_log=nu_log
        self.Er_list=Er_list
        self.D11_log=D11_log
        self.D13=D13
        self.D33=D33

        # JAX dataclass pytree reconstruction may provide all derived fields
        # as keyword payload. If present, use it directly.
        derived_fields = [
            "D11_lower_limit",
            "Er_lower_limit",
            "Er_lower_limit_log",
            "low_limit_r",
            "r1_lim",
            "rmn2_lim",
            "r1",
            "r2",
            "r3",
            "rnm3",
            "rnm2",
            "rnm1",
        ]
        if all(name in kwargs for name in derived_fields):
            for name in derived_fields:
                setattr(self, name, kwargs[name])
            return

        self.D11_lower_limit=jnp.array(-12.0)
        self.Er_lower_limit=1.e-8
        self.Er_lower_limit_log=jnp.log10(1.e-8)
        self.low_limit_r=jnp.array(1.e-3*self.a_b)
        self.r1_lim=self.a_b*self.rho[1]
        self.rmn2_lim=self.a_b*self.rho[-2]
        self.r1=self.rho[0]*self.a_b
        self.r2=self.rho[1]*self.a_b
        self.r3=self.rho[2]*self.a_b
        self.rnm3=self.rho[-3]*self.a_b
        self.rnm2=self.rho[-2]*self.a_b
        self.rnm1=self.rho[-1]*self.a_b

    @classmethod
    def read_data(cls, a_b, rho, nu_v, Er, drds, D11, D13, D33):
        """Build a generic table from scan arrays without modifying them."""
        rho, nu_v, Er = map(jnp.asarray, (rho, nu_v, Er))
        d11, d13, d33 = _scaled_ntx_coefficients(nu_v, drds, D11, D13, D33)
        # Keep the generic loader's original near-axis coordinate convention.
        er_list = jnp.log10(jnp.maximum(1e-8, jnp.abs(Er[0, :])[None, :] / (a_b * rho[:, None])))
        return cls(
            a_b=a_b, rho=rho, nu_log=jnp.log10(nu_v), Er_list=er_list.astype(jnp.float64),
            D11_log=jnp.log10(d11), D13=d13, D33=d33,
        )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False, init=False)
class MonoenergeticRuntimeNTSS1D(Monoenergetic):
    """Live scan tables with the established radial NTSS1D query rule.

    Keep the same independent scan leaves as Monoenergetic. Derived query
    coordinates are views, so their cotangents fold through the recorded scan
    once, without retaining duplicate preprocessed tables.
    """

    @property
    def r_grid(self):
        return self.a_b * self.rho

    @property
    def Er_grid(self):
        return self.Er_list

    @property
    def Er_grid_ntss1d(self):
        pad = max(0, 16 - self.Er_list.shape[1])
        return jnp.pad(self.Er_list, ((0, 0), (0, pad)), constant_values=jnp.inf)

    @property
    def er_count_ntss1d(self):
        return self.Er_list.shape[1]

    @property
    def gmix_er_ntss1d(self):
        return 0.1

    @property
    def del_r(self):
        return 1.0e-3


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False, init=False)
class MonoenergeticLogErNoR(Monoenergetic):
    """Generic storage selecting the log-Er query kernel."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False, init=False)
class Monoenergetic3D(Monoenergetic):
    """Generic storage selecting the direct 3D query kernel."""


@dataclasses.dataclass(eq=False)
class _PreprocessedMonoenergetic(_NTXTableReader):
    a_b: float
    rho: Float[Array, "..."]
    r_grid: Float[Array, "..."]
    nu_log: Float[Array, "..."]
    Er_grid: Float[Array, "..."]
    D11_log: Float[Array, "..."]
    D13: Float[Array, "..."]
    D33: Float[Array, "..."]
    Er_lower_limit: float
    low_limit_r: float
    del_r: float

    @classmethod
    def read_data(cls, a_b, rho, nu_v, Er, drds, D11, D13, D33):
        return cls(**_prepare_ntx_arrays(a_b, rho, nu_v, Er, drds, D11, D13, D33))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class PreprocessedMonoenergetic3D(_PreprocessedMonoenergetic):
    """Prepared storage selecting the trilinear query kernel."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class PreprocessedMonoenergetic3DNTSSRadius(_PreprocessedMonoenergetic):
    """Prepared storage selecting NTSS radial interpolation."""


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class PreprocessedMonoenergetic3DNTSSRadiusNTSS1D(PreprocessedMonoenergetic3DNTSSRadius):
    Er_grid_ntss1d: Float[Array, "..."]
    D11_log_ntss1d: Float[Array, "..."]
    D13_ntss1d: Float[Array, "..."]
    D33_ntss1d: Float[Array, "..."]
    er_count_ntss1d: int
    gmix_er_ntss1d: float

    @classmethod
    def read_data(cls, a_b, rho, nu_v, Er, drds, D11, D13, D33):
        return cls(**_add_ntss1d_padding(_prepare_ntx_arrays(a_b, rho, nu_v, Er, drds, D11, D13, D33)))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class PreprocessedMonoenergetic3DNTSSRadiusNTSS1DFixedNU(PreprocessedMonoenergetic3DNTSSRadiusNTSS1D):
    """NTSS1D storage selecting the fixed-collisionality query kernel."""


def _prepare_ntss_arrays(
    a_b,
    rho,
    nu_v,
    Er,
    drds,
    D11,
    D13,
    D33,
    *,
    lc_fit_in=None,
    ag11_0_in=None,
    ag11_sq_in=None,
    aefld_u_in=None,
    aex_er_in=None,
    akn_in=None,
    air_in=None,
    xrm_in=None,
):
    rho = np.asarray(rho, dtype=float)
    nu_v = np.asarray(nu_v, dtype=float)
    Er = np.asarray(Er, dtype=float)
    drds = np.asarray(drds, dtype=float)
    D11 = np.asarray(D11, dtype=float).copy()
    D13 = np.asarray(D13, dtype=float).copy()
    D33 = np.asarray(D33, dtype=float).copy()

    n_r = rho.shape[0]
    n_nu = nu_v.shape[0]
    n_er = Er.shape[-1]
    n_total = n_nu * n_er
    max_groups = n_total

    r_grid = a_b * rho

    axnu0 = np.full((n_r, n_nu), 0.0, dtype=float)
    ag110 = np.full((n_r, n_nu), X11_L, dtype=float)
    ag130 = np.full((n_r, n_nu), X13_L, dtype=float)
    ag330 = np.full((n_r, n_nu), 0.0, dtype=float)
    nval0 = np.zeros(n_r, dtype=np.int32)

    axnu = np.full((n_r, n_total), 0.0, dtype=float)
    aref = np.full((n_r, n_total), np.log10(XREF_L), dtype=float)
    ag11 = np.full((n_r, n_total), X11_L, dtype=float)
    ag13 = np.full((n_r, n_total), X13_L, dtype=float)
    ag33 = np.full((n_r, n_total), 0.0, dtype=float)
    nvale = np.zeros(n_r, dtype=np.int32)

    axnuar = np.full((n_r, max_groups), 0.0, dtype=float)
    inulr = np.zeros((n_r, max_groups), dtype=np.int32)
    inugr = np.zeros((n_r, max_groups), dtype=np.int32)
    icnur = np.zeros(n_r, dtype=np.int32)
    lc_fit = np.asarray(
        np.zeros(n_r, dtype=bool) if lc_fit_in is None else lc_fit_in,
        dtype=bool,
    )
    ag11_0 = np.asarray(
        np.zeros(n_r, dtype=float) if ag11_0_in is None else ag11_0_in,
        dtype=float,
    )
    ag11_sq = np.asarray(
        np.ones(n_r, dtype=float) if ag11_sq_in is None else ag11_sq_in,
        dtype=float,
    )
    aefld_u = np.asarray(
        np.zeros(n_r, dtype=float) if aefld_u_in is None else aefld_u_in,
        dtype=float,
    )
    aex_er = np.asarray(
        np.ones(n_r, dtype=float) if aex_er_in is None else aex_er_in,
        dtype=float,
    )
    akn = np.asarray(
        np.ones(n_r, dtype=float) if akn_in is None else akn_in,
        dtype=float,
    )
    air = np.asarray(
        np.ones(n_r, dtype=float) if air_in is None else air_in,
        dtype=float,
    )
    xrm = np.asarray(
        np.full(n_r, float(np.max(r_grid) * 2.0) if n_r > 0 else 1.0, dtype=float)
        if xrm_in is None
        else xrm_in,
        dtype=float,
    )

    for ir in range(n_r):
        D11[ir, :, :] *= drds[ir] ** 2
        D13[ir, :, :] *= drds[ir]
        D33[ir, :, :] *= nu_v[:, None]
        D11[ir, :, :] = np.where(D11[ir, :, :] > D11_POSITIVE_FLOOR, D11[ir, :, :], D11_POSITIVE_FLOOR)

        finite_rows = []
        zero_rows = []
        for inu, nu in enumerate(nu_v):
            xnu = np.log10(max(1.0e-12, nu))
            for ier in range(n_er):
                xref_raw = abs(Er[0, ier]) / max(a_b * rho[ir], 1.0e-30)
                xer = np.log10(max(XREF_L, xref_raw))
                row = (
                    xnu,
                    xer,
                    np.log10(max(1.0e-20, abs(D11[ir, inu, ier]))),
                    D13[ir, inu, ier],
                    abs(D33[ir, inu, ier]),
                )
                if abs(Er[0, ier]) < XREF_L:
                    zero_rows.append((xnu, row[2], row[3], row[4]))
                finite_rows.append(row)

        if zero_rows:
            zero_rows.sort(key=lambda row: row[0])
        nv0 = min(len(zero_rows), n_nu)
        nval0[ir] = nv0
        for i, (xnu, g11, g13, g33) in enumerate(zero_rows[:nv0]):
            axnu0[ir, i] = xnu
            ag110[ir, i] = g11
            ag130[ir, i] = g13
            ag330[ir, i] = g33
        finite_rows.sort(key=lambda row: row[0])

        nve = len(finite_rows)

        icnu = 0
        pos = 0
        ml = 0
        while ml < nve:
            mg = ml
            xnuav = finite_rows[mg][0]
            while mg + 1 < nve and abs(finite_rows[mg + 1][0] - finite_rows[ml][0]) < DXNU:
                mg += 1
                xnuav += finite_rows[mg][0]
            noe = mg - ml + 1
            if noe > 2:
                start = pos
                end = pos + noe
                inulr[ir, icnu] = start
                inugr[ir, icnu] = end - 1
                axnuar[ir, icnu] = float(xnuav / noe)
                block_rows = sorted(finite_rows[ml : mg + 1], key=lambda row: row[1])
                for local_idx, (xnu, xer, g11, g13, g33) in enumerate(block_rows):
                    idx = start + local_idx
                    axnu[ir, idx] = xnu
                    aref[ir, idx] = xer
                    ag11[ir, idx] = g11
                    ag13[ir, idx] = g13
                    ag33[ir, idx] = g33
                pos = end
                icnu += 1
            ml = mg + 1

        icnur[ir] = icnu
        nvale[ir] = pos

    return {
        "a_b": a_b,
        "rho": jnp.asarray(rho),
        "r_grid": jnp.asarray(r_grid),
        "axnu0": jnp.asarray(axnu0),
        "ag110": jnp.asarray(ag110),
        "ag130": jnp.asarray(ag130),
        "ag330": jnp.asarray(ag330),
        "nval0": jnp.asarray(nval0),
        "axnu": jnp.asarray(axnu),
        "aref": jnp.asarray(aref),
        "ag11": jnp.asarray(ag11),
        "ag13": jnp.asarray(ag13),
        "ag33": jnp.asarray(ag33),
        "nvale": jnp.asarray(nvale),
        "axnuar": jnp.asarray(axnuar),
        "inulr": jnp.asarray(inulr),
        "inugr": jnp.asarray(inugr),
        "icnur": jnp.asarray(icnur),
        "x11_l": jnp.asarray(X11_L),
        "x13_l": jnp.asarray(X13_L),
        "xref_l": jnp.asarray(XREF_L),
        "gmix_er": jnp.asarray(GMIX_ER),
        "gmix_nu": jnp.asarray(GMIX_NU),
        "del_r": jnp.asarray(DEL_R),
        "lc_fit": jnp.asarray(lc_fit),
        "ag11_0_fit": jnp.asarray(ag11_0),
        "ag11_sq_fit": jnp.asarray(ag11_sq),
        "aefld_u_fit": jnp.asarray(aefld_u),
        "aex_er_fit": jnp.asarray(aex_er),
        "akn_fit": jnp.asarray(akn),
        "air_fit": jnp.asarray(air),
        "xrm_fit": jnp.asarray(xrm),
    }


@jax.tree_util.register_dataclass
@dataclasses.dataclass(eq=False)
class NTSSPreprocessedMonoenergetic:
    a_b: float
    rho: Float[Array, "..."]
    r_grid: Float[Array, "..."]
    axnu0: Float[Array, "..."]
    ag110: Float[Array, "..."]
    ag130: Float[Array, "..."]
    ag330: Float[Array, "..."]
    nval0: Float[Array, "..."]
    axnu: Float[Array, "..."]
    aref: Float[Array, "..."]
    ag11: Float[Array, "..."]
    ag13: Float[Array, "..."]
    ag33: Float[Array, "..."]
    nvale: Float[Array, "..."]
    axnuar: Float[Array, "..."]
    inulr: Float[Array, "..."]
    inugr: Float[Array, "..."]
    icnur: Float[Array, "..."]
    x11_l: float
    x13_l: float
    xref_l: float
    gmix_er: float
    gmix_nu: float
    del_r: float
    lc_fit: Float[Array, "..."]
    ag11_0_fit: Float[Array, "..."]
    ag11_sq_fit: Float[Array, "..."]
    aefld_u_fit: Float[Array, "..."]
    aex_er_fit: Float[Array, "..."]
    akn_fit: Float[Array, "..."]
    air_fit: Float[Array, "..."]
    xrm_fit: Float[Array, "..."]

    @classmethod
    def read_ntx(cls, geometry, ntx_file):
        with h5.File(ntx_file, "r") as file:
            arrays = _read_ntx_arrays(file)
            rho_db = np.asarray(arrays["rho"], dtype=float)
            n_r = rho_db.shape[0]
            geom_rho = np.asarray(geometry.rho_grid, dtype=float)

            def _interp_from_geometry(values):
                return np.interp(rho_db, geom_rho, np.asarray(values, dtype=float))

            optional = {}
            for h5_key, data_key, default in (
                ("lc_fit", "lc_fit_in", np.zeros(n_r, dtype=bool)),
                ("ag11_0", "ag11_0_in", np.zeros(n_r, dtype=float)),
                ("ag11_sq", "ag11_sq_in", np.ones(n_r, dtype=float)),
                ("aefld_u", "aefld_u_in", np.zeros(n_r, dtype=float)),
                ("aex_er", "aex_er_in", np.ones(n_r, dtype=float)),
                ("akn", "akn_in", None),
                ("air", "air_in", None),
            ):
                optional[data_key] = file[h5_key][()] if h5_key in file else default
            if optional["akn_in"] is None:
                optional["akn_in"] = _interp_from_geometry(geometry.curvature)
            if optional["air_in"] is None:
                optional["air_in"] = _interp_from_geometry(geometry.iota)
            optional["xrm_in"] = None
            for h5_key in ("xrm", "Rmajor", "major_radius"):
                if h5_key in file:
                    optional["xrm_in"] = file[h5_key][()]
                    break
            if optional["xrm_in"] is None:
                r = np.asarray(geometry.r_grid)
                eps = np.asarray(geometry.epsilon_t)
                R0 = float(geometry.R0)
                safe_eps = np.where(np.abs(eps) > 1e-12, eps, 1.0)
                local_R = np.where(np.abs(eps) > 1e-12, r / safe_eps, R0)
                local_R[0] = R0
                optional["xrm_in"] = _interp_from_geometry(local_R)
        return cls(**_prepare_ntss_arrays(a_b=geometry.a_b, **arrays, **optional))


# Database loading, type dispatch and geometry-scale coordinates.

MONOENERGETIC_KIND_GENERIC = "generic"
MONOENERGETIC_KIND_GENERIC_3D = "generic_3d"
MONOENERGETIC_KIND_GENERIC_LOGER_NO_R = "generic_loger_no_r"
MONOENERGETIC_KIND_PREPROCESSED_3D = "preprocessed_3d"
MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL = "preprocessed_3d_radial"
MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL_NTSS1D = "preprocessed_3d_radial_ntss1d"
MONOENERGETIC_KIND_PREPROCESSED_3D_NTSS1D_FIXED = "preprocessed_3d_ntss1d_fixed"
MONOENERGETIC_KIND_PREPROCESSED_NTSS = "preprocessed_ntss"


def normalize_interpolation_mode(mode: str | None) -> str:
    return str(mode or MONOENERGETIC_KIND_GENERIC).strip().lower()


MONOENERGETIC_KIND_BY_CLASS: dict[type[Any], str] = {
    MonoenergeticRuntimeNTSS1D: MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL_NTSS1D,
    PreprocessedMonoenergetic3DNTSSRadiusNTSS1DFixedNU: MONOENERGETIC_KIND_PREPROCESSED_3D_NTSS1D_FIXED,
    PreprocessedMonoenergetic3DNTSSRadiusNTSS1D: MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL_NTSS1D,
    PreprocessedMonoenergetic3DNTSSRadius: MONOENERGETIC_KIND_PREPROCESSED_3D_RADIAL,
    NTSSPreprocessedMonoenergetic: MONOENERGETIC_KIND_PREPROCESSED_NTSS,
    PreprocessedMonoenergetic3D: MONOENERGETIC_KIND_PREPROCESSED_3D,
    Monoenergetic3D: MONOENERGETIC_KIND_GENERIC_3D,
    MonoenergeticLogErNoR: MONOENERGETIC_KIND_GENERIC_LOGER_NO_R,
    Monoenergetic: MONOENERGETIC_KIND_GENERIC,
}


def _load_database_type(database_type: type[Any], geometry: Any, ntx_file: str):
    coordinates = geometry if database_type is NTSSPreprocessedMonoenergetic else geometry.a_b
    return database_type.read_ntx(coordinates, ntx_file)


MONOENERGETIC_LOADERS: dict[str, Callable[[Any, str], Any]] = {
    kind: partial(_load_database_type, database_type)
    for database_type, kind in MONOENERGETIC_KIND_BY_CLASS.items()
}


def load_monoenergetic_database(geometry: Any, ntx_file: str, interpolation_mode: str | None = None):
    mode = normalize_interpolation_mode(interpolation_mode)
    loader = MONOENERGETIC_LOADERS.get(mode)
    if loader is None:
        raise ValueError(
            f"Unknown monoenergetic interpolation_mode '{interpolation_mode}'. "
            f"Expected one of: {', '.join(sorted(MONOENERGETIC_LOADERS))}."
        )
    return loader(geometry, ntx_file)


def monoenergetic_database_kind(database: Any) -> str:
    for cls, kind in MONOENERGETIC_KIND_BY_CLASS.items():
        if isinstance(database, cls):
            return kind
    return MONOENERGETIC_KIND_GENERIC


def database_with_geometry_scale(database: Any, a_b: Any) -> Any:
    """Return a pure database view rebuilt for a new geometry scale.

    The database file contains fixed coefficient values.  Its interpolation
    coordinates and radius limits, however, contain ``a_b``.  A realtime
    geometry reverse must therefore not replace only the model geometry while
    retaining the old database object.

    This deliberately supports only the formats whose complete scale
    dependence is represented by their existing pytree leaves.  The NTSS
    preprocessed format additionally receives geometry-derived fit channels
    at load time and needs its own full reconstruction contract.
    """

    if isinstance(database, NTSSPreprocessedMonoenergetic):
        raise ValueError(
            "Realtime geometry replacement for preprocessed_ntss databases "
            "is not implemented: its fit channels depend on more than a_b."
        )

    old_a_b = jnp.asarray(database.a_b)
    new_a_b = jnp.asarray(a_b, dtype=old_a_b.dtype)
    log_scale_shift = jnp.log10(
        jnp.maximum(old_a_b, 1.0e-30) / jnp.maximum(new_a_b, 1.0e-30)
    )

    if isinstance(database, Monoenergetic):
        return dataclasses.replace(
            database,
            a_b=new_a_b,
            Er_list=database.Er_list + log_scale_shift,
            low_limit_r=jnp.asarray(1.0e-3, dtype=new_a_b.dtype) * new_a_b,
            r1_lim=new_a_b * database.rho[1],
            rmn2_lim=new_a_b * database.rho[-2],
            r1=database.rho[0] * new_a_b,
            r2=database.rho[1] * new_a_b,
            r3=database.rho[2] * new_a_b,
            rnm3=database.rho[-3] * new_a_b,
            rnm2=database.rho[-2] * new_a_b,
            rnm1=database.rho[-1] * new_a_b,
        )

    if isinstance(
        database,
        (
            PreprocessedMonoenergetic3D,
            PreprocessedMonoenergetic3DNTSSRadius,
        ),
    ):
        updates = {
            "a_b": new_a_b,
            "r_grid": new_a_b * database.rho,
            "Er_grid": database.Er_grid + log_scale_shift,
            "low_limit_r": jnp.asarray(1.0e-3, dtype=new_a_b.dtype) * new_a_b,
        }
        if isinstance(database, PreprocessedMonoenergetic3DNTSSRadiusNTSS1D):
            updates["Er_grid_ntss1d"] = jnp.where(
                jnp.isfinite(database.Er_grid_ntss1d),
                database.Er_grid_ntss1d + log_scale_shift,
                database.Er_grid_ntss1d,
            )
        return dataclasses.replace(database, **updates)

    raise TypeError(
        "Unsupported monoenergetic database type for realtime geometry "
        f"replacement: {type(database).__name__}."
    )
