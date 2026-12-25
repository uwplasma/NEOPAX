"""Check the transport decks from the repository root, as in the README."""

from pathlib import Path

import h5py
import pytest
import toml


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("case", ["noHe_theta", "noHe_diffrax_kvaerno", "wHe_diffrax_kvaerno"])
def test_transport_database_matches_axes(case):
    deck = ROOT / "examples" / "Solve_Transport_Equations" / f"Solve_Transport_equations_{case}.toml"
    config = toml.load(str(deck))
    for key in ("vmec_file", "boozer_file"):
        assert (ROOT / config["geometry"][key]).is_file()
    with h5py.File(ROOT / config["neoclassical"]["neoclassical_file"], "r") as db:
        nr, nv = len(db["rho"]), len(db["nu_v"])
        assert db["Er"].shape[0] == nr
        for coefficient in ("D11", "D13", "D31", "D33"):
            assert db[coefficient].shape == (nr, nv, db["Er"].shape[1])


DECK_DIR = ROOT / "examples" / "Solve_Transport_Equations"


@pytest.mark.parametrize("deck", sorted(DECK_DIR.glob("*.toml")), ids=lambda p: p.name)
def test_transport_input_paths(deck):
    config = toml.load(str(deck))
    for section in ("geometry", "neoclassical"):
        for key, value in config[section].items():
            if key.endswith("_file"):
                assert (ROOT / value).is_file(), (section, key, value)
