"""Tests for the ao_grid HDF5 output in `atomic_femdvr.projector_output`."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from atomic_femdvr.projector_output import ao_grid_cutoff_index, write_ao_grid_hdf5
from atomic_femdvr.pseudo_atomic import PseudoAtomicInput, solve_pseudo_atomic


def _hydrogen(rs: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Normalised hydrogen 1s and 2p, u(r) = r R(r), as (l, n, u) channels."""
    u_1s = 2.0 * rs * np.exp(-rs)
    u_2p = rs**2 * np.exp(-rs / 2.0) / np.sqrt(24.0)
    return [(0, 0, u_1s), (1, 0, u_2p)]


def test_cutoff_index() -> None:
    """The kept grid is the shortest one whose tail norm is below the tolerance for all orbitals."""
    rs = np.logspace(-8, np.log10(60.0), 2001)
    rab = rs * np.log(rs[1] / rs[0])
    u = np.array([u for _, _, u in _hydrogen(rs)])
    for tol in (1e-6, 1e-10, 1e-14):
        ic = ao_grid_cutoff_index(rab, u, tol)
        tail = (u[:, ic + 1:]**2 * rab[ic + 1:]).sum(axis=1)
        tail_prev = (u[:, ic:]**2 * rab[ic:]).sum(axis=1)
        assert np.all(tail < tol)
        assert np.any(tail_prev >= tol)
    # the slower-decaying 2p orbital sets the cutoff
    assert ao_grid_cutoff_index(rab, u, 1e-10) == ao_grid_cutoff_index(rab, u[1:], 1e-10)


def test_write_ao_grid_hdf5(tmp_path: Path) -> None:
    """File follows the ao_grid schema; truncated orbitals keep their norm to within tail_tol."""
    rs = np.logspace(-8, np.log10(60.0), 2001)
    fname = tmp_path / "H_ao.h5"
    tol = 1e-10
    write_ao_grid_hdf5(str(fname), "H", rs, _hydrogen(rs), tail_tol=tol)

    with h5py.File(fname, "r") as f:
        assert f.attrs["format_version"] == 1
        assert f.attrs["length_unit"] == "bohr"
        assert f.attrs["radial_convention"] == "u = r R(r)"
        sp = f["species/H"]
        assert sp.attrs["symbol"] == "H"
        r, rab = sp["r"][()], sp["rab"][()]
        assert r[0] == rs[0] and len(r) < len(rs)
        assert np.allclose(rab, r * np.log(rs[1] / rs[0]))
        assert list(sp["channels"].keys()) == ["0", "1"]
        for key, (l, label) in {"0": (0, "s1"), "1": (1, "p1")}.items():
            ch = sp["channels"][key]
            assert (ch.attrs["l"], ch.attrs["n"], ch.attrs["label"]) == (l, 0, label)
            norm = (ch["u"][()]**2 * rab).sum()
            assert norm == pytest.approx(1.0, abs=2 * tol + 1e-12)


def test_write_ao_grid_hdf5_label_l6(tmp_path: Path) -> None:
    """Channels up to l = 6 get a spectroscopic letter ("i" for l = 6)."""
    rs = np.logspace(-8, np.log10(40.0), 1001)
    u = rs**7 * np.exp(-rs)
    u /= np.sqrt((u**2 * rs).sum() * np.log(rs[1] / rs[0]))
    write_ao_grid_hdf5(str(tmp_path / "x.h5"), "X", rs, [(6, 0, u)])
    with h5py.File(tmp_path / "x.h5", "r") as f:
        assert f["species/X/channels/0"].attrs["label"] == "i1"


def test_write_ao_grid_hdf5_needs_log_grid(tmp_path: Path) -> None:
    rs = np.linspace(0.01, 20.0, 101)
    with pytest.raises(ValueError, match="logarithmic"):
        write_ao_grid_hdf5(str(tmp_path / "x.h5"), "H", rs, _hydrogen(rs))


def test_pseudo_atomic_ao_grid_export(silicon_input_dict: dict, tmp_path: Path) -> None:
    """The pseudo-atom driver writes one ao_grid file per element with all (l, n) channels."""
    silicon_input_dict["output"] = {"output_wfc_ao_grid": True, "ao_grid_tail_tol": 1e-10}
    silicon_input_dict["confinement"] = {"type": "SoftStep", "rc": 6.0, "ri_factor": 0.5,
                                         "Vbarrier": 1.0, "polarization_mode": "SoftCoul",
                                         "softcoul_delta": 0.1}
    inp = PseudoAtomicInput(**silicon_input_dict)
    export_dir = tmp_path / "export"
    solve_pseudo_atomic(inp, ("scf", "nscf"), export_dir=str(export_dir))

    files = list(export_dir.glob("Si_*_ao.h5"))
    assert len(files) == 1
    lmax, nmax = inp.sysparams.lmax, inp.sysparams.nmax
    with h5py.File(files[0], "r") as f:
        sp = f["species/Si"]
        r, rab = sp["r"][()], sp["rab"][()]
        assert r[-1] < inp.solver.Rmax
        chans = sp["channels"]
        assert len(chans) == (lmax + 1) * (nmax + 1)
        for i in range(len(chans)):
            u = chans[str(i)]["u"][()]
            assert chans[str(i)].attrs["l"] == i // (nmax + 1)
            assert (u**2 * rab).sum() == pytest.approx(1.0, abs=1e-6)
