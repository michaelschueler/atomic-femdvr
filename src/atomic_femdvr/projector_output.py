import os

import h5py
import numpy as np

from atomic_femdvr.bessel_transform import bessel_integral
from atomic_femdvr.femdvr import FEDVR_Basis

_L_LETTERS = 'spdfghi'  # spectroscopic letters for l = 0..6

#----------------------------------------------------------
def write_wfc_pyimpurity(basis: FEDVR_Basis, psi: np.ndarray,
                         eigenvalues: dict[str, list[float]],
                         element: str, out_dir: str = './') -> None:
    """
    Write all-electron wavefunctions to HDF5 in the format expected by
    pyimpurity/dipole.py::read_radial_wf.

    HDF5 layout (one group per bound orbital)
    -----------------------------------------
    /{label}/r    float64 (N,)   radial grid (Bohr)
    /{label}/wf   float64 (N,)   u(r) = r·R(r)
    group attribute  'convention' = 'u'

    Each element [xp[ie], xp[ie+1]] is evaluated at 2*ng equally spaced
    points via the Legendre spectral expansion of the DVR wavefunction.
    Adjacent elements share a boundary point; duplicates are dropped on
    the left so the assembled grid has ne*(2*ng) - (ne-1) = ne*(2*ng-1)+1
    unique points.

    Parameters
    ----------
    basis        : FEDVR_Basis used for the calculation
    psi          : wavefunction array, shape (lmax+1, nmax+1, ngrid)
    eigenvalues  : dict returned by FullAtomDFT.get_bound_states(),
                   maps str(l) -> list of bound eigenvalues (used only to
                   determine how many bound states exist per channel)
    element      : element symbol (used for the filename)
    out_dir      : output directory
    """
    ne = basis.ne
    ng = basis.ng
    xp = basis.xp
    nfine = 2 * ng  # points per element (including both endpoints)

    # Build fine radial grid once — shared by all orbitals
    r_parts = []
    for ie in range(ne):
        xred = np.linspace(-1.0, 1.0, nfine)
        r_part = xp[ie] + 0.5 * (xp[ie + 1] - xp[ie]) * (xred + 1.0)
        r_parts.append(r_part if ie == 0 else r_part[1:])
    r_fine = np.concatenate(r_parts)

    os.makedirs(out_dir, exist_ok=True)
    fname = os.path.join(out_dir, f"{element}_wfc_ae.h5")

    with h5py.File(fname, 'w') as f:
        f.attrs['convention'] = 'u'
        f.attrs['element'] = element

        lmax = psi.shape[0] - 1
        for l in range(lmax + 1):
            n_bound = len(eigenvalues.get(str(l), []))
            l_letter = _L_LETTERS[l]

            for ib in range(n_bound):
                n = l + 1 + ib          # principal quantum number
                label = f"{n}{l_letter}"
                psi_grid = psi[l, ib, :]

                # Legendre interpolation element-by-element
                psi_parts = []
                for ie in range(ne):
                    phi_elem = psi_grid[ie * ng : ie * ng + ng + 1]
                    c_elem = basis.leg.to_spectral(phi_elem)
                    xred = np.linspace(-1.0, 1.0, nfine)
                    psi_part = np.polynomial.legendre.legval(xred, c_elem)
                    psi_parts.append(psi_part if ie == 0 else psi_part[1:])
                psi_fine = np.concatenate(psi_parts)

                grp = f.create_group(label)
                grp.create_dataset('r', data=r_fine)
                grp.create_dataset('wf', data=psi_fine)
                grp.attrs['convention'] = 'u'
                grp.attrs['n'] = n
                grp.attrs['l'] = l
#----------------------------------------------------------
def write_projector_file(basis: FEDVR_Basis, phi: np.ndarray,
                         elem:str, tag:str, nr:int = 1001, rmin:float=1.0e-8,
                         bessel_method:str = 'simpson', bessel_npoints:int = 41,
                         qgrid:np.ndarray | None = None, rpow:int = 1,
                         out_dir:str = './', output_format:str = 'qe',
                         tail_tol:float = 1.0e-10) -> None:

    if output_format.lower() == 'ao_grid':
        if nr % 2 == 0:
            nr += 1
        rs = np.logspace(np.log10(rmin), np.log10(basis.xp[-1]), nr)
        lmax = phi.shape[0] - 1
        nmax = phi.shape[1] - 1
        channels = [(l, n, basis.interpolate(phi[l, n, :], rs))
                    for l in range(lmax + 1) for n in range(nmax + 1)]
        write_ao_grid_hdf5(os.path.join(out_dir, f"{elem}_{tag}_ao.h5"), elem, rs, channels,
                           tail_tol=tail_tol)

    elif output_format.lower() == 'qe':
        # Quantum ESPRESSO format
        lmax = phi.shape[0] - 1
        nmax = phi.shape[1] - 1

        # check if nr is odd
        if nr % 2 == 0:
            nr += 1

        Rmax = basis.xp[-1]
        rs = np.logspace(np.log10(rmin), np.log10(Rmax), nr)

        # interpolate wavefunctions onto rs grid
        larr = []
        psi_interp = np.zeros([lmax + 1, nmax + 1, nr])
        for l in range(lmax + 1):
            for n in range(nmax + 1):
                psi_interp[l, n, :] = basis.interpolate(phi[l, n, :], rs)
                larr.append(l)

        nproj = len(larr)
        psi_interp = psi_interp.reshape(nproj, nr)

        write_projector_qe(out_dir, elem, tag, larr, psi_interp, rs)

    elif output_format.lower() == 'hdf5':

        write_projector_hdf5(out_dir, elem, tag, phi, basis)

    elif output_format.lower() == 'bessel' and qgrid is not None:


        lmax = phi.shape[0] - 1
        nmax = phi.shape[1] - 1
        phi_bessel = np.zeros([ lmax+1, nmax+1, len(qgrid)])

        for l in range(lmax + 1):
            for n in range(nmax + 1):
                phi_bessel[l, n, :] = bessel_integral(
                    basis, l, rpow, qgrid, phi[l, n, :],
                    npoints=bessel_npoints, method=bessel_method)


        write_bessel_hdf5(out_dir, elem, tag, phi_bessel, qgrid)

    else:
        raise ValueError(f"Unknown output format: {output_format}. "
                         "Supported formats are 'qe', 'hdf5', 'ao_grid', 'bessel'.")

#----------------------------------------------------------
def write_projector_qe(out_dir:str, elem:str, tag:str, proj_l:list,
                       phi:np.ndarray, rs:np.ndarray) -> None:
    fname = os.path.join(out_dir, f"{elem}_{tag}_qe.dat")

    nproj = phi.shape[0]
    nr = len(rs)

    with open(fname, 'w') as f:
        f.write(f"{nr} {nproj} \n")
        for j in range(nproj):
            f.write(f"{proj_l[j]} ")
        f.write("\n")
        for i, r in enumerate(rs):
            x = np.log(r)
            s = f"{x}  {r} "
            for j in range(nproj):
                s += f"{phi[j, i]} "
            f.write(s + "\n")
#----------------------------------------------------------
AO_GRID_FORMAT_VERSION = 1

def ao_grid_cutoff_index(rab: np.ndarray, u: np.ndarray, tail_tol: float) -> int:
    """
    Index of the last grid point kept in the ao_grid output.

    The grid ends at the first point i where, for every orbital, the norm beyond it,
    sum_{j > i} u_j**2 rab_j, is below ``tail_tol``.

    Parameters
    ----------
    rab      : integration weights of the radial grid, shape (nr,)
    u        : orbitals u(r) = r R(r) on that grid, shape (nchan, nr)
    tail_tol : largest norm allowed beyond the last kept point
    """
    w = np.atleast_2d(u)**2 * rab
    # tail[:, i] = sum_{j > i} w[:, j]
    tail = np.cumsum(w[:, ::-1], axis=1)[:, ::-1] - w
    ok = np.all(tail < tail_tol, axis=0)
    return int(np.argmax(ok)) if ok.any() else len(rab) - 1


def write_ao_grid_hdf5(fname: str, elem: str, rs: np.ndarray,
                       channels: list[tuple[int, int, np.ndarray]],
                       tail_tol: float = 1.0e-10) -> None:
    """
    Write orbitals in the HDF5 format read by the ao_grid library (one species per file).

    HDF5 layout
    -----------
    /                      attrs: format_version, length_unit = "bohr",
                                  radial_convention = "u = r R(r)"
    /species/{elem}/       attrs: symbol, tail_tol, generator
        r       (nr)       logarithmic radial grid (bohr); r_c is its last point
        rab     (nr)       integration weights dr = r d(ln r)
        channels/{i}/      attrs: l, n (index within l, 0-based), label (e.g. "d1")
            u   (nr)       u(r) = r R(r)

    The input grid ``rs`` must be logarithmic. It is cut where every orbital's norm beyond
    the last point drops below ``tail_tol`` (``ao_grid_cutoff_index``).

    Parameters
    ----------
    fname    : output file
    elem     : element symbol, used as the species name
    rs       : logarithmic radial grid (bohr), shape (nr,)
    channels : (l, n, u) per orbital, in the order ao_grid should use
    tail_tol : largest norm allowed beyond the last grid point
    """
    from atomic_femdvr.version import VERSION

    dlog = np.diff(np.log(rs))
    if not np.allclose(dlog, dlog[0], rtol=1.0e-8):
        raise ValueError("write_ao_grid_hdf5 needs a logarithmic radial grid")
    rab = rs * dlog[0]
    u_all = np.array([u for _, _, u in channels])
    ic = ao_grid_cutoff_index(rab, u_all, tail_tol)
    nr = ic + 1

    with h5py.File(fname, 'w') as f:
        f.attrs['format_version'] = AO_GRID_FORMAT_VERSION
        f.attrs['length_unit'] = 'bohr'
        f.attrs['radial_convention'] = 'u = r R(r)'
        sp = f.create_group(f'species/{elem}')
        sp.attrs['symbol'] = elem
        sp.attrs['tail_tol'] = tail_tol
        sp.attrs['generator'] = f'atomic_femdvr {VERSION}'
        sp.create_dataset('r', data=rs[:nr])
        sp.create_dataset('rab', data=rab[:nr])
        for i, (l, n, u) in enumerate(channels):
            ch = sp.create_group(f'channels/{i}')
            ch.attrs['l'] = l
            ch.attrs['n'] = n
            ch.attrs['label'] = f'{_L_LETTERS[l]}{n + 1}'
            ch.create_dataset('u', data=u[:nr])

    norms = (u_all[:, :nr]**2 * rab[:nr]).sum(axis=1)
    print(f"ao_grid output {fname}: r_c = {rs[ic]:.4f} bohr ({nr} points), "
          f"norms {norms.min():.10f} .. {norms.max():.10f}")
#----------------------------------------------------------
def write_projector_hdf5(out_dir:str, elem:str, tag:str,
                         phi:np.ndarray, basis:FEDVR_Basis) -> None:

    fname = os.path.join(out_dir, f"{elem}_{tag}_wfc.h5")

    with h5py.File(fname, 'w') as f:
        f.attrs['ne'] = basis.ne
        f.attrs['ng'] = basis.ng
        f.attrs['lmax'] = phi.shape[0] - 1
        f.attrs['nmax'] = phi.shape[1] - 1
        f.create_dataset('xp', data=basis.xp)
        f.create_dataset('wf', data=phi)
#----------------------------------------------------------
def write_bessel_hdf5(out_dir:str, elem:str, tag:str,
                       phi_bessel:np.ndarray, qgrid:np.ndarray) -> None:

    fname = os.path.join(out_dir, f"{elem}_{tag}_bessel.h5")

    with h5py.File(fname, 'w') as f:
        f.attrs['lmax'] = phi_bessel.shape[0] - 1
        f.attrs['nmax'] = phi_bessel.shape[1] - 1
        f.create_dataset('qgrid', data=qgrid)
        f.create_dataset('wf_bessel', data=phi_bessel)
