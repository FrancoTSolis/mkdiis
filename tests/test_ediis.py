import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.optimize import minimize

from mkdiis import AuxHartreeModel, run_scf
from mkdiis.diis import EDIIS

WATER = "O 0.000 0.000 0.117; H 0.000 0.757 -0.467; H 0.000 -0.757 -0.467"
NO = "N 0.000 0.000 0.000; O 0.000 0.000 1.150"


def roothaan_densities(mf, n=4):
    """Densities of plain Roothaan steps from the core guess.  They oscillate, so the lowest energy of their
    interpolations lies inside the simplex, where it depends on the factor 1/4 of the EDIIS model."""
    d, dms = mf.get_init_guess(key="1e"), []
    for _ in range(n):
        dms.append(d)
        e, c = mf.eig(mf.get_fock(dm=d), mf.get_ovlp())
        d = mf.make_rdm1(c, mf.get_occ(e, c))
    return dms


@pytest.mark.parametrize("atom, spin", [(WATER, 0), (NO, 1)])
def test_ediis_minimizes_the_hartree_fock_energy_of_the_interpolated_density(atom, spin):
    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
    mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    dms = roothaan_densities(mf)
    ed = EDIIS()
    for d in dms:
        ed.update(mf.get_fock(dm=d), d, mf.energy_tot(d))

    def energy(t):
        c = t ** 2 / np.dot(t, t)
        return mf.energy_tot(sum(ci * di for ci, di in zip(c, dms)))

    e_ediis = energy(np.sqrt(ed.c))
    e_direct = minimize(energy, np.ones(len(dms)), method="BFGS", options=dict(gtol=1e-10)).fun
    assert abs(e_ediis - e_direct) < 1e-8
    assert e_ediis < min(mf.energy_tot(d) for d in dms) - 0.5


@pytest.mark.parametrize("accel", ["ediis", "ediis_cdiis"])
def test_ediis_variants_reach_the_diis_solution(gly, gly_rks, accel):
    dm0 = dft.RKS(gly, xc="b3lyp").get_init_guess(key="1e")
    for model in (None, AuxHartreeModel("spd")):
        res = run_scf(dft.RKS(gly, xc="b3lyp"), dm0, model=model, accel=accel)
        assert res["converged"] and abs(res["e_tot"] - gly_rks.e_tot) < 1e-7


def test_mo_energy_and_subspace_size(gly, gly_rks):
    mf = dft.RKS(gly, xc="b3lyp")
    res = run_scf(mf, mf.get_init_guess(), model=AuxHartreeModel("spd"), diis_space=15)
    assert res["converged"] and abs(res["e_tot"] - gly_rks.e_tot) < 1e-7
    occ = gly_rks.mo_occ > 0
    assert np.allclose(np.sort(res["mo_energy"])[occ], gly_rks.mo_energy[occ], atol=1e-5)
