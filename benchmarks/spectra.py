"""Spectral analysis of the DIIS and MK-DIIS steps at the converged SCF solution (Figure 7, Tables S10-S14).

H = Omega + K is the closed-shell orbital Hessian (the real TDDFT matrix A + B, a quarter of the energy Hessian) and
r(x) = H x the residual of a rotation x of the occupied orbitals.  To first order the Roothaan step from the
DIIS-extrapolated Fock matrix is x_new = x_bar - Omega^-1 r_bar, and the MK-DIIS step is
x_new = x_bar - (Omega + K~)^-1 r_bar.  For each preconditioner P (Omega for DIIS, Omega + K~ for a model) this script
computes
  - the extreme generalized eigenvalues of (H, P), whose spread sets the DIIS (= GMRES) iteration count,
  - the number of iterations of linear CDIIS (8 vectors, extrapolation from the second cycle) needed to reduce the
    residual by 1e-5, starting from the error after the first Roothaan step from the MINAO guess,
  - for selected models, the largest Rayleigh quotient v^t K~ v / v^t K_H v on the range of the model
    (<= 1 for a Coulomb-metric fit; above 1 proves that the model exceeds the Hartree kernel on some mode).

    python spectra.py <system> [--xc X] [--grid 99,590] [--solvent water] [--df jk] [--models s,spd,jfit,lowdin,mulliken]
                      [--full diis,spd] [--bound lowdin,mulliken,spd] [--at converged|first] [--out result.json]
                      [--diag --k 6 --spaces 8,15,200]

Systems are those of bench.py.  --diag adds, for the k extreme eigenvectors x of every preconditioner, the parts of
lambda - 1 = x^t (K - K~) x / x^t (Omega + K~) x: the effective gap x^t Omega x / x^t x, the Coulomb part x^t K_H x and
the exchange-correlation part x^t (K - K_H) x, the model parts x^t K~ x of the s and spd models, the weights of the
HOMO->LUMO rotation and of rotations within 1 eV of the gap, the participation ratio and the dipole of the density
change, and for unrestricted orbitals the charge share of the mode; the bound of eq 8, x^t (K_H - K~) x / x^t K~ x, for
the model preconditioners; and linear CDIIS with the subspaces in --spaces (200: no truncation in practice).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
from pyscf.data import radii
from pyscf.data.elements import charge as elem_charge
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh
from scipy.special import erf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

import mkdiis  # noqa: E402

HA = 27.211386


def converged_mf(spec, xc=None, grid=None, solvent=None, df=None, max_memory=4000):
    mol, xc0, _ = bench.make_system(spec)
    xc = xc or xc0
    mf = bench.make_mf(mol, xc, max_memory, solvent, grid)
    if df == "jk":
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    elif df == "none" and hasattr(mf, "with_df"):
        mf = mf.undo_df()
    if solvent:
        mf.with_solvent.equilibrium_solvation = True   # the SCF reaction field follows every density change
    mf.conv_tol = 1e-11
    mf.max_cycle = 300
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        # PySCF's DIIS does not reach 1e-11 for near-degenerate frontier orbitals (PBE ethylene twisted beyond 85 deg,
        # some tmQM triplets).  This driver's DIIS reaches the solution of the benchmark run (MK-DIIS if DIIS fails),
        # and the second-order solver tightens it within that basin.
        for model in (None, mkdiis.AuxHartreeModel("spd")):
            res = mkdiis.run_scf(mf, mf.get_init_guess(key="minao"), model=model, max_cycle=300)
            if res["converged"]:
                break
        else:
            raise RuntimeError("reference SCF did not converge")
        mo_e, mo_c = mf.eig(mf.get_fock(dm=res["dm"]), mf.get_ovlp())
        tight = mf.newton()
        tight.conv_tol = 1e-11
        tight.kernel(mo_c, mf.get_occ(mo_e, mo_c))
        if not tight.converged or abs(tight.e_tot - res["e_tot"]) > 1e-6:
            raise RuntimeError("reference SCF did not converge")
        mf.mo_energy, mf.mo_coeff, mf.mo_occ = tight.mo_energy, tight.mo_coeff, tight.mo_occ
        mf.e_tot, mf.converged = tight.e_tot, True
    return mf, xc


class ChargeModel:
    """Hartree kernel between atomic charges smeared as s Gaussians (exponent theta / R_cov^2), for the check of
    Proposition 2 (Table S11).

    proj = "mulliken": q_A = sum_{m in A} (dD S)_mm, K~ in the DFTB form v_mn = S_mn (u_A(m) + u_A(n)) / 2
    proj = "lowdin":   q_A = sum_{m in A} (S^1/2 dD S^1/2)_mm, v = S^1/2 diag(u_A(m)) S^1/2 (as in sTDA)
    with u = gamma q.
    """

    def __init__(self, proj="lowdin", theta=0.2):
        self.proj, self.theta = proj, theta

    def build(self, mol):
        z = np.array([elem_charge(mol.atom_symbol(i)) for i in range(mol.natm)])
        a = self.theta / radii.COVALENT[z] ** 2
        r = np.linalg.norm(mol.atom_coords()[:, None] - mol.atom_coords()[None], axis=-1)
        mu = np.sqrt(a[:, None] * a[None] / (a[:, None] + a[None]))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.W = np.where(r > 1e-8, erf(mu * r) / r, 2.0 * mu / np.sqrt(np.pi))
        self.aoslice = [slice(p0, p1) for _, _, p0, p1 in mol.aoslice_by_atom()]
        self.S = mol.intor("int1e_ovlp")
        w, v = np.linalg.eigh(self.S)
        self.S12 = (v * np.sqrt(w)) @ v.T
        self.naux = mol.natm
        return self

    def vo(self, Co, Cv):
        if self.proj == "mulliken":
            SCo, SCv = self.S @ Co, self.S @ Cv
            return np.array([0.5 * (SCv[sl].T @ Co[sl] + Cv[sl].T @ SCo[sl]) for sl in self.aoslice])
        XCo, XCv = self.S12 @ Co, self.S12 @ Cv
        return np.array([XCv[sl].T @ XCo[sl] for sl in self.aoslice])


class Ops:
    """Omega and the response kernel at the converged orbitals, or (at="first") at the orbitals of the first Roothaan
    step from the MINAO guess, where Omega + K is the linear response of one Roothaan step, not a Hessian."""

    restricted = True

    def __init__(self, mf, at="converged"):
        self.mf = mf
        mo_e, mo_c, mo_occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
        if at == "first":
            dm0 = mf.get_init_guess(key="minao")
            mo_e, mo_c = mf.eig(mf.get_fock(dm=dm0), mf.get_ovlp())
            mo_occ = mf.get_occ(mo_e, mo_c)
        o = mo_occ > 0
        self.Co, self.Cv = mo_c[:, o], mo_c[:, ~o]
        eo, ev = mo_e[o], mo_e[~o]
        self.om = np.maximum(ev[:, None] - eo[None, :], 1e-3).ravel()
        self.shape = (ev.size, eo.size)
        self.vind = mf.gen_response(mo_c, mo_occ, hermi=1)
        self.nH = 0

    def dm(self, x):
        d = 2.0 * self.Cv @ x.reshape(self.shape) @ self.Co.T
        return d + d.T

    def dm_total(self, x):
        return self.dm(x)

    def vo(self, v):
        return (self.Cv.T @ v @ self.Co).ravel()

    def H(self, x):
        self.nH += 1
        return self.om * x + self.vo(self.vind(self.dm(x)))

    def KH(self, x):
        return self.vo(self.mf.get_j(self.mf.mol, self.dm(x)))

    def frontier_weights(self, x):
        near = self.om < self.om.min() + 1.0 / HA
        return dict(w_homo_lumo=float(x[self.shape[1] - 1] ** 2), w_within_1ev=float(np.sum(x[near] ** 2)))


class OpsU:
    """Ops for unrestricted orbitals: x stacks the alpha and the beta rotations, and the density changes carry no factor
    2, so that Omega + K is the unrestricted A + B and the model on the total density is K~ = 2 B^t W B."""

    restricted = False

    def __init__(self, mf, at="converged"):
        self.mf = mf
        mo_e, mo_c, mo_occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
        if at == "first":
            dm0 = mf.get_init_guess(key="minao")
            mo_e, mo_c = mf.eig(mf.get_fock(dm=dm0), mf.get_ovlp())
            mo_occ = mf.get_occ(mo_e, mo_c)
        self.Co, self.Cv, self.shapes, oms = [], [], [], []
        for s in range(2):
            o = mo_occ[s] > 0
            self.Co.append(mo_c[s][:, o])
            self.Cv.append(mo_c[s][:, ~o])
            oms.append(np.maximum(mo_e[s][~o][:, None] - mo_e[s][o][None, :], 1e-3).ravel())
            self.shapes.append((int((~o).sum()), int(o.sum())))
        self.om, self.na = np.concatenate(oms), oms[0].size
        self.vind = mf.gen_response(mo_c, mo_occ, hermi=1)
        self.nH = 0

    def parts(self, x):
        return x[:self.na].reshape(self.shapes[0]), x[self.na:].reshape(self.shapes[1])

    def dm(self, x):
        d = np.array([self.Cv[s] @ xs @ self.Co[s].T for s, xs in enumerate(self.parts(x))])
        return d + d.transpose(0, 2, 1)

    def dm_total(self, x):
        return self.dm(x).sum(axis=0)

    def vo(self, v):
        return np.concatenate([(self.Cv[s].T @ v[s] @ self.Co[s]).ravel() for s in range(2)])

    def H(self, x):
        self.nH += 1
        return self.om * x + self.vo(self.vind(self.dm(x)))

    def KH(self, x):
        j = self.mf.get_j(self.mf.mol, self.dm_total(x))
        return self.vo(np.array([j, j]))

    def model_B(self, model):
        return np.hstack([model.vo(self.Co[s], self.Cv[s]).reshape(model.naux, -1) for s in range(2)]), np.sqrt(2.0)

    def frontier_weights(self, x):
        xa, xb = self.parts(x)
        near = self.om < self.om.min() + 1.0 / HA
        return dict(w_alpha=float(np.sum(xa ** 2)), w_beta=float(np.sum(xb ** 2)),
                    w_homo_lumo_alpha=float(xa[0, self.shapes[0][1] - 1] ** 2),
                    w_homo_lumo_beta=float(xb[0, self.shapes[1][1] - 1] ** 2), w_within_1ev=float(np.sum(x[near] ** 2)))

    def charge_share(self, x):
        """Coulomb energy of the total density change over that of the total and the spin density changes together:
        1 for a mode with equal alpha and beta changes, 0 for a mode that only moves spin."""
        d = self.dm(x)
        j = self.mf.get_j(self.mf.mol, d)
        ea, eb, eab = float(np.vdot(d[0], j[0])), float(np.vdot(d[1], j[1])), float(np.vdot(d[0], j[1]))
        tot, spin = ea + eb + 2.0 * eab, ea + eb - 2.0 * eab
        return tot / (tot + spin) if tot + spin > 0 else float("nan")


class Precond:
    """P = Omega + G^t G (G = W^1/2 2B, so that G^t G = 4 B^t W B = K~); L^-1 = (1 + Q Q^t)^-1/2 Omega^-1/2 with
    Q = Omega^-1/2 G^t, so that L^-1 H L^-t has the generalized eigenvalues of (H, P)."""

    def __init__(self, ops, model=None):
        self.om, self.G, self.U = ops.om, None, None
        if model is None:
            return
        if hasattr(ops, "model_B"):
            B, fac = ops.model_B(model)
        else:
            B, fac = model.vo(ops.Co, ops.Cv).reshape(model.naux, -1), 2.0
        w, v = np.linalg.eigh(0.5 * (model.W + model.W.T))
        Wh = (v * np.sqrt(np.maximum(w, 0.0))) @ v.T
        self.G = Wh @ (fac * B)
        U, s, _ = np.linalg.svd((self.G / np.sqrt(self.om)).T, full_matrices=False)
        keep = s > 1e-12 * max(s.max(), 1e-300)
        self.U, self.s = U[:, keep], s[keep]

    def Kt(self, x):
        return np.zeros_like(x) if self.G is None else self.G.T @ (self.G @ x)

    def _m(self, y, p):
        if self.U is None:
            return y
        return y + self.U @ (((1.0 + self.s ** 2) ** p - 1.0) * (self.U.T @ y))

    def Linv(self, y):
        return self._m(y / np.sqrt(self.om), -0.5)

    def LinvT(self, y):
        return self._m(y, -0.5) / np.sqrt(self.om)

    def solve(self, r):
        return self._m(r / np.sqrt(self.om), -1.0) / np.sqrt(self.om)


def extremes(ops, P, full, k=3, return_vecs=False):
    n = ops.om.size
    op = LinearOperator((n, n), matvec=lambda y: P.Linv(ops.H(P.LinvT(y))), dtype=float)

    def run(which, tol):
        n0, t = ops.nH, time.time()
        out = (np.array([]), np.zeros((n, 0)))
        for tol_i, it in ((tol, 15), (1e-2, 30)):
            try:
                out = eigsh(op, k=k, which=which, tol=tol_i, ncv=max(4 * k, 20), maxiter=it)
            except ArpackNoConvergence as err:
                out = err.eigenvalues, err.eigenvectors
            if len(out[0]):
                break
        if not len(out[0]):
            out = (np.array([np.nan]), np.zeros((n, 1)))
        print(f"  eigsh {which}: {ops.nH - n0} H products, {time.time() - t:.0f} s, {np.round(out[0], 4)}", flush=True)
        return out

    hi, vhi = run("LA", 1e-3)
    vtop = P.LinvT(vhi[:, np.nanargmax(hi)]) if np.isfinite(hi).any() else np.zeros(n)
    lo, vlo = run("SA", 1e-3) if full else (np.array([np.nan]), np.zeros((n, 1)))
    if return_vecs:
        ih, il = np.argsort(hi)[::-1], np.argsort(lo)
        return (hi[ih], [P.LinvT(vhi[:, j]) for j in ih]), (lo[il], [P.LinvT(vlo[:, j]) for j in il])
    return np.sort(hi)[::-1], np.sort(lo), vtop


def mode_info(mf, ops, models, x, lam, pre):
    """Parts of lambda - 1 for the generalized eigenvector x of (H, P); models: {name: Precond} of the model kernels."""
    x = x / np.linalg.norm(x)
    hx = ops.H(x)
    om = float(x @ (ops.om * x))
    k = float(x @ hx) - om
    kh = float(x @ ops.KH(x))
    kt = {name: float(np.sum((P.G @ x) ** 2)) for name, P in models.items()}
    dip = -np.einsum("xij,ji->x", mf.mol.intor("int1e_r"), ops.dm_total(x))
    out = dict(lam=float(lam), omega_ev=om * HA, k_ev=k * HA, kh_ev=kh * HA, kloc_ev=(k - kh) * HA,
               participation=float(1.0 / np.sum(x ** 4)), dipole_au=dip.tolist())
    out.update(ops.frontier_weights(x))
    if not ops.restricted:
        out["charge_share"] = ops.charge_share(x)
    out.update({f"kt_{name}_ev": v * HA for name, v in kt.items()})
    if pre in kt and kt[pre] > 0:
        out["eq8_rhs"] = (kh - kt[pre]) / kt[pre]
        out["lam_from_parts"] = 1.0 + (k - kt[pre]) / (om + kt[pre])
    elif pre == "diis":
        out["lam_from_parts"] = 1.0 + k / om
    return out


def bound_check(ops, P):
    """Largest v^t K~ v / v^t K_H v on span(G^t, Omega^-1 G^t) (Rayleigh-Ritz)."""
    G = P.G
    V, _ = np.linalg.qr(np.hstack([G.T, (G / ops.om).T]))
    KV = np.column_stack([ops.KH(V[:, j]) for j in range(V.shape[1])])
    A = V.T @ (G.T @ (G @ V))
    w, u = np.linalg.eigh(0.5 * (V.T @ KV + KV.T @ V))
    keep = w > 1e-10 * w.max()
    X = u[:, keep] / np.sqrt(w[keep])
    return float(sla.eigvalsh(X.T @ A @ X).max())


def linear_diis(ops, P, x0, space=8, start=1, rtol=1e-5, maxit=100):
    xs, rs, r0 = [], [], None
    x = x0.copy()
    for it in range(maxit):
        r = ops.H(x)
        nr = np.linalg.norm(r)
        r0 = nr if r0 is None else r0
        if nr < rtol * r0:
            return it
        xs.append(x), rs.append(r)
        if len(xs) > space:
            xs.pop(0), rs.pop(0)
        if it >= start:
            m = len(rs)
            Bm = np.zeros((m + 1, m + 1))
            for i in range(m):
                for j in range(i + 1):
                    Bm[i, j] = Bm[j, i] = rs[i] @ rs[j]
            Bm[m, :m] = Bm[:m, m] = -1.0
            rhs = np.zeros(m + 1)
            rhs[m] = -1.0
            c = np.linalg.lstsq(Bm, rhs, rcond=1e-14)[0][:m]
            xb, rb = sum(ci * xi for ci, xi in zip(c, xs)), sum(ci * ri for ci, ri in zip(c, rs))
        else:
            xb, rb = x, r
        x = xb - P.solve(rb)
    return maxit


def first_step_error(mf, ops):
    """Rotation (vo block in the converged-orbital basis) of the density after one Roothaan step from MINAO."""
    f = mf.get_fock(dm=mf.get_init_guess(key="minao"))
    e, c = mf.eig(f, mf.get_ovlp())
    dm1 = mf.make_rdm1(c, mf.get_occ(e, c))
    S = mf.get_ovlp()
    if not ops.restricted:
        return np.concatenate([(ops.Cv[s].T @ S @ dm1[s] @ S @ ops.Co[s]).ravel() for s in range(2)])
    return 0.5 * (ops.Cv.T @ S @ dm1 @ S @ ops.Co).ravel()


def dipole_share(mf, ops, x):
    """|mu_x| / |mu| of the density change of mode x (x is the long axis of the acenes)."""
    nx = np.linalg.norm(x)
    if nx == 0:
        return float("nan")
    mu = -np.einsum("xij,ji->x", mf.mol.intor("int1e_r"), ops.dm_total(x / nx))
    return float(abs(mu[0]) / (np.linalg.norm(mu) + 1e-30))


def make_model(name, mol):
    if name in ("lowdin", "mulliken"):
        return ChargeModel(proj=name).build(mol)
    return mkdiis.AuxHartreeModel({"jfit": "def2-universal-jfit"}.get(name, name)).build(mol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--xc")
    ap.add_argument("--grid")
    ap.add_argument("--solvent")
    ap.add_argument("--df", choices=["jk", "none"])
    ap.add_argument("--max_memory", type=int, default=4000)
    ap.add_argument("--models", default="s,spd,jfit")
    ap.add_argument("--full", default="diis,spd", help="preconditioners for which the lowest eigenvalues are computed")
    ap.add_argument("--bound", default="", help="models for the Rayleigh-Ritz check against the Hartree kernel")
    ap.add_argument("--at", default="converged", choices=["converged", "first"])
    ap.add_argument("--no_diis", action="store_true", help="skip the DIIS preconditioner (computed in another batch)")
    ap.add_argument("--diag", action="store_true", help="parts of lambda - 1 for every computed eigenvector (see top)")
    ap.add_argument("--k", type=int, default=3, help="number of extreme eigenvalues at each end")
    ap.add_argument("--spaces", default="8", help="subspaces of the linear CDIIS runs with --diag")
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    mf, xc = converged_mf(a.system, a.xc, a.grid, a.solvent, a.df, a.max_memory)
    ops = Ops(mf, a.at) if mf.mol.spin == 0 else OpsU(mf, a.at)
    t = time.time()
    ops.H(np.random.default_rng(0).standard_normal(ops.om.size))
    res = dict(system=a.system, xc=xc, grid=a.grid, solvent=a.solvent, df=a.df, at=a.at, nao=mf.mol.nao,
               nvo=int(ops.om.size), e_tot=float(mf.e_tot), t_scf=time.time() - t0, t_resp=time.time() - t,
               gap_eV=float(ops.om.min() * HA))
    if not ops.restricted:
        res.update(gap_alpha_eV=float(ops.om[:ops.na].min() * HA), gap_beta_eV=float(ops.om[ops.na:].min() * HA),
                   s2=float(mf.spin_square()[0]))
    print(json.dumps(res), flush=True)
    x0 = first_step_error(mf, ops) if a.at == "converged" else None
    full, bound = set(a.full.split(",")), set(filter(None, a.bound.split(",")))
    names = ([] if a.no_diis else ["diis"]) + [m for m in a.models.split(",") if m]
    res["pre"] = {}
    diag_models = {m: Precond(ops, make_model(m, mf.mol)) for m in ("s", "spd")} if a.diag else {}
    if a.diag:
        res["k"] = a.k
        res["nocc"] = int(ops.shape[1]) if ops.restricted else [s[1] for s in ops.shapes]
    for name in names:
        P = Precond(ops) if name == "diis" else diag_models.get(name) or Precond(ops, make_model(name, mf.mol))
        row, n0, t = {}, ops.nH, time.time()
        if x0 is not None:
            row["lin_diis"] = linear_diis(ops, P, x0)
            print(f"{name}: linear DIIS {row['lin_diis']} iterations, {time.time() - t:.0f} s", flush=True)
            if a.diag:
                row["lin_diis_spaces"] = {s: linear_diis(ops, P, x0, space=int(s)) for s in a.spaces.split(",")}
                print(f"  spaces {row['lin_diis_spaces']}", flush=True)
        if a.diag:
            (hi, vh), (lo, vl) = extremes(ops, P, name in full, k=a.k, return_vecs=True)
            vtop = vh[0]
            row["modes_top"] = [mode_info(mf, ops, diag_models, v, lam, name) for lam, v in zip(hi, vh)
                                if np.isfinite(lam)]
            if name in full:
                row["modes_bottom"] = [mode_info(mf, ops, diag_models, v, lam, name) for lam, v in zip(lo, vl)
                                       if np.isfinite(lam)]
        else:
            hi, lo, vtop = extremes(ops, P, name in full)
        row.update(lam_max=hi.tolist(), lam_min=lo.tolist(), cond=float(hi[0] / lo[0]))
        row["top_mode_xdip_share"] = dipole_share(mf, ops, vtop)
        if name in bound:
            t = time.time()
            row["bound_KtminusKH"] = bound_check(ops, P)
            print(f"  bound: {row['bound_KtminusKH']:.3e}, {time.time() - t:.0f} s", flush=True)
        row["nH"] = ops.nH - n0
        res["pre"][name] = row
        res["t_total"] = time.time() - t0
        print(name, json.dumps(row), flush=True)
        if a.out:
            with open(a.out + ".part", "w") as f:
                json.dump(res, f, indent=1)
    if a.out:
        os.replace(a.out + ".part", a.out)


if __name__ == "__main__":
    main()
