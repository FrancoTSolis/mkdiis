"""Extrapolation of the Fock matrix: commutator DIIS (Pulay), ADIIS (Hu and Yang) and EDIIS (Kudin, Scuseria and
Cancès).

All return the extrapolated density together with the extrapolated Fock matrix, since the model-kernel
correction needs the density change of the Roothaan step, D_R - D_bar, and keep their last coefficients in self.c,
from which run_scf forms Gaussian's EDIIS/CDIIS combination.
"""
import numpy as np
from scipy.optimize import minimize


class CDIIS:
    """Pulay's DIIS: coefficients with sum 1 that minimize the norm of the extrapolated commutator."""

    def __init__(self, space=8):
        self.space = space
        self.F, self.D, self.E = [], [], []

    def update(self, F, D, err):
        self.F.append(F)
        self.D.append(D)
        self.E.append(err.ravel())
        if len(self.E) > self.space:
            self.F.pop(0), self.D.pop(0), self.E.pop(0)
        n = len(self.E)
        B = np.zeros((n + 1, n + 1))
        for i in range(n):
            for j in range(i + 1):
                B[i, j] = B[j, i] = np.dot(self.E[i], self.E[j])
        B[n, :n] = B[:n, n] = -1.0
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0
        w, v = np.linalg.eigh(B)
        keep = np.abs(w) > 1e-14 * np.abs(w).max()
        c = (v[:, keep] @ ((v[:, keep].T @ rhs) / w[keep]))[:n]
        self.c = c
        F_bar = sum(ci * Fi for ci, Fi in zip(c, self.F))
        D_bar = sum(ci * Di for ci, Di in zip(c, self.D))
        return F_bar, D_bar


class ADIIS:
    """Hu and Yang (2010): coefficients on the simplex that minimize the ARH energy model
    f(c) = 2 sum_i c_i <D_i - D_n, F_n> + sum_ij c_i c_j <D_i - D_n, F_j - F_n>."""

    def __init__(self, space=8):
        self.space = space
        self.F, self.D = [], []

    def update(self, F, D):
        self.F.append(F)
        self.D.append(D)
        if len(self.F) > self.space:
            self.F.pop(0), self.D.pop(0)
        n = len(self.F)
        Fn, Dn = self.F[-1], self.D[-1]
        dD = [(Di - Dn).ravel() for Di in self.D]
        dF = [(Fj - Fn).ravel() for Fj in self.F]
        a = np.array([np.dot(x, Fn.ravel()) for x in dD])
        B = np.array([[np.dot(x, y) for y in dF] for x in dD])
        B = 0.5 * (B + B.T)

        def fun(t):
            c = t ** 2 / np.dot(t, t)
            return 2.0 * a @ c + c @ B @ c

        t0 = np.full(n, 0.1)
        t0[-1] = 1.0
        t = minimize(fun, t0, method="BFGS", options=dict(gtol=1e-12, maxiter=500)).x
        c = t ** 2 / np.dot(t, t)
        self.c = c
        return sum(ci * Fi for ci, Fi in zip(c, self.F)), sum(ci * Di for ci, Di in zip(c, self.D))


class EDIIS:
    """Kudin, Scuseria and Cancès (2002): coefficients on the simplex that minimize the interpolated energy
    f(c) = sum_i c_i E_i - 1/4 sum_ij c_i c_j <D_i - D_j, F_i - F_j>.

    D_i are the total (restricted) or the stacked alpha and beta (unrestricted) density matrices and F_i = dE/dD_i,
    so that f(c) is the exact energy of the interpolated density for Hartree-Fock.  The minimum is searched by BFGS
    in squared variables c_i = t_i^2 / sum_k t_k^2, started from the lowest-energy point, the newest point and the
    centre of the simplex."""

    def __init__(self, space=8):
        self.space = space
        self.F, self.D, self.E = [], [], []

    def update(self, F, D, e):
        self.F.append(F)
        self.D.append(D)
        self.E.append(float(e))
        if len(self.F) > self.space:
            self.F.pop(0), self.D.pop(0), self.E.pop(0)
        n = len(self.F)
        M = np.array([[np.vdot(Di, Fj) for Fj in self.F] for Di in self.D])
        d = np.diag(M)
        Q = 0.25 * (d[:, None] + d[None, :] - M - M.T)
        es = np.array(self.E) - min(self.E)

        def fun(t):
            c = t ** 2 / np.dot(t, t)
            return es @ c - c @ Q @ c

        best = None
        for k in sorted({int(np.argmin(es)), n - 1, -1}):
            t0 = np.ones(n) if k < 0 else np.where(np.arange(n) == k, 1.0, 0.1)
            r = minimize(fun, t0, method="BFGS", options=dict(gtol=1e-12, maxiter=500))
            if best is None or r.fun < best.fun:
                best = r
        c = best.x ** 2 / np.dot(best.x, best.x)
        self.c = c
        return sum(ci * Fi for ci, Fi in zip(c, self.F)), sum(ci * Di for ci, Di in zip(c, self.D))
