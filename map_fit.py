"""
MAP fit of model parameters with physical priors, in prior-whitened coordinates.

Follows the design of the lab's `qilc` package (qilc.params / qilc.fit), re-implemented
here for this repo's models and Python/SciPy versions.

Priors and whitened coordinates z (the prior is a standard normal in z):
    normal:     z = (theta - nominal) / sigma
    lognormal:  z = (ln theta - ln nominal) / sigma        (sigma of ln theta; theta > 0)

MAP objective over every measurement so far:
    z_hat = argmin  sum_k || W_k^(1/2) (y_k - y_k(theta(z))) ||^2  +  ||z||^2
with binomial weights W = shots / (1 - y^2) for +/-1 observables. Solved by
scipy.optimize.least_squares (trust-region Gauss-Newton) on the stacked residual
[W^(1/2)(y - y(z)); z].

Global search (first fit):
  * prior scan: the cost at `n_scan` Sobol draws from the prior; the fit is also run
    from the `scan_starts` lowest;
  * ridge check: the Hessian of the cost at z0 by central differences; along each
    eigen-direction whose curvature is below the prior's own (+2), i.e. where the data
    curvature is negative, the cost is line-searched on both sides and the fit is run
    from there. This catches mirror basins that Gauss-Newton (which only sees J^T J)
    cannot see from a ridge, e.g. +phi vs -phi of a qubit parked at a sweet spot.
The lowest minimum wins; all minima are reported.

Identifiability: with A = W^(1/2) dy/dz at the optimum, the posterior covariance in z is
(A^T A + I)^-1. A parameter whose posterior sigma in z stays ~1 was not determined by
the data (post/prior ~ 1); the whitened singular values s of A say how many directions
the data fixes (effective parameters sum s^2 / (1 + s^2)).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import norm, qmc

__all__ = ["Parameter", "ParameterSet", "FitResult", "MapFitter"]


# --------------------------------------------------------------------------- #
# Priors
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Parameter:
    """One model parameter with a prior.

    name: parameter name understood by the model's setter (e.g. "M[1,0]", "chi").
    nominal: prior mean (normal) or median (lognormal).
    sigma: prior sigma of theta (normal) or of ln theta (lognormal).
    """
    name: str
    nominal: float
    sigma: float
    prior: str = "normal"
    unit: str = ""

    def __post_init__(self):
        if self.prior not in ("normal", "lognormal"):
            raise ValueError(f"{self.name}: prior must be 'normal' or 'lognormal'")
        if not self.sigma > 0:
            raise ValueError(f"{self.name}: sigma must be > 0")
        if self.prior == "lognormal" and not self.nominal > 0:
            raise ValueError(f"{self.name}: lognormal prior needs nominal > 0")

    @classmethod
    def normal(cls, name, nominal, sigma=None, sigma_rel=None, unit=""):
        if (sigma is None) == (sigma_rel is None):
            raise ValueError(f"{name}: give exactly one of sigma, sigma_rel")
        return cls(name, nominal, abs(sigma_rel * nominal) if sigma is None else sigma, "normal", unit)

    @classmethod
    def lognormal(cls, name, nominal, factor, unit=""):
        """theta within nominal x/ factor at 1 sigma."""
        return cls(name, nominal, math.log(factor), "lognormal", unit)

    def to_z(self, v):
        if self.prior == "lognormal":
            return (math.log(v) - math.log(self.nominal)) / self.sigma
        return (v - self.nominal) / self.sigma

    def from_z(self, z):
        if self.prior == "lognormal":
            return self.nominal * math.exp(self.sigma * z)
        return self.nominal + self.sigma * z

    def dtheta_dz(self, z):
        return self.sigma * self.from_z(z) if self.prior == "lognormal" else self.sigma


class ParameterSet:
    def __init__(self, parameters):
        self.parameters = tuple(parameters)
        if len({p.name for p in self.parameters}) != len(self.parameters):
            raise ValueError("duplicate parameter names")

    def __len__(self): return len(self.parameters)
    def __iter__(self): return iter(self.parameters)

    @property
    def names(self): return [p.name for p in self.parameters]
    @property
    def nominal(self): return np.array([p.nominal for p in self.parameters])

    def to_z(self, theta): return np.array([p.to_z(v) for p, v in zip(self.parameters, theta)])
    def from_z(self, z): return np.array([p.from_z(v) for p, v in zip(self.parameters, z)])
    def dtheta_dz(self, z): return np.array([p.dtheta_dz(v) for p, v in zip(self.parameters, z)])

    def prior_sigma_theta(self, z):
        """Prior sigma in theta units (at theta(z) for lognormal)."""
        return np.array([p.sigma if p.prior == "normal" else p.sigma * p.from_z(v)
                         for p, v in zip(self.parameters, z)])

    def table(self):
        rows = [f"{'parameter':<16}{'prior':>10}{'nominal':>12}{'sigma':>12}"]
        for p in self.parameters:
            s = f"x/{math.exp(p.sigma):.3g}" if p.prior == "lognormal" else f"{p.sigma:.3g}"
            rows.append(f"{p.name:<16}{p.prior:>10}{p.nominal:>12.6g}{s:>12}")
        return "\n".join(rows)


# --------------------------------------------------------------------------- #
# Fit result
# --------------------------------------------------------------------------- #
@dataclass
class FitResult:
    names: list
    theta: np.ndarray
    z: np.ndarray
    cov_z: np.ndarray
    theta_sigma: np.ndarray       # posterior sigma of theta (linearized)
    prior_sigma: np.ndarray       # prior sigma of theta
    z_sigma: np.ndarray           # posterior sigma in prior units (1 = no information)
    singular_values: np.ndarray   # of W^(1/2) dy/dz
    chi2: float
    dof: float
    n_data: int
    evaluations: int
    seconds: float
    minima: list = field(default_factory=list)
    scanned: bool = False

    @property
    def chi2_per_dof(self): return self.chi2 / self.dof if self.dof > 0 else float("nan")

    @property
    def effective_parameters(self):
        s2 = self.singular_values ** 2
        return float(np.sum(s2 / (1 + s2)))

    def table(self):
        rows = [f"{'parameter':<16}{'fit':>14}{'± post':>12}{'± prior':>12}{'post/prior':>12}"]
        for i, n in enumerate(self.names):
            rows.append(f"{n:<16}{self.theta[i]:>14.6g}{self.theta_sigma[i]:>12.3g}"
                        f"{self.prior_sigma[i]:>12.3g}{self.z_sigma[i]:>12.3f}")
        rows.append(f"chi2/dof = {self.chi2:.4g}/{self.dof:.1f} = {self.chi2_per_dof:.3g}; "
                    f"effective parameters {self.effective_parameters:.2f}; whitened singular values "
                    + " ".join(f"{s:.3g}" for s in self.singular_values))
        return "\n".join(rows)


# --------------------------------------------------------------------------- #
# MAP fitter
# --------------------------------------------------------------------------- #
class MapFitter:
    """Callable fitter for the ILC loops: fitter(history, theta_prev) -> (theta, info).

    predict(theta, history) must return the model's prediction of the concatenated
    measured values (same order as the y's in history, history = [(pulse, settings, y)]).
    The first call (one measurement) runs the global search (prior scan + ridge check);
    later calls warm-start from the previous fit.

    rescan_chi2 : if a warm-started fit ends with chi^2/measurement above this value, the
        model no longer explains the data, typically because an early fit (made when the
        data could not tell two minima apart, e.g. the +/- flux mirror at a sweet spot)
        sent the warm start into the wrong basin. The global search is then rerun on all
        the data and the better fit is kept. None disables it. Same rule as the naive
        fit's chi2_rescan.
    """

    def __init__(self, params: ParameterSet, predict, shots, n_scan=64, scan_starts=3,
                 ridge_check=True, ridge_step=0.25, ridge_max_dirs=2, max_starts=3,
                 diff_step=0.05, max_nfev=60, seed=0, verbose=True, predict_jac=None,
                 rescan_chi2=3.0):
        self.params, self.predict, self.shots = params, predict, shots
        # predict_jac(theta, history) -> (y, dy/dtheta): exact Jacobian (e.g. forward
        # sensitivities), used by the local fits and the posterior instead of differences
        self.predict_jac = predict_jac
        self.n_scan, self.scan_starts = int(n_scan), int(scan_starts)
        self.ridge_check, self.ridge_step = ridge_check, ridge_step
        self.ridge_max_dirs, self.max_starts = int(ridge_max_dirs), int(max_starts)
        self.diff_step, self.max_nfev = diff_step, max_nfev
        self.seed, self.verbose = seed, verbose
        self.rescan_chi2 = rescan_chi2
        self.z = None
        self.results = []

    @property
    def names(self): return self.params.names

    # ------------------------------------------------------------------
    def __call__(self, history, theta_prev=None):
        t0 = time.time()
        y = np.concatenate([h[2] for h in history])
        w = np.sqrt(self.shots / np.maximum(1 - y ** 2, 1 / self.shots))
        n_eval = [0]

        def resid_data(z):
            n_eval[0] += 1
            return w * (y - self.predict(self.params.from_z(z), history))

        def resid(z):
            return np.concatenate([resid_data(z), z])

        def cost(z):
            r = resid(z)
            return float(r @ r)

        def jac_data(z):
            """W^(1/2) dy/dz (exact, from predict_jac)."""
            n_eval[0] += 1
            _, dy = self.predict_jac(self.params.from_z(z), history)
            return w[:, None] * dy * self.params.dtheta_dz(z)[None, :]

        def jac(z):
            return np.vstack([-jac_data(z), np.eye(len(z))])

        def solve(z_start):
            if self.predict_jac is not None:
                sol = least_squares(resid, z_start, jac=jac, method="trf", max_nfev=self.max_nfev,
                                    x_scale=1.0)
            else:
                sol = least_squares(resid, z_start, method="trf", diff_step=self.diff_step,
                                    max_nfev=self.max_nfev, x_scale=1.0)
            return sol.x, 2 * sol.cost        # least_squares cost = 0.5 * sum r^2

        def global_starts():
            """Prior scan + ridge check from the prior mean; the most promising starts."""
            z_mean = np.zeros(len(self.params))
            out = [("prior mean", z_mean, cost(z_mean))]
            if self.n_scan > 0:
                # first fit: the same points as before; rescans draw fresh ones
                sob = qmc.Sobol(d=len(self.params), scramble=True,
                                seed=self.seed if not self.results else np.random.default_rng([self.seed, len(self.results)]))
                draws = norm.ppf(np.clip(sob.random(self.n_scan), 1e-6, 1 - 1e-6))
                costs = np.array([cost(d) for d in draws])
                for j in np.argsort(costs)[: self.scan_starts]:
                    out.append(("prior scan", draws[j], costs[j]))
            if self.ridge_check:
                out += self._ridge_starts(cost, z_mean)
            # full fits only from the most promising starts (by their starting cost)
            return sorted(out, key=lambda s: s[2])[: self.max_starts]

        def fit_from(starts):
            found = []
            for label, zs, _ in starts:
                zf, cf = solve(np.asarray(zs, float))
                found.append({"start": label, "z": zf.tolist(), "cost": cf,
                              "theta": self.params.from_z(zf).tolist()})
            return found

        def chi2_per_meas(m):                     # data part of the cost only
            z = np.asarray(m["z"])
            return (m["cost"] - float(z @ z)) / len(y)

        scanned, rescanned = False, False
        if self.z is None:
            scanned = True
            minima = fit_from(global_starts())
        else:
            minima = fit_from([("warm", self.z, cost(self.z))])
            if self.rescan_chi2 is not None and chi2_per_meas(minima[0]) > self.rescan_chi2:
                if self.verbose:
                    print(f"   MAP fit: warm start ends at chi2/meas {chi2_per_meas(minima[0]):.1f} "
                          f"> {self.rescan_chi2}: rerunning the global search on all data")
                scanned = rescanned = True
                minima += fit_from(global_starts())
        best = min(minima, key=lambda m: m["cost"])
        z_hat = np.array(best["z"])
        self.z = z_hat

        # posterior / identifiability at the optimum (central differences of the data residual)
        if self.predict_jac is not None:
            A = jac_data(z_hat)                                    # W^(1/2) dy/dz, exact
        else:
            h = self.diff_step
            A = np.stack([-(resid_data(z_hat + h * e) - resid_data(z_hat - h * e)) / (2 * h)
                          for e in np.eye(len(z_hat))], axis=1)
        r = resid_data(z_hat)
        s = np.linalg.svd(A, compute_uv=False)
        cov_z = np.linalg.inv(A.T @ A + np.eye(len(z_hat)))
        dz = self.params.dtheta_dz(z_hat)
        chi2 = float(r @ r)
        dof = len(y) - float(np.sum(s ** 2 / (1 + s ** 2)))
        res = FitResult(
            names=self.names, theta=self.params.from_z(z_hat), z=z_hat, cov_z=cov_z,
            theta_sigma=np.sqrt(np.diag(cov_z)) * np.abs(dz),
            prior_sigma=self.params.prior_sigma_theta(z_hat),
            z_sigma=np.sqrt(np.diag(cov_z)), singular_values=s, chi2=chi2, dof=dof,
            n_data=len(y), evaluations=n_eval[0], seconds=time.time() - t0,
            minima=minima, scanned=scanned)
        self.results.append(res)
        if self.verbose:
            print(f"   MAP fit: {len(minima)} start(s){' (rescan, best: ' + best['start'] + ')' if rescanned else ''}, "
                  f"{n_eval[0]} evaluations, {res.seconds:.0f}s, "
                  f"chi2/dof {res.chi2_per_dof:.2f}, effective parameters {res.effective_parameters:.2f}")
        info = {"theta_std": res.theta_sigma, "chi2_per_meas": chi2 / len(y), "scanned": scanned,
                "rescanned": rescanned, "fit": res}
        return res.theta, info

    # ------------------------------------------------------------------
    def _ridge_starts(self, cost, z0):
        """Line-search starts along directions of negative data curvature at z0."""
        n, h = len(z0), self.ridge_step
        f0 = cost(z0)
        H = np.zeros((n, n))
        fp = [cost(z0 + h * e) for e in np.eye(n)]
        fm = [cost(z0 - h * e) for e in np.eye(n)]
        for i in range(n):
            H[i, i] = (fp[i] - 2 * f0 + fm[i]) / h ** 2
            for j in range(i + 1, n):
                ei, ej = np.eye(n)[i], np.eye(n)[j]
                H[i, j] = H[j, i] = (cost(z0 + h * (ei + ej)) - cost(z0 + h * (ei - ej))
                                     - cost(z0 - h * (ei - ej)) + cost(z0 - h * (ei + ej))) / (4 * h ** 2)
        lam, vec = np.linalg.eigh(H)
        starts = []
        # below the prior's own curvature (+2): the data curvature is negative there
        for k in np.flatnonzero(lam < 2.0)[: self.ridge_max_dirs]:   # most negative first
            v = vec[:, k]
            for side in (-1, 1):
                ls = minimize_scalar(lambda t: cost(z0 + t * v), bounds=(0, 4) if side > 0 else (-4, 0),
                                     method="bounded", options={"maxiter": 10})
                starts.append((f"ridge dir {k} ({'+' if side > 0 else '-'}), curvature {lam[k]:.3g}",
                               z0 + ls.x * v, float(ls.fun)))
        return starts
