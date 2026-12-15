"""
Transmon + 3D cavity in the weakly coupled dispersive regime, displaced frame,
with final-state SVD-ILC for cat-state preparation.

Units: time in us, frequencies in MHz (cyclic); the 2pi is applied internally,
so H is in rad/us.

Rotating frame of the cavity and the qubit, dispersive Hamiltonian (no drives):
    H_disp(a)/2pi = -chi a^+a q^+q - (chi'/2) a^+2 a^2 q^+q - (K/2) a^+2 a^2 - (K_q/2) q^+2 q^2
Displaced frame a -> a + xi(t), xi = classical cavity field (physical drive
eps = i dxi/dt cancels the linear terms). All nonlinear terms are kept exactly:
    H(t)/2pi = -chi N Q - (chi'/2)(N^2 - N) Q - (K/2)(N^2 - N) - (K_q/2) Q2
               + Ox/2 (q + q^+) + Oy/2 i(q^+ - q)
    N = (a + xi)^+(a + xi) = a^+a + xi* a + xi a^+ + |xi|^2,
    (a + xi)^+2 (a + xi)^2 = N^2 - N.
Lab-frame state: |psi_lab> = D(xi) |psi_displaced>.

Controls (4, N_slices), piecewise constant on slices of width dt:
    [xi_re, xi_im] (dimensionless cavity field), [Ox, Oy] (qubit drive, MHz).
Hilbert space: cavity (n_cav) x qubit (n_q), cavity first.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import qutip as qt
from scipy.linalg import expm

TWO_PI = 2 * np.pi
CHANNELS = ["xi_re", "xi_im", "qx", "qy"]


# --------------------------------------------------------------------------- #
# Parameters, controls, model
# --------------------------------------------------------------------------- #
@dataclass
class CavityQubitParams:
    chi: float = 0.150          # MHz, dispersive shift
    chi_prime: float = 0.0      # MHz, second-order dispersive shift
    kerr_cav: float = 33e-6     # MHz, cavity self-Kerr (33 Hz)
    kerr_qubit: float = 220.0   # MHz, qubit anharmonicity (self-Kerr)
    n_cav: int = 30             # cavity Fock truncation
    n_q: int = 3                # transmon levels


def with_params(base: CavityQubitParams, names, values) -> CavityQubitParams:
    p = copy.deepcopy(base)
    for n, v in zip(names, values):
        setattr(p, n, float(v))
    return p


@dataclass
class CavityControls:
    dt: float                   # us
    u: np.ndarray               # (4, N) [xi_re, xi_im, Ox, Oy]

    def __post_init__(self):
        self.u = np.asarray(self.u, dtype=float)
        if self.u.ndim != 2 or self.u.shape[0] != 4:
            raise ValueError("u must have shape (4, N)")

    @property
    def n_slices(self): return self.u.shape[1]
    @property
    def duration(self): return self.n_slices * self.dt
    @property
    def t_mid(self): return (np.arange(self.n_slices) + 0.5) * self.dt
    @property
    def xi(self): return self.u[0] + 1j * self.u[1]

    def copy(self): return CavityControls(self.dt, self.u.copy())


class CavityQubitModel:
    def __init__(self, p: CavityQubitParams, pad: int = 20):
        self.p = p
        nc, nq = p.n_cav, p.n_q
        self.dims = [nc, nq]
        self.D = nc * nq
        Ic, Iq = np.eye(nc), np.eye(nq)
        a_c = np.diag(np.sqrt(np.arange(1, nc)), 1)
        q_q = np.diag(np.sqrt(np.arange(1, nq)), 1)
        self.a = np.kron(a_c, Iq).astype(complex)
        self.ad = self.a.conj().T
        self.n = self.ad @ self.a
        self.I = np.eye(self.D, dtype=complex)
        q = np.kron(Ic, q_q).astype(complex)
        self.Q = q.conj().T @ q
        self.Q2 = q.conj().T @ q.conj().T @ q @ q
        self.Hx = TWO_PI * 0.5 * (q + q.conj().T)
        self.Hy = TWO_PI * 0.5 * 1j * (q.conj().T - q)
        self.H_static = -TWO_PI * p.kerr_qubit / 2 * self.Q2
        # padded cavity operator for accurate displacements, cropped afterwards
        self._pad = pad
        ap = np.diag(np.sqrt(np.arange(1, nc + pad)), 1)
        self._ap, self._apd = ap, ap.conj().T

    # ---- Hamiltonian pieces ----------------------------------------------
    def N_op(self, xi):
        return self.n + np.conj(xi) * self.a + xi * self.ad + abs(xi) ** 2 * self.I

    def hamiltonian(self, xi, ox, oy, N=None):
        """H for one slice [rad/us]."""
        p = self.p
        N = self.N_op(xi) if N is None else N
        NN = N @ N - N
        return (TWO_PI * (-p.chi * N @ self.Q - p.chi_prime / 2 * NN @ self.Q - p.kerr_cav / 2 * NN)
                + self.H_static + ox * self.Hx + oy * self.Hy)

    def dH_dxi(self, xi, N=None):
        """(dH/dxi_re, dH/dxi_im) [rad/us]."""
        p = self.p
        N = self.N_op(xi) if N is None else N
        out = []
        for dN in (self.a + self.ad + 2 * xi.real * self.I,
                   1j * (self.ad - self.a) + 2 * xi.imag * self.I):
            dNN = N @ dN + dN @ N - dN
            out.append(TWO_PI * (-p.chi * dN @ self.Q - p.chi_prime / 2 * dNN @ self.Q
                                 - p.kerr_cav / 2 * dNN))
        return out

    def displacement(self, xi) -> np.ndarray:
        """D(xi) on the full space (computed on a padded cavity, then cropped)."""
        nc = self.p.n_cav
        Dc = expm(xi * self._apd - np.conj(xi) * self._ap)[:nc, :nc]
        return np.kron(Dc, np.eye(self.p.n_q))

    # ---- states ------------------------------------------------------------
    def ket(self, n_cav_state, q_level):
        v = np.zeros(self.D, dtype=complex)
        v[n_cav_state * self.p.n_q + q_level] = 1
        return v

    # ---- rollout -------------------------------------------------------------
    def slice_eig(self, ctrl: CavityControls):
        """Eigen-decomposition and propagator of every slice."""
        Nsl, D = ctrl.n_slices, self.D
        lam = np.empty((Nsl, D))
        V = np.empty((Nsl, D, D), dtype=complex)
        xi, ox, oy = ctrl.xi, ctrl.u[2], ctrl.u[3]
        for k in range(Nsl):
            lam[k], V[k] = np.linalg.eigh(self.hamiltonian(xi[k], ox[k], oy[k]))
        ph = np.exp(-1j * lam * ctrl.dt)
        U = (V * ph[:, None, :]) @ V.conj().transpose(0, 2, 1)
        return lam, V, ph, U

    @staticmethod
    def propagate(U, psi0):
        out = np.empty((U.shape[0] + 1, psi0.size), dtype=complex)
        out[0] = psi0
        for k in range(U.shape[0]):
            out[k + 1] = U[k] @ out[k]
        return out

    def rollout(self, ctrl: CavityControls, psi0):
        """Displaced-frame states at every slice boundary (N+1, D) and the lab-frame final state."""
        _, _, _, U = self.slice_eig(ctrl)
        states = self.propagate(U, psi0)
        return states, self.displacement(ctrl.xi[-1]) @ states[-1]


# --------------------------------------------------------------------------- #
# Cat-state helpers
# --------------------------------------------------------------------------- #
def coherent(n_cav, beta):
    return qt.coherent(n_cav, beta).full().ravel()


def ideal_cats(n_cav, beta):
    """Even and odd cats (|beta> +/- |-beta>)/norm."""
    p, m = coherent(n_cav, beta), coherent(n_cav, -beta)
    even, odd = p + m, p - m
    return even / np.linalg.norm(even), odd / np.linalg.norm(odd)


def conditional_cavity(model: CavityQubitModel, psi_lab, q_level):
    """Cavity state after measuring the qubit in q_level: (probability, normalized ket)."""
    M = psi_lab.reshape(model.p.n_cav, model.p.n_q)[:, q_level]
    prob = float(np.vdot(M, M).real)
    return prob, (M / np.sqrt(prob) if prob > 0 else M)


def cat_report(model, psi_lab, beta):
    """Per qubit outcome g/e: probability and fidelity to the even and odd cat."""
    even, odd = ideal_cats(model.p.n_cav, beta)
    rep = {}
    for lvl, lab in ((0, "g"), (1, "e")):
        P, c = conditional_cavity(model, psi_lab, lvl)
        rep[lab] = {"prob": P, "F_even": abs(np.vdot(even, c)) ** 2, "F_odd": abs(np.vdot(odd, c)) ** 2}
    return rep


def nominal_cat_pulse(model: CavityQubitModel, beta=np.sqrt(3.0), dt=0.004, t_ramp=0.040,
                      t_pi2=0.040, wait=None) -> CavityControls:
    """Displace (smooth ramp of xi to beta), X_pi/2, parity wait, X_pi/2.

    The qubit pulses are Gaussians (sigma = t_pi2/4) with area 1/4 MHz*us (pi/2).
    The two pulse centres are separated by `wait` (default 1/(2 chi): the e branch
    rotates by pi in phase space). xi stays at beta afterwards (no cavity decay),
    so the lab-frame state is D(beta) applied to the displaced-frame state.
    """
    wait = 1 / (2 * model.p.chi) if wait is None else wait
    t1 = t_ramp + t_pi2 / 2
    t2 = t1 + wait
    T = t2 + t_pi2 / 2
    n = int(round(T / dt))
    t = (np.arange(n) + 0.5) * dt
    u = np.zeros((4, n))
    ramp = np.clip(t / t_ramp, 0, 1)
    u[0] = beta * np.sin(np.pi / 2 * ramp) ** 2
    sig = t_pi2 / 4
    for tc in (t1, t2):
        g = np.exp(-0.5 * ((t - tc) / sig) ** 2) * (np.abs(t - tc) <= t_pi2 / 2)
        u[2] += 0.25 * g / (g.sum() * dt)
    return CavityControls(dt, u)


# --------------------------------------------------------------------------- #
# Measurements: qubit Paulis and displaced cavity parity, in the lab frame
# --------------------------------------------------------------------------- #
class Observables:
    """Lab-frame observables with +/-1 outcomes (binomial shot noise):
    qubit X, Y, Z (2-level, identity on cavity); displaced cavity parity
    P(gamma) = D(gamma) Pi D(gamma)^+ = (pi/2) W(gamma); and, with joint=True,
    the qubit-correlated parity Z (x) P(gamma).

    `gammas[j]` is the phase-space point of observable j (nan for qubit Paulis)
    and `kinds[j]` its type ("qX", "qY", "qZ", "P", "ZP").
    """

    def __init__(self, model: CavityQubitModel, parity_points=(0.0,), joint=False):
        nq = model.p.n_q
        Ic = np.eye(model.p.n_cav)
        X = np.zeros((nq, nq), complex); X[0, 1] = X[1, 0] = 1
        Y = np.zeros((nq, nq), complex); Y[0, 1], Y[1, 0] = -1j, 1j
        Z = np.zeros((nq, nq), complex); Z[0, 0], Z[1, 1] = 1, -1
        Zf = np.kron(Ic, Z)
        self.labels = ["qX", "qY", "qZ"]
        self.kinds = ["qX", "qY", "qZ"]
        self.gammas = [np.nan, np.nan, np.nan]
        ops = [np.kron(Ic, X), np.kron(Ic, Y), Zf]
        Pi = np.kron(np.diag((-1.0) ** np.arange(model.p.n_cav)), np.eye(nq)).astype(complex)
        for g in parity_points:
            Dg = model.displacement(g)
            Pg = Dg @ Pi @ Dg.conj().T
            ops.append(Pg); self.labels.append(f"P({complex(g):.2g})")
            self.kinds.append("P"); self.gammas.append(complex(g))
            if joint:
                ops.append(Zf @ Pg); self.labels.append(f"ZP({complex(g):.2g})")
                self.kinds.append("ZP"); self.gammas.append(complex(g))
        self.ops = np.stack(ops)
        self.gammas = np.array(self.gammas, dtype=complex)

    @classmethod
    def phase_space_grid(cls, model: CavityQubitModel, extent=3.0, step=0.5, joint=True):
        """Parity (and Z x parity) at every point of a square grid in phase space."""
        x = np.arange(-extent, extent + 1e-9, step)
        pts = (x[None, :] + 1j * x[:, None]).ravel()
        return cls(model, parity_points=pts, joint=joint)

    def __len__(self): return len(self.labels)

    def expect(self, psi_lab_k):
        """psi_lab_k: (K, D) lab-frame states -> (K, n_obs)."""
        return np.einsum("kd,ode,ke->ko", psi_lab_k.conj(), self.ops, psi_lab_k).real


# --------------------------------------------------------------------------- #
# Final-state ILC
# --------------------------------------------------------------------------- #
class CatILC:
    """Offline model + measurement plumbing + final-state planner for one initial state."""

    def __init__(self, base: CavityQubitParams, psi0, observables: Observables, checkpoints,
                 scales=(2.0, 2.0, 20.0, 20.0), active_channels=None):
        self.base = base
        self.model = CavityQubitModel(base)
        self.psi0 = np.asarray(psi0, complex)
        self.obs = observables
        self.checkpoints = np.asarray(checkpoints, dtype=int)
        self.scales = np.asarray(scales, dtype=float)
        act = CHANNELS if active_channels is None else list(active_channels)
        self.active = np.array([c in act for c in CHANNELS])
        self.n_obs = len(observables)

    # ---- measurement settings -----------------------------------------------------
    # A setting is one (checkpoint position, observable index) pair, measured with
    # `shots` single shots. Candidate s has flat index  s = position * n_obs + obs.
    @property
    def n_candidates(self):
        return len(self.checkpoints) * self.n_obs

    def setting_info(self, settings):
        """(time [in slices], phase-space point gamma, kind) for each flat setting index."""
        settings = np.asarray(settings)
        pos, o = np.divmod(settings, self.n_obs)
        return self.checkpoints[pos], self.obs.gammas[o], [self.obs.kinds[j] for j in o]

    # ---- simulated measurements ------------------------------------------------
    def simulate(self, ctrl: CavityControls, model=None, settings=None, shots=None, rng=None):
        """Observables for the flat `settings` (default: every candidate), plus the
        lab-frame final state. With shots: +/-1 binomial estimates."""
        m = self.model if model is None else model
        states, psi_T = m.rollout(ctrl, self.psi0)
        settings = np.arange(self.n_candidates) if settings is None else np.asarray(settings)
        pos, o = np.divmod(settings, self.n_obs)
        xi = np.concatenate([[0.0], ctrl.xi])                        # frame at boundary k
        y = np.empty(len(settings))
        for p in np.unique(pos):
            k = self.checkpoints[p]
            lab = m.displacement(xi[k]) @ states[k]
            sel = pos == p
            ops = self.obs.ops[o[sel]]
            y[sel] = np.einsum("d,ode,e->o", lab.conj(), ops, lab).real
        if shots is not None:
            rng = np.random.default_rng() if rng is None else rng
            y = 2 * rng.binomial(shots, np.clip((1 + y) / 2, 0, 1)) / shots - 1
        return y, psi_T

    # ---- analytic Jacobian of the lab-frame final state -------------------------
    def state_jacobian(self, ctrl: CavityControls, model=None):
        """d psi_lab(T) / d u for normalized controls: (D, 4N) complex, and psi_lab(T).

        psi_lab = D(xi_N) U_N ... U_1 psi0. Slice derivative by Daleckii-Krein,
        backward product G_n = D(xi_N) U_N ... U_{n+1}; the last slice's xi also
        enters through D(xi_N) (central difference on the displacement).
        """
        m = self.model if model is None else model
        Nsl, dt, D = ctrl.n_slices, ctrl.dt, m.D
        lam, V, ph, U = m.slice_eig(ctrl)
        states = m.propagate(U, self.psi0)
        xi = ctrl.xi
        DN = m.displacement(xi[-1])
        J = np.zeros((D, 4, Nsl), dtype=complex)
        G = DN.copy()
        for n in range(Nsl, 0, -1):
            k = n - 1
            Vn = V[k]
            diff = lam[k][:, None] - lam[k][None, :]
            same = np.abs(diff) < 1e-10
            Gk = np.where(same, -1j * dt * ph[k][:, None],
                          (ph[k][:, None] - ph[k][None, :]) / np.where(same, 1.0, diff))
            w = Vn.conj().T @ states[k]
            dHs = []
            if self.active[0] or self.active[1]:
                dHs += m.dH_dxi(xi[k])
            else:
                dHs += [None, None]
            dHs += [m.Hx, m.Hy]
            for c, B in enumerate(dHs):
                if not self.active[c] or B is None:
                    continue
                dpsi = Vn @ ((Gk * (Vn.conj().T @ B @ Vn)) @ w)
                J[:, c, k] = (G @ dpsi) * self.scales[c]
            G = G @ U[k]
        # final displacement depends on xi_N
        h = 1e-6
        for c, dx in ((0, h), (1, 1j * h)):
            if self.active[c]:
                dD = (m.displacement(xi[-1] + dx) - m.displacement(xi[-1] - dx)) / (2 * h)
                J[:, c, -1] += dD @ states[-1] * self.scales[c]
        return J.reshape(D, 4 * Nsl), DN @ states[-1]

    # ---- planner on a model ------------------------------------------------------
    def state_fidelity(self, ctrl, target, model=None):
        _, psi = (self.model if model is None else model).rollout(ctrl, self.psi0)
        return float(abs(np.vdot(target, psi)) ** 2 / (np.vdot(psi, psi).real * np.vdot(target, target).real))

    def plan_final_state(self, ctrl, target, model=None, a_anchor=None, r_rank=8, n_steps=15,
                         reg=1e-3, anchor=1e-2, gain=1.0, tol=1e-9, verbose=False):
        """Gauss-Newton on e = e^{-i phi} psi_lab(T) - target with a rank-r SVD of the
        state Jacobian, anchored toward a_anchor (mean-square, scaled units); steps
        halved until the objective decreases. Same scheme as plan_final_unitary."""
        m = self.model if model is None else model
        target = np.asarray(target, complex)
        a0 = (ctrl if a_anchor is None else a_anchor).u
        a0s = (a0 / self.scales[:, None]).ravel()
        mu = anchor / a0s.size

        def err(psi):
            z = np.vdot(target, psi)
            rot = np.exp(-1j * np.angle(z)) if abs(z) > 0 else 1.0
            return rot, rot * psi - target

        def evaluate(c):
            _, psi = m.rollout(c, self.psi0)
            _, e = err(psi)
            d = (c.u / self.scales[:, None]).ravel() - a0s
            F = abs(np.vdot(target, psi)) ** 2
            return float(np.sum(abs(e) ** 2) + mu * np.sum(d ** 2)), float(F)

        C, F = evaluate(ctrl)
        info = {"fidelity": [F], "cost": [C]}
        for step in range(n_steps):
            Jc, psi = self.state_jacobian(ctrl, model=m)
            rot, e = err(psi)
            Jr = np.vstack([(rot * Jc).real, (rot * Jc).imag])
            er = np.concatenate([e.real, e.imag])
            Ur, S, Vt = np.linalg.svd(Jr, full_matrices=False)
            r = min(r_rank, len(S))
            Ur, S, Vr = Ur[:, :r], S[:r], Vt[:r].T
            d = (ctrl.u / self.scales[:, None]).ravel() - a0s
            cc = -(S * (Ur.T @ er) + mu * (Vr.T @ d)) / (S ** 2 + mu + reg ** 2)
            da = (Vr @ cc).reshape(4, -1) * self.scales[:, None]
            g = gain
            for _ in range(8):
                cand = CavityControls(ctrl.dt, ctrl.u + g * da)
                C_new, F_new = evaluate(cand)
                if C_new < C:
                    break
                g /= 2
            else:
                break
            ctrl, C, F = cand, C_new, F_new
            info["fidelity"].append(F); info["cost"].append(C)
            if verbose:
                print(f"    plan step {step + 1}: fidelity {F:.6f} (gain {g:.3g})")
            if abs(info["cost"][-2] - info["cost"][-1]) < tol:
                break
        return ctrl, info

    # ---- parameter fit and measurement design --------------------------------------
    def parameter_jacobian(self, ctrl, names, theta, fd_step=1e-3):
        """dy/dtheta for every candidate setting, shape (n_candidates, p)."""
        cols = []
        for i in range(len(theta)):
            h = fd_step * max(abs(theta[i]), 1e-3)
            tp, tm = np.array(theta, float), np.array(theta, float)
            tp[i] += h; tm[i] -= h
            yp, _ = self.simulate(ctrl, model=CavityQubitModel(with_params(self.base, names, tp)))
            ym, _ = self.simulate(ctrl, model=CavityQubitModel(with_params(self.base, names, tm)))
            cols.append((yp - ym) / (2 * h))
        return np.stack(cols, axis=1)

    def fisher_per_setting(self, Jth, y, shots):
        """Fisher information about theta of one setting: (n_candidates, p, p).
        F_s = w_s J_s J_s^T with w_s = shots / (1 - y_s^2) (binomial +/-1 outcomes)."""
        w = shots / np.maximum(1 - y ** 2, 1 / shots)
        return w[:, None, None] * Jth[:, :, None] * Jth[:, None, :]

    def select_settings(self, Jth, n_settings, y, shots, required_times=None, kinds=None):
        """Greedy D-optimal choice of (time, observable) settings for estimating theta.

        Candidates are every checkpoint time x every observable (qubit Paulis, P(gamma),
        Z P(gamma) on the phase-space grid), so times and phase-space points are chosen
        jointly. Each pick maximizes log det of the summed Fisher information.
        required_times : checkpoint positions that must get at least one setting
            (its most informative one is taken first), e.g. [-1] for the final time.
        kinds : restrict candidates to these observable kinds (e.g. ["P", "ZP"]).
        Settings are distinct (no repeats). Returns sorted flat setting indices.
        """
        p = Jth.shape[1]
        F_s = self.fisher_per_setting(Jth, y, shots)
        allowed = np.ones(self.n_candidates, bool)
        if kinds is not None:
            ok = np.array([k in kinds for k in self.obs.kinds])
            allowed &= np.tile(ok, len(self.checkpoints))
        F = 1e-12 * np.eye(p)
        chosen = []

        def best(mask):
            idx = np.flatnonzero(mask & allowed)
            idx = idx[~np.isin(idx, chosen)]
            vals = [np.linalg.slogdet(F + F_s[s])[1] for s in idx]
            return int(idx[int(np.argmax(vals))])

        K = len(self.checkpoints)
        for rp in ([] if required_times is None else required_times):
            mask = np.zeros(self.n_candidates, bool)
            pos = int(rp) % K
            mask[pos * self.n_obs:(pos + 1) * self.n_obs] = True
            s = best(mask)
            chosen.append(s); F = F + F_s[s]
        while len(chosen) < n_settings:
            s = best(np.ones(self.n_candidates, bool))
            chosen.append(s); F = F + F_s[s]
        return np.sort(np.array(chosen))

    def fit_parameters(self, names, theta0, history, shots, prior=None, prior_std=None,
                       scan=None, scan_points=21, n_gn=5, chi2_rescan=3.0):
        """Gauss-Newton fit of `names` to all hardware data (grid-scan seeded), as in ilc.py."""
        theta0 = np.asarray(theta0, float)
        prior = theta0.copy() if prior is None else np.asarray(prior, float)
        prior_std = np.ones_like(theta0) if prior_std is None else np.asarray(prior_std, float)
        y_meas = np.concatenate([y for _, _, y in history])
        w = np.sqrt(shots / np.maximum(1 - y_meas ** 2, 1 / shots))

        def predict(th):
            m = CavityQubitModel(with_params(self.base, names, th))
            return np.concatenate([self.simulate(c, model=m, settings=s)[0] for c, s, _ in history])

        def cost(th, yp):
            return float(np.sum((w * (y_meas - yp)) ** 2) + np.sum(((th - prior) / prior_std) ** 2))

        def chi2(yp):
            return float(np.sum((w * (y_meas - yp)) ** 2) / len(y_meas))

        def gauss_newton(theta):
            yp = predict(theta)
            f = cost(theta, yp)
            Jth = np.zeros((len(y_meas), len(theta)))
            for _ in range(n_gn):
                for i in range(len(theta)):
                    h = 1e-3 * max(abs(theta[i]), 1e-3)
                    tp, tm = theta.copy(), theta.copy()
                    tp[i] += h; tm[i] -= h
                    Jth[:, i] = (predict(tp) - predict(tm)) / (2 * h)
                A = np.vstack([w[:, None] * Jth, np.diag(1 / prior_std)])
                b = np.concatenate([w * (y_meas - yp), (prior - theta) / prior_std])
                step = np.linalg.lstsq(A, b, rcond=None)[0]
                for _ in range(8):
                    tn = theta + step
                    yn = predict(tn)
                    fn = cost(tn, yn)
                    if fn < f:
                        break
                    step = step / 2
                else:
                    break
                theta, yp, f = tn, yn, fn
                if np.max(np.abs(step)) < 1e-9:
                    break
            return theta, yp, Jth

        def grid_scan(theta):
            theta = theta.copy()
            for _ in range(2 if len(names) > 1 else 1):     # coordinate passes
                for i, n in enumerate(names):
                    if n not in scan:
                        continue
                    grid = np.linspace(*scan[n], scan_points)
                    costs = []
                    for v in grid:
                        th = theta.copy(); th[i] = v
                        costs.append(cost(th, predict(th)))
                    theta[i] = grid[int(np.argmin(costs))]
            return theta

        info = {"scanned": False}
        start = theta0
        if scan and len(history) == 1:
            start, info["scanned"] = grid_scan(theta0), True
        theta, yp, Jth = gauss_newton(start)
        if scan and not info["scanned"] and chi2(yp) > chi2_rescan:
            t2, y2, J2 = gauss_newton(grid_scan(theta))
            info["scanned"] = True
            if cost(t2, y2) < cost(theta, yp):
                theta, yp, Jth = t2, y2, J2
        A = np.vstack([w[:, None] * Jth, np.diag(1 / prior_std)])
        info["theta_std"] = np.sqrt(np.diag(np.linalg.pinv(A.T @ A)))
        info["chi2_per_meas"] = chi2(yp)
        return theta, info


def run_final_state_ilc(ilc: CatILC, ctrl0: CavityControls, target, hardware_params: CavityQubitParams,
                        fit_names, scan=None, prior_std=None, n_iter=6, r_rank=8, n_plan_steps=15,
                        anchor=1e-2, reg=1e-3, n_settings=16, required_times=(-1,), kinds=None,
                        shots=1000, seed=0, verbose=True, fitter=None):
    """measure -> fit theta -> plan the final state on the fitted model (from ctrl0)
    -> pick the next settings (times x phase-space points) by Fisher information.

    Same loop as run_final_unitary_ilc. The hardware is the model built from
    hardware_params, used only through shot-noise measurements (and for the log).
    Each iteration measures `n_settings` (time, observable) settings with `shots` each.
    fitter : optional replacement for the built-in Gauss-Newton fit, e.g. a
             map_fit.MapFitter; called as fitter(history, theta) -> (theta, info). Its
             parameter names and prior nominals replace fit_names / the base values.
    Returns (final controls, log); log["settings"][i] are the flat setting indices
    measured at iteration i (decode with ilc.setting_info).
    """
    rng = np.random.default_rng(seed)
    hw = CavityQubitModel(hardware_params)
    if fitter is not None:
        fit_names = fitter.names
        theta_nom = np.asarray(fitter.params.nominal, float)
    else:
        theta_nom = np.array([getattr(ilc.base, n) for n in fit_names], float)
    theta = theta_nom.copy()
    req = None if required_times is None else list(required_times)

    def pick(c, th):
        m = CavityQubitModel(with_params(ilc.base, fit_names, th))
        Jth = ilc.parameter_jacobian(c, fit_names, th)
        y, _ = ilc.simulate(c, model=m)
        return ilc.select_settings(Jth, n_settings, y, shots, required_times=req, kinds=kinds)

    pos = pick(ctrl0, theta)
    log = {"F_hw": [], "F_model": [], "theta": [], "theta_std": [], "chi2": [], "settings": [],
           "fit_names": list(fit_names)}
    c_k, hist = ctrl0, []
    for it in range(n_iter + 1):
        F_hw = ilc.state_fidelity(c_k, target, model=hw)
        log["F_hw"].append(F_hw)
        log["theta"].append(theta.copy())
        log["settings"].append(pos)
        if verbose:
            print(f"iter {it}: hardware state fidelity {F_hw:.5f}  theta {np.round(theta, 5)}")
        if it == n_iter:
            break
        y_meas, _ = ilc.simulate(c_k, model=hw, settings=pos, shots=shots, rng=rng)
        hist.append((c_k, pos, y_meas))
        if fitter is not None:
            theta, info = fitter(hist, theta)
        else:
            theta, info = ilc.fit_parameters(fit_names, theta, hist, shots, prior=theta_nom,
                                             prior_std=prior_std, scan=scan)
        log["theta_std"].append(info["theta_std"])
        log["chi2"].append(info["chi2_per_meas"])
        log.setdefault("fits", []).append(info.get("fit"))
        fit_model = CavityQubitModel(with_params(ilc.base, fit_names, theta))
        c_k, pinfo = ilc.plan_final_state(ctrl0, target, model=fit_model, a_anchor=ctrl0, r_rank=r_rank,
                                          n_steps=n_plan_steps, reg=reg, anchor=anchor)
        log["F_model"].append(pinfo["fidelity"][-1])
        if verbose:
            print(f"   fit chi2/meas {info['chi2_per_meas']:.2f}" + (" (grid scan)" if info["scanned"] else "")
                  + f" | planned model fidelity {pinfo['fidelity'][0]:.5f} -> {pinfo['fidelity'][-1]:.5f}")
        pos = pick(c_k, theta)
    return c_k, log


# --------------------------------------------------------------------------- #
# Animation: Wigner functions during a rollout, next to the pulse
# --------------------------------------------------------------------------- #
def animate_rollout(model: CavityQubitModel, ctrl: CavityControls, psi0, path, title="",
                    n_frames=120, fps=15, xmax=3.5, n_grid=81, dpi=80):
    """Save a GIF of the cavity Wigner function during a rollout, next to the pulse.

    Left: Wigner functions of the lab-frame cavity state conditioned on the qubit
    being measured in g and in e at each time (the unconditioned state would hide
    the cat's interference fringes, which have opposite sign in the two branches).
    Right: the pulse waveforms (cavity field xi; qubit drive), with a circle on each
    channel and a vertical line at the current time. Returns `path`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    states, _ = model.rollout(ctrl, psi0)
    N, u, tm = ctrl.n_slices, ctrl.u, ctrl.t_mid
    ks = np.unique(np.linspace(0, N, n_frames).round().astype(int))
    xi_b = np.concatenate([[0.0], ctrl.xi])                  # frame at each slice boundary
    t_b = np.arange(N + 1) * ctrl.dt
    xvec = np.linspace(-xmax, xmax, n_grid)
    W, P = {0: [], 1: []}, {0: [], 1: []}
    for k in ks:
        lab = model.displacement(xi_b[k]) @ states[k]
        for q in (0, 1):
            prob, c = conditional_cavity(model, lab, q)
            P[q].append(prob)
            # g=2: axes are Re(alpha), Im(alpha) directly (QuTiP's default g=sqrt(2) uses x = sqrt(2) Re alpha)
            W[q].append(qt.wigner(qt.Qobj(c.reshape(-1, 1)), xvec, xvec, g=2) if prob > 1e-6
                        else np.zeros((n_grid, n_grid)))
    wmax = max(np.abs(w).max() for q in (0, 1) for w in W[q])

    fig = plt.figure(figsize=(14, 4.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.6], hspace=0.35, wspace=0.35)
    ax_w = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])]
    ax_x = fig.add_subplot(gs[0, 2])
    ax_q = fig.add_subplot(gs[1, 2], sharex=ax_x)
    ims = []
    for ax in ax_w:
        ims.append(ax.imshow(W[0][0], extent=[-xmax, xmax, -xmax, xmax], origin="lower",
                             cmap="RdBu_r", vmin=-wmax, vmax=wmax))
        ax.set_xlabel("Re α"); ax.set_ylabel("Im α")
    fig.colorbar(ims[-1], ax=ax_w, shrink=0.8, label="W(α)")
    chans = [(ax_x, 0, "Re ξ"), (ax_x, 1, "Im ξ"), (ax_q, 2, "Ωx [MHz]"), (ax_q, 3, "Ωy [MHz]")]
    markers = []
    for ax, ch, lab in chans:
        line, = ax.plot(tm, u[ch], lw=1.2, label=lab)
        mk, = ax.plot([], [], "o", ms=9, mfc="none", mec=line.get_color(), mew=2)
        markers.append(mk)
    vlines = [ax.axvline(0, color="k", lw=0.8, alpha=0.5) for ax in (ax_x, ax_q)]
    ax_x.set_ylabel("cavity field ξ"); ax_q.set_ylabel("qubit drive")
    ax_q.set_xlabel("t [µs]")
    ax_x.legend(fontsize=8, loc="upper right"); ax_q.legend(fontsize=8, loc="upper right")
    sup = fig.suptitle(title)

    def update(i):
        k = ks[i]
        j = min(max(k - 1, 0), N - 1)                       # slice that just played
        for q, (ax, im) in enumerate(zip(ax_w, ims)):
            im.set_data(W[q][i])
            ax.set_title(f"qubit {'ge'[q]}: P = {P[q][i]:.2f}")
        for (ax, ch, _), mk in zip(chans, markers):
            mk.set_data([tm[j]], [u[ch, j]])
        for v in vlines:
            v.set_xdata([t_b[k], t_b[k]])
        sup.set_text(f"{title}    t = {t_b[k]:.3f} µs")
        return ims + markers + vlines

    anim = FuncAnimation(fig, update, frames=len(ks), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path
