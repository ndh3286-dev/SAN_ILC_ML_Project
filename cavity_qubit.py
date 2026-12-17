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
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import qutip as qt
from scipy.linalg import expm
from scipy.special import jv

TWO_PI = 2 * np.pi
CHANNELS = ["xi_re", "xi_im", "qx", "qy"]
_DISP_CACHE: dict = {}          # displacement operators D(xi): parameter-independent
_DISP_CACHE_MAX = 4096

# LAPACK/BLAS release the GIL, so stacks of small dense problems (one per slice) split
# across threads run in parallel. The Python-level rollout loops do not, so those stay serial.
THREADS = max(1, min(4, (os.cpu_count() or 2) - 1))
_POOL = None


def _chunked(fn, *arrays):
    """fn over chunks of stacked arrays (axis 0) on a thread pool; results concatenated."""
    global _POOL
    n = arrays[0].shape[0]
    if THREADS == 1 or n < 2 * THREADS:
        return fn(*arrays)
    if _POOL is None:
        _POOL = ThreadPoolExecutor(THREADS)
    idx = np.array_split(np.arange(n), THREADS)
    parts = list(_POOL.map(lambda i: fn(*(a[i[0]:i[-1] + 1] for a in arrays)), idx))
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate(z) for z in zip(*parts))
    return np.concatenate(parts)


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


# Monomials conj(xi)^p xi^q in which H(xi) is a polynomial (degree <= 2 in each)
_MONO = ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (2, 1), (1, 2), (2, 2))
PARAM_NAMES = ("chi", "chi_prime", "kerr_cav", "kerr_qubit")


class CavityQubitModel:
    """Displaced-frame dispersive model.

    H is linear in every parameter theta and a polynomial in xi, so it is assembled from
    fixed operators (as qilc's `_alpha_terms`):
        H(xi) = sum_m c_m(xi) O_m + Ox Hx + Oy Hy,   c_m = conj(xi)^p xi^q,
        O_m   = sum_theta theta T_theta,m
    which also gives dH/dtheta (T_theta) and dH/dxi (dc_m/dxi) without matrix products.
    Rollouts propagate exp(-i H dt) psi by a Taylor series (no diagonalization); the
    forward sensitivities d psi/d theta ride along in the same series (augmented
    generator, Van Loan), as qilc.sensitivity does with its ODE solver.
    """

    def __init__(self, p: CavityQubitParams, pad: int = 20):
        self.p = p
        nc, nq = p.n_cav, p.n_q
        self.dims = [nc, nq]
        self.D = D = nc * nq
        Ic, Iq = np.eye(nc), np.eye(nq)
        a_c = np.diag(np.sqrt(np.arange(1, nc)), 1)
        q_q = np.diag(np.sqrt(np.arange(1, nq)), 1)
        self.a = a = np.kron(a_c, Iq).astype(complex)
        self.ad = ad = self.a.conj().T
        self.n = n = self.ad @ self.a
        self.I = I = np.eye(self.D, dtype=complex)
        q = np.kron(Ic, q_q).astype(complex)
        self.Q = Q = q.conj().T @ q
        self.Q2 = q.conj().T @ q.conj().T @ q @ q
        self.Hx = TWO_PI * 0.5 * (q + q.conj().T)
        self.Hy = TWO_PI * 0.5 * 1j * (q.conj().T - q)
        self.H_static = -TWO_PI * p.kerr_qubit / 2 * self.Q2
        # N = (a+xi)^+(a+xi) and N^2 - N = (a+xi)^+2 (a+xi)^2, expanded in the monomials
        Z = np.zeros_like(I)
        N_t = {(0, 0): n, (1, 0): a, (0, 1): ad, (1, 1): I}
        NN_t = {(0, 0): n @ n - n, (1, 0): n @ a + a @ n - a, (0, 1): n @ ad + ad @ n - ad,
                (2, 0): a @ a, (0, 2): ad @ ad, (1, 1): a @ ad + ad @ a + 2 * n - I,
                (2, 1): 2 * a, (1, 2): 2 * ad, (2, 2): I}
        M = len(_MONO)
        self._T = {     # dH/dtheta, per monomial: (M, D*D)
            "chi": np.stack([-TWO_PI * N_t.get(m, Z) @ Q for m in _MONO]),
            "chi_prime": np.stack([-np.pi * NN_t.get(m, Z) @ Q for m in _MONO]),
            "kerr_cav": np.stack([-np.pi * NN_t.get(m, Z) for m in _MONO]),
            "kerr_qubit": np.stack([-np.pi * self.Q2 if m == (0, 0) else Z for m in _MONO]),
        }
        self._T = {k: v.reshape(M, D * D) for k, v in self._T.items()}
        self._O = sum(getattr(p, k) * T for k, T in self._T.items())          # (M, D*D)
        # padded cavity operator for accurate displacements, cropped afterwards
        self._pad = pad
        ap = np.diag(np.sqrt(np.arange(1, nc + pad)), 1)
        self._ap, self._apd = ap, ap.conj().T

    # ---- Hamiltonian pieces ----------------------------------------------
    @staticmethod
    def _mono(xi):
        """c_m(xi) = conj(xi)^p xi^q, shape (..., M)."""
        xi = np.asarray(xi, complex)
        xb = np.conj(xi)
        return np.stack([xb ** pp * xi ** qq for pp, qq in _MONO], axis=-1)

    @staticmethod
    def _dmono(xi):
        """(dc_m/dxi_re, dc_m/dxi_im), each (..., M)."""
        xi = np.asarray(xi, complex)
        xb = np.conj(xi)
        dre, dim = [], []
        for pp, qq in _MONO:
            d_xb = pp * xb ** (pp - 1) * xi ** qq if pp else np.zeros_like(xi)
            d_x = qq * xb ** pp * xi ** (qq - 1) if qq else np.zeros_like(xi)
            dre.append(d_xb + d_x)
            dim.append(-1j * d_xb + 1j * d_x)
        return np.stack(dre, axis=-1), np.stack(dim, axis=-1)

    def N_op(self, xi):
        return self.n + np.conj(xi) * self.a + xi * self.ad + abs(xi) ** 2 * self.I

    def hamiltonian(self, xi, ox, oy, N=None):
        """H for one slice [rad/us]. (`N` is accepted for backward compatibility, unused.)"""
        D = self.D
        return (self._mono(xi) @ self._O).reshape(D, D) + ox * self.Hx + oy * self.Hy

    def hamiltonians(self, ctrl: CavityControls):
        """H of every slice, (N_slices, D, D), in one matrix product."""
        D = self.D
        if not hasattr(self, "_OHxy"):   # [O_m..., Hx, Hy]: the drives join the same product
            self._OHxy = np.vstack([self._O, self.Hx.reshape(1, -1), self.Hy.reshape(1, -1)])
        coef = np.hstack([self._mono(ctrl.xi), ctrl.u[2][:, None], ctrl.u[3][:, None]])
        return (coef @ self._OHxy).reshape(-1, D, D)

    def dH_dxi(self, xi, N=None):
        """(dH/dxi_re, dH/dxi_im) [rad/us]."""
        D = self.D
        dre, dim = self._dmono(xi)
        return [(dre @ self._O).reshape(D, D), (dim @ self._O).reshape(D, D)]

    def dH_dparam(self, name, xi):
        """dH/dtheta [rad/us per MHz] for one slice (H is linear in every parameter)."""
        if name not in self._T:
            raise ValueError(f"no derivative for parameter {name!r}; have {PARAM_NAMES}")
        return (self._mono(xi) @ self._T[name]).reshape(self.D, self.D)

    def displacement(self, xi) -> np.ndarray:
        """D(xi) on the full space (computed on a padded cavity, then cropped).
        Independent of the model parameters, so cached across models."""
        nc = self.p.n_cav
        key = (nc, self.p.n_q, self._pad, complex(xi))
        out = _DISP_CACHE.get(key)
        if out is None:
            Dc = expm(xi * self._apd - np.conj(xi) * self._ap)[:nc, :nc]
            out = np.kron(Dc, np.eye(self.p.n_q))
            out.setflags(write=False)
            if len(_DISP_CACHE) >= _DISP_CACHE_MAX:
                _DISP_CACHE.pop(next(iter(_DISP_CACHE)))
            _DISP_CACHE[key] = out
        return out

    # ---- states ------------------------------------------------------------
    def ket(self, n_cav_state, q_level):
        v = np.zeros(self.D, dtype=complex)
        v[n_cav_state * self.p.n_q + q_level] = 1
        return v

    # ---- propagation -----------------------------------------------------------
    @staticmethod
    def _expm_apply(H, Y, dt, B=None, tol=1e-15):
        """exp(-i H dt) Y for Y (D, m), by a Chebyshev expansion (Bessel coefficients) on
        the Gershgorin bounds of H; about ||H dt||/2 + 15 matrix products, no diagonalization.

        With B (p, D, D) and Y = [psi, dpsi_1..p] (D, 1+p), the same series is applied to the
        augmented generator [[H, 0], [B_i, H]] (Van Loan): column i becomes
        U dpsi_i + (dU/dtheta_i) psi, the exact derivative of the slice propagator.
        """
        d = H.diagonal().real
        rad = np.abs(H).sum(axis=1) - np.abs(d)
        lo, hi = float(np.min(d - rad)), float(np.max(d + rad))
        c, r = 0.5 * (hi + lo), 0.5 * (hi - lo)
        x = r * dt
        K = int(x + 20 + 2 * np.sqrt(x))                     # |J_k(x)| < 1e-16 beyond (with margin
        a = jv(np.arange(K + 1), x) * (-1j) ** np.arange(K + 1)       # for the derivative columns)
        a[1:] *= 2
        Hn = H.copy()
        Hn.flat[:: H.shape[0] + 1] -= c
        Hn /= r

        def apply(Z):
            out = Hn @ Z
            if B is not None:
                out[:, 1:] += (B @ Z[:, 0]).T / r
            return out

        T0, T1 = Y, apply(Y)
        out = a[0] * T0 + a[1] * T1
        for k in range(2, K + 1):
            T0, T1 = T1, 2 * apply(T1) - T0
            out += a[k] * T1
            if abs(a[k]) < tol and k > x:
                break
        return out * np.exp(-1j * c * dt)

    def slice_eig(self, ctrl: CavityControls):
        """Eigen-decomposition and propagator of every slice (used by the control Jacobian)."""
        lam, V = _chunked(np.linalg.eigh, self.hamiltonians(ctrl))
        ph = np.exp(-1j * lam * ctrl.dt)
        # contiguous V^+ so the stacked product runs in BLAS (a transposed view does not)
        Vh = np.ascontiguousarray(V.conj().transpose(0, 2, 1))
        U = _chunked(np.matmul, V * ph[:, None, :], Vh)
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
        H = self.hamiltonians(ctrl)
        states = np.empty((ctrl.n_slices + 1, self.D), dtype=complex)
        psi = states[0] = np.asarray(psi0, complex)
        for k in range(ctrl.n_slices):
            psi = states[k + 1] = self._expm_apply(H[k], psi[:, None], ctrl.dt)[:, 0]
        return states, self.displacement(ctrl.xi[-1]) @ states[-1]

    def rollout_sensitivity(self, ctrl: CavityControls, psi0, names):
        """Forward sensitivities (as qilc.sensitivity / Piccolo): states (N+1, D) and their
        exact derivatives d psi_k / d theta (N+1, D, p) for the parameters `names`, in one pass:

            psi_{k+1}  = U_k psi_k,     dpsi_{k+1} = U_k dpsi_k + (dU_k/dtheta) psi_k

        about the cost of one rollout (the derivative columns share the Taylor series),
        instead of 2p rollouts for central differences, and with no step-size error.
        """
        names = list(names)
        D, p, Nsl = self.D, len(names), ctrl.n_slices
        H = self.hamiltonians(ctrl)
        C = self._mono(ctrl.xi)                                   # (Nsl, M)
        T = np.stack([self._T[n] for n in names])                  # (p, M, D*D)
        states = np.empty((Nsl + 1, D), dtype=complex)
        dstates = np.zeros((Nsl + 1, D, p), dtype=complex)
        Y = np.zeros((D, 1 + p), dtype=complex)
        Y[:, 0] = states[0] = np.asarray(psi0, complex)
        for k in range(Nsl):
            B = (C[k] @ T).reshape(p, D, D)
            Y = self._expm_apply(H[k], Y, ctrl.dt, B=B)
            states[k + 1], dstates[k + 1] = Y[:, 0], Y[:, 1:]
        return states, dstates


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
        y, _ = self._measure(m, ctrl, states, None, settings)
        if shots is not None:
            rng = np.random.default_rng() if rng is None else rng
            y = 2 * rng.binomial(shots, np.clip((1 + y) / 2, 0, 1)) / shots - 1
        return y, psi_T

    def simulate_jac(self, ctrl: CavityControls, names, model=None, settings=None):
        """Noiseless observables y for `settings` (default: every candidate) and their exact
        derivatives dy/dtheta (n_settings, p) from one forward-sensitivity rollout, plus the
        lab-frame final state. y = <psi_lab|O|psi_lab>, so dy = 2 Re <O psi_lab|d psi_lab>."""
        m = self.model if model is None else model
        states, dstates = m.rollout_sensitivity(ctrl, self.psi0, names)
        y, J = self._measure(m, ctrl, states, dstates, settings)
        return y, J, m.displacement(ctrl.xi[-1]) @ states[-1]

    def _measure(self, m, ctrl, states, dstates, settings):
        """<O> (and d<O>/dtheta if dstates is given) at the settings' (time, observable)."""
        all_obs = settings is None
        settings = np.arange(self.n_candidates) if all_obs else np.asarray(settings)
        pos, o = np.divmod(settings, self.n_obs)
        xi = np.concatenate([[0.0], ctrl.xi])                        # frame at boundary k
        y = np.empty(len(settings))
        J = None if dstates is None else np.empty((len(settings), dstates.shape[2]))
        D = m.D
        for p in np.unique(pos):
            k = self.checkpoints[p]
            Dk = m.displacement(xi[k])
            lab = Dk @ states[k]
            sel = pos == p
            if all_obs:      # every observable: one product with the stacked operators
                Ol = (self.obs.ops.reshape(-1, D) @ lab).reshape(-1, D)[o[sel]]
            else:
                Ol = np.einsum("ode,e->od", self.obs.ops[o[sel]], lab)
            y[sel] = (Ol @ lab.conj()).real
            if J is not None:
                J[sel] = 2 * (Ol.conj() @ (Dk @ dstates[k])).real
        return y, J

    # ---- analytic Jacobian of the lab-frame final state -------------------------
    def state_jacobian(self, ctrl: CavityControls, model=None):
        """d psi_lab(T) / d u for normalized controls: (D, 4N) complex, and psi_lab(T).

        psi_lab = D(xi_N) U_N ... U_1 psi0. Slice derivative by Daleckii-Krein,
        backward product G_n = D(xi_N) U_N ... U_{n+1}; the last slice's xi also
        enters through D(xi_N) (central difference on the displacement).
        The per-slice work (eigh, V^+ dH V, ...) is done on whole stacks of slices
        (threaded); only the backward product is a loop.
        """
        m = self.model if model is None else model
        Nsl, dt, D = ctrl.n_slices, ctrl.dt, m.D
        lam, V, ph, U = m.slice_eig(ctrl)
        states = m.propagate(U, self.psi0)
        xi = ctrl.xi
        Vh = np.ascontiguousarray(V.conj().transpose(0, 2, 1))
        diff = lam[:, :, None] - lam[:, None, :]
        same = np.abs(diff) < 1e-10
        Gk = np.where(same, -1j * dt * ph[:, :, None],
                      (ph[:, :, None] - ph[:, None, :]) / np.where(same, 1.0, diff))
        del diff, same
        w = np.matmul(Vh, states[:-1, :, None])                       # (Nsl, D, 1)
        dre, dim = m._dmono(xi)
        dpsi = np.zeros((Nsl, D, 4), dtype=complex)                    # (dU_k/du_c) psi_k
        for c in range(4):
            if not self.active[c]:
                continue
            if c < 2:
                B = ((dre if c == 0 else dim) @ m._O).reshape(Nsl, D, D)
                Mc = _chunked(lambda vh, b, v: vh @ b @ v, Vh, B, V)
            else:
                Hc = m.Hx if c == 2 else m.Hy
                Mc = _chunked(lambda vh, v: vh @ (Hc @ v), Vh, V)
            dpsi[:, :, c] = np.matmul(V, np.matmul(Gk * Mc, w))[:, :, 0]
            del Mc
        DN = m.displacement(xi[-1])
        J = np.zeros((D, 4, Nsl), dtype=complex)
        G = DN.copy()
        for k in range(Nsl - 1, -1, -1):
            J[:, :, k] = (G @ dpsi[k]) * self.scales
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
    def parameter_jacobian(self, ctrl, names, theta, fd_step=1e-3, method="sensitivity"):
        """dy/dtheta for every candidate setting, shape (n_candidates, p).
        method="sensitivity": exact, one forward-sensitivity rollout (simulate_jac);
        "fd": central differences (2p rollouts)."""
        if method == "sensitivity":
            m = CavityQubitModel(with_params(self.base, names, theta))
            return self.simulate_jac(ctrl, names, model=m)[1]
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

    def select_settings(self, Jth, n_settings, y, shots, required_times=None, kinds=None,
                        times=None, prior_info=None):
        """Greedy D-optimal choice of (time, observable) settings for estimating theta.

        Candidates are every checkpoint time x every observable (qubit Paulis, P(gamma),
        Z P(gamma) on the phase-space grid), so times and phase-space points are chosen
        jointly. Each pick maximizes log det of the summed Fisher information.
        required_times : checkpoint positions that must get at least one setting
            (its most informative one is taken first), e.g. [-1] for the final time.
        kinds : restrict candidates to these observable kinds (e.g. ["P", "ZP"]).
        times : restrict candidates to these checkpoint positions (e.g. [-1]).
        prior_info : (p, p) prior precision added to the Fisher information
            (Bayesian D-optimality). Without it, parameters the data cannot fix
            dominate log det and the greedy picks chase them.
        Settings are distinct (no repeats). Returns sorted flat setting indices.
        """
        p = Jth.shape[1]
        w_s = shots / np.maximum(1 - y ** 2, 1 / shots)
        allowed = self._allowed(kinds, times)
        F = 1e-12 * np.eye(p) if prior_info is None else np.array(prior_info, float)
        chosen = []

        def best(mask):
            # log det(F + w j j^T) = log det F + log(1 + w j^T F^-1 j): rank-1 update,
            # so the greedy pick is the largest w j^T F^-1 j (all candidates at once)
            idx = np.flatnonzero(mask & allowed)
            idx = idx[~np.isin(idx, chosen)]
            Jc = Jth[idx]
            gain = w_s[idx] * np.einsum("sp,pq,sq->s", Jc, np.linalg.inv(F), Jc)
            return int(idx[int(np.argmax(gain))])

        K = len(self.checkpoints)
        for rp in ([] if required_times is None else required_times):
            mask = np.zeros(self.n_candidates, bool)
            pos = int(rp) % K
            mask[pos * self.n_obs:(pos + 1) * self.n_obs] = True
            s = best(mask)
            chosen.append(s); F = F + w_s[s] * np.outer(Jth[s], Jth[s])
        while len(chosen) < n_settings:
            s = best(np.ones(self.n_candidates, bool))
            chosen.append(s); F = F + w_s[s] * np.outer(Jth[s], Jth[s])
        return np.sort(np.array(chosen))

    def _allowed(self, kinds=None, times=None):
        allowed = np.ones(self.n_candidates, bool)
        if kinds is not None:
            ok = np.array([k in kinds for k in self.obs.kinds])
            allowed &= np.tile(ok, len(self.checkpoints))
        if times is not None:
            K = len(self.checkpoints)
            tmask = np.zeros(K, bool)
            tmask[[int(t) % K for t in times]] = True
            allowed &= np.repeat(tmask, self.n_obs)
        return allowed

    def random_settings(self, n_settings, rng, required_times=None, kinds=None, times=None):
        """Uniformly random distinct settings (baseline for select_settings), with the
        same constraints: one random setting at each required time, then the rest
        uniformly over the allowed candidates."""
        allowed = self._allowed(kinds, times)
        K = len(self.checkpoints)
        chosen = []
        for rp in ([] if required_times is None else required_times):
            pos = int(rp) % K
            idx = np.flatnonzero(allowed[pos * self.n_obs:(pos + 1) * self.n_obs]) + pos * self.n_obs
            chosen.append(int(rng.choice(idx)))
        idx = np.setdiff1d(np.flatnonzero(allowed), chosen)
        chosen += rng.choice(idx, n_settings - len(chosen), replace=False).tolist()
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

        def predict_jac(th):
            """Predictions and exact dy/dtheta (forward sensitivities), one rollout per pulse."""
            m = CavityQubitModel(with_params(self.base, names, th))
            out = [self.simulate_jac(c, names, model=m, settings=s)[:2] for c, s, _ in history]
            return np.concatenate([o[0] for o in out]), np.vstack([o[1] for o in out])

        def cost(th, yp):
            return float(np.sum((w * (y_meas - yp)) ** 2) + np.sum(((th - prior) / prior_std) ** 2))

        def chi2(yp):
            return float(np.sum((w * (y_meas - yp)) ** 2) / len(y_meas))

        def gauss_newton(theta):
            yp, Jth = predict_jac(theta)
            f = cost(theta, yp)
            for it in range(n_gn):
                if it > 0:
                    yp, Jth = predict_jac(theta)     # exact Jacobian at the accepted point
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


def print_fit_update(names, theta_old, theta_new, theta_std, theta_hw, chi2_pred, chi2_fit, scanned,
                     chi2_warn=3.0):
    """Per-iteration report of a parameter fit.

    chi2_pred: chi^2/meas of the newest data under the previous fit (before refitting),
    i.e. how well the model predicted data it had not seen. chi2_fit: after refitting on
    all data. theta_hw is the simulated hardware value (reference only; never used by the fit).
    """
    print(f"   fit: chi2/meas on new data {chi2_pred:.2f} (previous fit) -> {chi2_fit:.2f} (refit, all data)"
          + ("  [grid scan]" if scanned else ""))
    print(f"     {'parameter':<12}{'previous':>12}{'new':>12}{'change':>12}{'± std':>11}{'hardware':>12}{'error/std':>11}")
    for n, a, b, sd, hw in zip(names, theta_old, theta_new, theta_std, theta_hw):
        z = (b - hw) / sd if sd > 0 else float("nan")
        print(f"     {n:<12}{a:>12.6g}{b:>12.6g}{b - a:>+12.3g}{sd:>11.3g}{hw:>12.6g}{z:>+11.2f}")
    if chi2_fit > chi2_warn:
        print(f"     WARNING: chi2/meas {chi2_fit:.1f} >> 1 after the fit: the fitted model cannot reproduce "
              "the data (missing or mis-set parameter); the planned pulse will not transfer.")


def run_final_state_ilc(ilc: CatILC, ctrl0: CavityControls, target, hardware_params: CavityQubitParams,
                        fit_names, scan=None, prior_std=None, n_iter=6, r_rank=8, n_plan_steps=15,
                        anchor=1e-2, reg=1e-3, n_settings=16, required_times=(-1,), kinds=None,
                        shots=1000, seed=0, verbose=True, fitter=None, design="fisher"):
    """measure -> fit theta -> plan the final state on the fitted model (from ctrl0)
    -> pick the next settings (times x phase-space points) by Fisher information.

    Same loop as run_final_unitary_ilc. The hardware is the model built from
    hardware_params, used only through shot-noise measurements (and for the log).
    Each iteration measures `n_settings` (time, observable) settings with `shots` each.
    fitter : optional replacement for the built-in Gauss-Newton fit, e.g. a
             map_fit.MapFitter; called as fitter(history, theta) -> (theta, info). Its
             parameter names and prior nominals replace fit_names / the base values.
    design : how the measured settings are chosen each iteration (same budget,
             n_settings x shots, in every case):
             "fisher"        Bayesian D-optimal over time x observable (default)
             "random"        uniformly random over time x observable
             "fisher_final"  D-optimal, final time only
             "random_final"  random, final time only
             required_times is honoured by all four.
    Returns (final controls, log); log["settings"][i] are the flat setting indices
    measured at iteration i (decode with ilc.setting_info).
    """
    rng = np.random.default_rng(seed)
    hw = CavityQubitModel(hardware_params)
    if fitter is not None:
        fit_names = fitter.names
        theta_nom = np.asarray(fitter.params.nominal, float)
        prior_sd = np.asarray(fitter.params.prior_sigma_theta(np.zeros(len(fit_names))), float)
    else:
        theta_nom = np.array([getattr(ilc.base, n) for n in fit_names], float)
        prior_sd = (np.ones(len(fit_names)) if prior_std is None else np.asarray(prior_std, float))
    prior_info = np.diag(1 / prior_sd ** 2)
    theta = theta_nom.copy()
    req = None if required_times is None else list(required_times)
    if design not in ("fisher", "random", "fisher_final", "random_final"):
        raise ValueError(f"unknown design {design!r}")
    d_times = [-1] if design.endswith("_final") else None
    d_rng = np.random.default_rng([seed, 1])          # separate stream from the shot noise

    def pick(c, th):
        if design.startswith("random"):
            return ilc.random_settings(n_settings, d_rng, required_times=req, kinds=kinds, times=d_times)
        m = CavityQubitModel(with_params(ilc.base, fit_names, th))
        y, Jth, _ = ilc.simulate_jac(c, fit_names, model=m)      # y and exact dy/dtheta, one pass
        return ilc.select_settings(Jth, n_settings, y, shots, required_times=req, kinds=kinds,
                                   times=d_times, prior_info=prior_info)

    pos = pick(ctrl0, theta)
    log = {"F_hw": [], "F_model": [], "theta": [], "theta_std": [], "chi2": [], "settings": [],
           "fit_names": list(fit_names), "design": design}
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
        # how well the current fitted model predicts the NEW data, before refitting on it
        w_new = np.sqrt(shots / np.maximum(1 - y_meas ** 2, 1 / shots))
        y_prev, _ = ilc.simulate(c_k, model=CavityQubitModel(with_params(ilc.base, fit_names, theta)),
                                 settings=pos)
        chi2_pred = float(np.mean((w_new * (y_meas - y_prev)) ** 2))
        log.setdefault("chi2_pred", []).append(chi2_pred)
        theta_old = theta.copy()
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
            print_fit_update(fit_names, theta_old, theta, info["theta_std"],
                             [getattr(hardware_params, n) for n in fit_names],
                             chi2_pred, info["chi2_per_meas"], info["scanned"])
            print(f"   planned model fidelity {pinfo['fidelity'][0]:.5f} -> {pinfo['fidelity'][-1]:.5f}")
        pos = pick(c_k, theta)
    return c_k, log


# --------------------------------------------------------------------------- #
# Animation: Wigner functions during a rollout, next to the pulse
# --------------------------------------------------------------------------- #
def animate_rollout(model: CavityQubitModel, ctrl: CavityControls, psi0, path, title="",
                    n_frames=200, fps=15, xmax=3.5, n_grid=81, dpi=80, slow_edges=0.2, slow_factor=6.0):
    """Save a GIF of the cavity Wigner function during a rollout, next to the pulse.

    Left: Wigner functions of the lab-frame cavity state conditioned on the qubit
    being measured in g and in e at each time (the unconditioned state would hide
    the cat's interference fringes, which have opposite sign in the two branches).
    Right: the pulse waveforms (cavity field xi; qubit drive), with a circle on each
    channel and a vertical line at the current time. Returns `path`.

    Playback slows down in the first and last `slow_edges` us (where the state
    changes fastest): frames are sampled `slow_factor` times more densely in time
    there, at a constant frame rate. slow_factor=1 gives uniform sampling.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    states, _ = model.rollout(ctrl, psi0)
    N, u, tm = ctrl.n_slices, ctrl.u, ctrl.t_mid
    t_edge = np.arange(N + 1) * ctrl.dt
    weight = np.where((t_edge < slow_edges) | (t_edge > ctrl.duration - slow_edges), slow_factor, 1.0)
    progress = np.concatenate([[0.0], np.cumsum(0.5 * (weight[1:] + weight[:-1]))])   # playback position
    ks = np.unique(np.interp(np.linspace(0, progress[-1], n_frames), progress, np.arange(N + 1))
                   .round().astype(int))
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
