"""
Subspace hardware-in-the-loop ILC (model-agnostic).

Offline (models only)
  1. Ensemble + POD: sample plausible models (every parameter perturbed within a
     prior), plan the final-map correction a*(theta) - a0 for each, and take the
     SVD of the stacked corrections. The top right-singular vectors V span the
     corrections any plausible mismatch needs, without naming the error source.
     Coordinates c are whitened by the ensemble spread: a(c) = a0 + V diag(s_c) c.
  2. Measurement design: candidate final-time settings are (product input state,
     two-qubit Pauli). A greedy D-optimal search picks the settings with the most
     Fisher information about c.

Online (hardware only, no model)
  3. Sketch the hardware Jacobian dy/dc with r + p random perturbations, then run
     damped Gauss-Newton (Levenberg-Marquardt) steps on the measured final-time
     error e = y_meas - y_target, refining the Jacobian with Broyden rank-1
     updates from every new measurement. Steps that do not reduce the measured
     cost are rejected (damping increased), but still used for the Broyden update.

Costs are counted in pulse runs; each run measures every chosen setting with
`shots` shots.
"""

from __future__ import annotations

import itertools

import numpy as np
import qutip as qt

from ilc import (SVDILC, array_to_ctrl, ctrl_to_array, product_state, set_param,
                 with_parameters)
from two_qubit_model import Controls, SystemParams, TwoQubitModel


# --------------------------------------------------------------------------- #
# 1. Ensemble of plausible models and POD of their optimal corrections
# --------------------------------------------------------------------------- #
def sample_thetas(prior: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform samples from prior = {name: (lo, hi)}, shape (n, p)."""
    lo = np.array([v[0] for v in prior.values()])
    hi = np.array([v[1] for v in prior.values()])
    return lo + (hi - lo) * rng.random((n, len(prior)))


def ensemble_corrections(ilc: SVDILC, ctrl0: Controls, U_target, base_params: SystemParams,
                         prior: dict, n_models: int = 30, seed: int = 0, verbose: bool = True,
                         **plan_kwargs) -> dict:
    """Plan the final-unitary correction for each sampled model.

    Returns dict with thetas (n, p), deltas (n, 6, N) [physical units],
    F_before / F_after (model fidelity of a0 and of the planned pulse).
    plan_kwargs go to SVDILC.plan_final_unitary (r_rank, n_steps, anchor, ...).
    """
    rng = np.random.default_rng(seed)
    names = list(prior)
    thetas = sample_thetas(prior, n_models, rng)
    a0 = ctrl_to_array(ctrl0)
    model0 = ilc.model
    deltas, F0, F1 = [], [], []
    for k, th in enumerate(thetas):
        ilc.model = with_parameters(base_params, names, th)
        c, info = ilc.plan_final_unitary(ctrl0, U_target, a_anchor=ctrl0, **plan_kwargs)
        deltas.append(ctrl_to_array(c) - a0)
        F0.append(info["fidelity"][0])
        F1.append(info["fidelity"][-1])
        if verbose:
            print(f"  model {k + 1:3d}/{n_models}: fidelity {F0[-1]:.4f} -> {F1[-1]:.5f}")
    ilc.model = model0
    return {"names": names, "thetas": thetas, "deltas": np.array(deltas),
            "F_before": np.array(F0), "F_after": np.array(F1)}


def pod_basis(deltas: np.ndarray, scales: np.ndarray, r: int):
    """SVD of the stacked corrections (scaled units, not mean-centred: zero = no correction).

    Returns V (6N, r) orthonormal modes in scaled units, singular values S (all),
    ensemble coefficients C (n, r), and their spread s_c (r,) for whitening.
    """
    X = (deltas / scales[None, :, None]).reshape(len(deltas), -1)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    V = Vt[:r].T
    C = X @ V
    s_c = np.sqrt(np.mean(C ** 2, axis=0))
    return V, S, C, s_c


# --------------------------------------------------------------------------- #
# 2. Final-time measurement settings
# --------------------------------------------------------------------------- #
def two_qubit_paulis(model: TwoQubitModel) -> dict:
    """The 15 non-identity two-qubit Paulis on the {0,1} subspaces ('I' = identity on all levels)."""
    n = model.p.n_levels
    b0, b1 = qt.basis(n, 0), qt.basis(n, 1)
    single = {"I": qt.qeye(n),
              "X": b0 * b1.dag() + b1 * b0.dag(),
              "Y": -1j * b0 * b1.dag() + 1j * b1 * b0.dag(),
              "Z": b0.proj() - b1.proj()}
    out = {}
    for a, b in itertools.product("IXYZ", repeat=2):
        if a == b == "I":
            continue
        out[a + b] = qt.tensor(single[a], single[b])
    return out


class FinalTimeSettings:
    """Candidate settings (input product state, two-qubit Pauli) evaluated from U_T."""

    INPUTS = ["0", "1", "+", "+i"]

    def __init__(self, model: TwoQubitModel):
        self.in_labels = [a + "," + b for a, b in itertools.product(self.INPUTS, repeat=2)]
        self.psi_in = np.stack([product_state(model, a, b).full().ravel()
                                for a, b in itertools.product(self.INPUTS, repeat=2)], axis=1)
        P = two_qubit_paulis(model)
        self.obs_labels = list(P)
        self.obs = np.stack([o.full() for o in P.values()])
        self.labels = [(i, o) for i in self.in_labels for o in self.obs_labels]
        self.n = len(self.labels)

    def expectations(self, U: np.ndarray) -> np.ndarray:
        """All candidate expectation values for final unitary U (D x D), shape (n,)."""
        out = U @ self.psi_in                                   # (D, n_in)
        y = np.einsum("ds,ode,es->so", out.conj(), self.obs, out).real
        return y.ravel()                                        # input-major


def select_settings(J: np.ndarray, y: np.ndarray, n_settings: int, shots: int, ridge=1e-9):
    """Greedy D-optimal choice of rows of J (settings) for estimating c (binomial weights)."""
    w = shots / np.maximum(1 - y ** 2, 1 / shots)
    chosen, F = [], ridge * np.eye(J.shape[1])
    for _ in range(n_settings):
        best = max((k for k in range(len(y)) if k not in chosen),
                   key=lambda k: np.linalg.slogdet(F + w[k] * np.outer(J[k], J[k]))[1])
        chosen.append(best)
        F = F + w[best] * np.outer(J[best], J[best])
    return np.array(sorted(chosen))


# --------------------------------------------------------------------------- #
# 3. Subspace hardware-in-the-loop ILC
# --------------------------------------------------------------------------- #
class SubspaceILC:
    """Pulse family a(c) = a0 + V diag(s_c) c and its final-time measurements."""

    def __init__(self, ilc: SVDILC, ctrl0: Controls, V: np.ndarray, s_c: np.ndarray,
                 settings: FinalTimeSettings, chosen: np.ndarray | None = None):
        self.ilc, self.ctrl0 = ilc, ctrl0
        self.a0 = ctrl_to_array(ctrl0)
        self.V, self.s_c = V, np.asarray(s_c, dtype=float)
        self.r = V.shape[1]
        self.settings = settings
        self.chosen = np.arange(settings.n) if chosen is None else np.asarray(chosen)

    def pulse(self, c) -> Controls:
        da = (self.V @ (self.s_c * np.asarray(c))).reshape(6, -1) * self.ilc.scales[:, None]
        return array_to_ctrl(self.a0 + da, self.ctrl0.dt)

    def final_unitary(self, c, model, substeps=1) -> np.ndarray:
        _, U = self.ilc.simulate_rollout(self.pulse(c), model=model, substeps=substeps)
        return U.full()

    def y(self, c, model, substeps=1, all_settings=False) -> np.ndarray:
        y = self.settings.expectations(self.final_unitary(c, model, substeps))
        return y if all_settings else y[self.chosen]

    def model_jacobian(self, model, c=None, h=1e-3, all_settings=True) -> np.ndarray:
        """dy/dc on a model by central differences (design only; never used online)."""
        c = np.zeros(self.r) if c is None else np.asarray(c, float)
        cols = []
        for i in range(self.r):
            e = np.zeros(self.r)
            e[i] = h
            cols.append((self.y(c + e, model, all_settings=all_settings)
                         - self.y(c - e, model, all_settings=all_settings)) / (2 * h))
        return np.stack(cols, axis=1)


class Hardware:
    """Black-box device: runs a pulse and returns shot-noise estimates of the chosen settings."""

    def __init__(self, sub: SubspaceILC, model: TwoQubitModel, shots=1000, substeps=4, seed=0):
        self.sub, self.model, self.shots, self.substeps = sub, model, shots, substeps
        self.rng = np.random.default_rng(seed)
        self.runs = 0

    def measure(self, c) -> np.ndarray:
        self.runs += 1
        y = self.sub.y(c, self.model, self.substeps)
        p = np.clip((1 + y) / 2, 0, 1)
        return 2 * self.rng.binomial(self.shots, p) / self.shots - 1


def run_subspace_ilc(sub: SubspaceILC, hw: Hardware, y_target: np.ndarray, n_iter=15,
                     sketch_step=2.0, oversample=2, damping=1.0, gain=1.0,
                     lam_min=1e-4, lam_max=1e2, resketch_after=3, remeasure=True,
                     U_target=None, seed=0, verbose=True):
    """Online loop. Only hw.measure() touches the device; the model is never used.

    sketch_step    : perturbation size in whitened units (ensemble std = 1).
    damping        : initial Levenberg-Marquardt damping relative to the largest
                     eigenvalue of J^T W J; x4 on a rejected step, /2 on accept,
                     kept within [lam_min, lam_max] so it can never freeze the loop.
    resketch_after : re-estimate J by a fresh sketch at the current point after
                     this many consecutive rejections (Broyden drift / noise), and
                     reset the damping.
    remeasure      : measure the current pulse again every iteration and compare
                     the candidate against that fresh value, so an accepted point's
                     lucky (low-noise) measurement does not block later steps.
    U_target       : if given, the true hardware fidelity is logged (evaluation only).
    Returns (final c, log). Each iteration costs 1 run (+1 with remeasure); a
    re-sketch costs r + oversample runs.
    """
    rng = np.random.default_rng(seed)
    r = sub.r
    comp = sub.ilc.model.computational_indices()
    T = None
    if U_target is not None:
        T = U_target.full() if isinstance(U_target, qt.Qobj) else np.asarray(U_target)
        T = T[:, comp]

    def truth(c):
        if T is None:
            return np.nan
        return sub.ilc.final_fidelity(sub.pulse(c), T, model=hw.model)

    def cost(y):
        w = hw.shots / np.maximum(1 - y ** 2, 1 / hw.shots)
        return float(np.sum(w * (y - y_target) ** 2))

    log = {"F_hw": [], "cost": [], "runs": [], "accepted": [], "c": [], "resketch_runs": []}
    c = np.zeros(r)
    y = hw.measure(c)

    def sketch(c, y):
        """Randomized sketch of the hardware Jacobian in the subspace (r + oversample runs)."""
        Om = rng.standard_normal((r, r + oversample))
        Om *= sketch_step / np.linalg.norm(Om, axis=0, keepdims=True)
        dY = np.stack([hw.measure(c + Om[:, j]) - y for j in range(Om.shape[1])], axis=1)
        return dY @ np.linalg.pinv(Om)

    J = sketch(c, y)

    def record(accepted):
        log["F_hw"].append(truth(c))
        log["cost"].append(cost(y))
        log["runs"].append(hw.runs)
        log["accepted"].append(accepted)
        log["c"].append(c.copy())
        if verbose:
            print(f"iter {len(log['F_hw']) - 1:2d}: hardware fidelity {log['F_hw'][-1]:.5f}  "
                  f"measured cost {log['cost'][-1]:.1f}  runs {hw.runs}"
                  + ("" if accepted else "  (step rejected)"))

    record(True)
    lam = damping
    n_reject = 0
    for _ in range(n_iter):
        if n_reject >= resketch_after:
            J = sketch(c, y)
            lam, n_reject = damping, 0
            log["resketch_runs"].append(hw.runs)
            if verbose:
                print(f"   re-sketched the Jacobian (runs {hw.runs})")
        if remeasure and len(log["F_hw"]) > 1:
            y = hw.measure(c)                       # fresh, unbiased value at the current point
        w = hw.shots / np.maximum(1 - y ** 2, 1 / hw.shots)
        A = J * np.sqrt(w)[:, None]
        b = -(y - y_target) * np.sqrt(w)
        H = A.T @ A
        dc = np.linalg.solve(H + lam * np.max(np.linalg.eigvalsh(H)) * np.eye(r), A.T @ b)
        c_new = c + gain * dc
        y_new = hw.measure(c_new)
        # Broyden rank-1 update with whatever we observed
        s = c_new - c
        J = J + np.outer((y_new - y) - J @ s, s) / max(s @ s, 1e-12)
        if cost(y_new) < cost(y):
            c, y = c_new, y_new
            lam = max(lam / 2, lam_min)
            n_reject = 0
            record(True)
        else:
            lam = min(lam * 4, lam_max)
            n_reject += 1
            record(False)
    return c, log


def save_ensemble(path, ens: dict) -> None:
    np.savez_compressed(path, names=np.array(ens["names"]), thetas=ens["thetas"], deltas=ens["deltas"],
                        F_before=ens["F_before"], F_after=ens["F_after"])


def load_ensemble(path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {"names": [str(n) for n in d["names"]], "thetas": d["thetas"], "deltas": d["deltas"],
            "F_before": d["F_before"], "F_after": d["F_after"]}
