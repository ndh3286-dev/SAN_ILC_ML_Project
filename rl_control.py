"""
Reinforcement-learning counterpart of the final-unitary SVD-ILC (ilc.py).

Same problem, different learner. The nominal pulse a0, the hardware model, the target
map, the pulse modes V_r and the score (final-map fidelity) all come from the ILC code:

    input state vectors psi_s --> policy network --> N(mu, diag(sigma^2)) over c in R^r
    pulse:   a = a0 + scales * (V_r c)        V_r = top-r right-singular vectors of J_U
    reward:  measured on the hardware model only (no model, no gradients)

This is a one-step contextual bandit trained with PPO, the formulation of Jaouadi &
Ashhab, PRA 114, 022463 (2026), with two changes: the action basis is the SVD modes of
the ILC instead of cosines, and the context is the input state vectors instead of the
device offsets.

The network takes a *set* of input states and pools over it, which covers two tasks:
    gate task  : the set is the whole computational basis -> one pulse for every input.
                 This is the ILC objective (a unitary cannot depend on its input).
    state task : the set is a single state -> a different pulse for each input state.
                 An easier state-transfer problem; it does not implement a gate.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from ilc import (SVDILC, ctrl_to_array, embedded_paulis, product_state, run_final_unitary_ilc,
                 with_parameters)
from two_qubit_model import Controls, TwoQubitModel

PROBE_LABELS = [(a, b) for a in ("0", "1", "+", "+i") for b in ("0", "1", "+", "+i")]


# --------------------------------------------------------------------------- #
# Batched simulator
# --------------------------------------------------------------------------- #
class BatchedHardware:
    """U_T[:, comp] for a batch of pulses; same slice Hamiltonians as TwoQubitModel.

    Each slice propagator is a 6th-order Taylor expansion of exp(-i H_k dt) and the
    slices are multiplied pairwise. Agrees with SVDILC.simulate_rollout (check_simulator).
    """

    def __init__(self, model: TwoQubitModel, n_slices: int, dt: float, chunk: int = 16):
        self.model, self.N, self.dt, self.chunk = model, n_slices, dt, chunk
        self.comp = model.computational_indices()
        t_mid = (np.arange(n_slices) + 0.5) * dt
        Ex = model.H_ex.full()
        phase = np.exp(1j * model.delta * t_mid)[:, None, None]
        drift = model.H_anharm.full()[None] + phase * Ex + phase.conj() * Ex.conj().T
        self.drift = torch.from_numpy(drift)                          # (N, D, D)
        ops = [h.full() for h in (*model.H_z, *model.H_x, *model.H_y)]
        self.ops = torch.from_numpy(np.stack(ops)).reshape(6, -1)     # (6, D*D)

    def final_columns(self, pulses: np.ndarray) -> np.ndarray:
        """pulses (B, 6, N) in physical units -> U_T[:, comp], shape (B, D, 4)."""
        return np.concatenate([self._columns(pulses[i:i + self.chunk])
                               for i in range(0, len(pulses), self.chunk)])

    def _columns(self, a):
        B, _, N = a.shape
        currents = a[:, :2].transpose(1, 0, 2).reshape(2, -1)
        coeff = a.copy()
        coeff[:, :2] = self.model.detuning(currents).reshape(2, B, N).transpose(1, 0, 2)
        D = self.drift.shape[-1]
        coeff = torch.from_numpy(coeff).transpose(1, 2).reshape(B * N, 6).to(self.ops.dtype)
        X = (coeff @ self.ops).reshape(B, N, D, D) + self.drift
        X = (-1j * self.dt * X).reshape(B * N, D, D)
        Id = torch.eye(D, dtype=X.dtype)
        X2 = torch.bmm(X, X)
        X3 = torch.bmm(X2, X)
        U = Id + X + X2 / 2 + torch.bmm(X3, Id / 6 + X / 24 + X2 / 120 + X3 / 720)
        U = U.reshape(B, N, D, D)
        while U.shape[1] > 1:                                         # later slice on the left
            n = U.shape[1]
            tail = U[:, n - 1:] if n % 2 else None
            U = torch.matmul(U[:, 1::2], U[:, 0:n - n % 2:2])
            if tail is not None:
                U = torch.cat([U, tail], dim=1)
        return U[:, 0][:, :, self.comp].numpy()


def fidelity_from_columns(Uc: np.ndarray, T: np.ndarray, comp) -> np.ndarray:
    """Batched version of the ILC score (ilc.tracking_fidelity on the computational block)."""
    A, B = T[comp], Uc[:, comp]
    overlap = np.abs(np.einsum("ij,bij->b", A.conj(), B)) ** 2
    return overlap / (np.sum(np.abs(A) ** 2) * np.sum(np.abs(B) ** 2, axis=(1, 2)))


def check_simulator(hardware: BatchedHardware, ilc, ctrl: Controls) -> float:
    """Largest element-wise difference from SVDILC.simulate_rollout on `ctrl`."""
    _, U = ilc.simulate_rollout(ctrl, model=hardware.model)
    return float(np.abs(hardware.final_columns(ctrl_to_array(ctrl)[None])[0]
                        - U.full()[:, hardware.comp]).max())


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def computational_states(model: TwoQubitModel) -> np.ndarray:
    """The four computational input states as rows, shape (4, D)."""
    D = int(np.prod(model.dims))
    return np.eye(D, dtype=complex)[model.computational_indices()]


def haar_states(model: TwoQubitModel, n: int, rng) -> np.ndarray:
    """n Haar-random states of the computational subspace, shape (n, D)."""
    z = rng.normal(size=(n, 4)) + 1j * rng.normal(size=(n, 4))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z @ computational_states(model)


class PulseBandit:
    """Mode coefficients in, reward out.

    V_r     : (6N, r) pulse modes in the ILC's scaled control units.
    target  : D x 4 computational columns of the target map.
    shots   : shots per probe state; None gives the exact expectation value.

    Survival probability of a state psi: apply the pulse, undo the ideal target map and
    count returns, p = |<T psi | U_T psi>|^2, estimated from `shots` binomial samples.
    """

    def __init__(self, hardware: BatchedHardware, ctrl0: Controls, V_r, scales, target,
                 shots=1000, seed=0):
        self.hw, self.V, self.T, self.shots = hardware, np.asarray(V_r), np.asarray(target), shots
        self.a0 = ctrl_to_array(ctrl0)
        self.dt, self.scales = ctrl0.dt, np.asarray(scales)
        self.rng = np.random.default_rng(seed)
        probes = np.stack([product_state(hardware.model, *lab).full().ravel() for lab in PROBE_LABELS])
        self.probes = probes[:, hardware.comp]                         # (16, 4)
        self.n_pulses = self.n_shots = 0

    @property
    def n_modes(self):
        return self.V.shape[1]

    def pulses(self, coeffs) -> np.ndarray:
        da = (np.atleast_2d(coeffs) @ self.V.T).reshape(-1, *self.a0.shape)
        return self.a0 + da * self.scales[:, None]

    def controls(self, coeffs) -> Controls:
        a = self.pulses(coeffs)[0]
        return Controls(self.dt, a[0:2], a[2:4], a[4:6])

    def true_fidelity(self, coeffs) -> np.ndarray:
        """Exact final-map fidelity. For logging only: not counted, never seen by the policy."""
        return fidelity_from_columns(self.hw.final_columns(self.pulses(coeffs)), self.T, self.hw.comp)

    def survival(self, coeffs, psi) -> np.ndarray:
        """Exact survival probabilities; psi (S, 4) shared by all pulses or (B, S, 4)."""
        Uc = self.hw.final_columns(self.pulses(coeffs))
        psi = np.broadcast_to(psi, (len(Uc), *np.shape(psi)[-2:]))
        out, ideal = np.einsum("bdi,bsi->bsd", Uc, psi), np.einsum("di,bsi->bsd", self.T, psi)
        return np.clip(np.abs(np.einsum("bsd,bsd->bs", ideal.conj(), out)) ** 2, 0, 1)

    def _sample(self, p):
        self.n_pulses += len(p)
        if self.shots is None:
            return p
        self.n_shots += p.size * self.shots
        return self.rng.binomial(self.shots, p) / self.shots

    def gate_reward(self, coeffs) -> np.ndarray:
        """Mean survival over 16 product probes (superpositions, so relative phases count)."""
        return self._sample(self.survival(coeffs, self.probes)).mean(axis=1)

    def state_reward(self, coeffs, states) -> np.ndarray:
        """Survival of each pulse's own input state; states (B, D)."""
        return self._sample(self.survival(coeffs, states[:, None, self.hw.comp]))[:, 0]


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
class StatePolicy(nn.Module):
    """Set of input state vectors -> Gaussian over the r mode coefficients.

    Each state (Re, Im stacked) goes through the same encoder, the codes are averaged
    over the set, and a linear head gives mu and log sigma. The head starts near zero, so
    training starts from the nominal pulse with exploration width sigma0. A second
    network estimates the expected reward of the state set (baseline).
    """

    def __init__(self, state_dim: int, n_modes: int, hidden: int = 64, sigma0: float = 1.0):
        super().__init__()
        def mlp():
            return nn.Sequential(nn.Linear(2 * state_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.encoder, self.head = mlp(), nn.Linear(hidden, 2 * n_modes)
        self.value_encoder, self.value_head = mlp(), nn.Linear(hidden, 1)
        self.log_sigma0 = float(np.log(sigma0))
        nn.init.normal_(self.head.weight, std=1e-2)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def features(states) -> torch.Tensor:
        """Complex (..., D) -> real float32 (..., 2D)."""
        states = np.asarray(states)
        return torch.from_numpy(np.concatenate([states.real, states.imag], axis=-1).astype(np.float32))

    def forward(self, x):
        """x (B, S, 2D) -> Normal with batch shape (B, r)."""
        mu, log_sigma = self.head(self.encoder(x).mean(dim=1)).chunk(2, dim=-1)
        return torch.distributions.Normal(mu, torch.exp((log_sigma + self.log_sigma0).clamp(-6, 1)))

    def value(self, x):
        return self.value_head(self.value_encoder(x).mean(dim=1)).squeeze(-1)

    @torch.no_grad()
    def mean_coefficients(self, states) -> np.ndarray:
        """Greedy action for state sets of shape (S, D) or (B, S, D); returns (B, r)."""
        x = self.features(states)
        return self(x[None] if x.ndim == 2 else x).mean.numpy().astype(float)


# --------------------------------------------------------------------------- #
# PPO
# --------------------------------------------------------------------------- #
def ppo_update(policy, opt, x, actions, rewards, epochs, clip, value_coef, entropy_coef, target_kl):
    """Several clipped-PPO gradient steps on one batch of one-step episodes."""
    with torch.no_grad():
        logp_old = policy(x).log_prob(actions).sum(-1)
        adv = rewards - policy.value(x)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(epochs):
        dist = policy(x)
        log_ratio = dist.log_prob(actions).sum(-1) - logp_old
        ratio = log_ratio.exp()
        surrogate = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
        value_loss = (policy.value(x) - rewards).pow(2).mean()
        loss = -surrogate + value_coef * value_loss - entropy_coef * dist.entropy().sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
        with torch.no_grad():
            if (ratio - 1 - log_ratio).mean() > target_kl:
                break


def train_rl(env: PulseBandit, task="gate", n_updates=150, batch=64, epochs=10, lr=1e-3,
             clip=0.2, value_coef=0.5, entropy_coef=0.0, target_kl=0.05, sigma0=1.0,
             hidden=64, seed=0, eval_states=None, verbose=False):
    """Train a StatePolicy by PPO. Every sampled pulse is one hardware episode.

    task        : "gate" (one pulse for all inputs) or "state" (one pulse per Haar-random input).
    eval_states : (K, D) held-out states, scored after each update in the state task.
    Returns (policy, log). log["F_hw"] is the exact score of the mean action after each
    update: final-map fidelity (gate) or mean survival on eval_states (state). As in
    the ILC log it is hardware truth that the learner never sees.
    """
    if task not in ("gate", "state"):
        raise ValueError("task must be 'gate' or 'state'")
    if task == "state" and eval_states is None:
        raise ValueError("the state task needs eval_states")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = env.hw.model
    basis = computational_states(model)
    policy = StatePolicy(basis.shape[1], env.n_modes, hidden, sigma0)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    log = {"F_hw": [], "reward": [], "sigma": [], "pulses": [], "shots": [], "time": []}
    pulses0, shots0, t0 = env.n_pulses, env.n_shots, time.perf_counter()

    def record(reward):
        sets = basis[None] if task == "gate" else eval_states[:, None]
        mu = policy.mean_coefficients(sets)
        with torch.no_grad():
            sigma = float(policy(policy.features(sets)).stddev.mean())
        F = (env.true_fidelity(mu) if task == "gate"
             else env.survival(mu, eval_states[:, None, env.hw.comp])[:, 0]).mean()
        for key, val in zip(log, (float(F), reward, sigma, env.n_pulses - pulses0,
                                  env.n_shots - shots0, time.perf_counter() - t0)):
            log[key].append(val)

    record(np.nan)
    for it in range(1, n_updates + 1):
        states = (np.repeat(basis[None], batch, axis=0) if task == "gate"
                  else haar_states(model, batch, rng)[:, None])
        x = policy.features(states)
        with torch.no_grad():
            actions = policy(x).sample()
        c = actions.numpy().astype(float)
        r = env.gate_reward(c) if task == "gate" else env.state_reward(c, states[:, 0])
        ppo_update(policy, opt, x, actions, torch.from_numpy(r.astype(np.float32)),
                   epochs, clip, value_coef, entropy_coef, target_kl)
        record(float(r.mean()))
        if verbose and (it % verbose == 0 or it == n_updates):
            print(f"update {it:4d}: {log['pulses'][-1]:6d} pulses, reward {r.mean():.4f}, "
                  f"fidelity {log['F_hw'][-1]:.5f}, sigma {log['sigma'][-1]:.3f}")
    return policy, {k: np.array(v) for k, v in log.items()}


# --------------------------------------------------------------------------- #
# Reference: what the mode basis can reach
# --------------------------------------------------------------------------- #
def subspace_ceiling(env: PulseBandit, hw_ilc, starts, n_steps=20):
    """Best final-map fidelity found inside span(V_r), using exact hardware gradients.

    An oracle (Levenberg-Marquardt on the true hardware model), not a competitor: it
    separates "the modes cannot express the correction" from "the learner did not find
    it". It is a local search, so the result is a lower bound on the true ceiling.

    hw_ilc : SVDILC built on the hardware model, for compute_unitary_jacobian.
    starts : iterable of starting coefficient vectors.
    Returns (fidelity, coefficients).
    """
    def linearize(c):
        J, Uc = hw_ilc.compute_unitary_jacobian(env.controls(c))
        z = np.vdot(env.T.ravel(), Uc.ravel())
        rot = np.exp(-1j * np.angle(z))
        e, A = (rot * Uc - env.T).ravel(), rot * J
        return np.r_[e.real, e.imag], np.vstack([A.real, A.imag]) @ env.V

    best = (-1.0, None)
    for c in starts:
        c, lam = np.array(c, float), 1e-2
        e, A = linearize(c)
        for _ in range(n_steps):
            c_new = c - np.linalg.solve(A.T @ A + lam * np.eye(len(c)), A.T @ e)
            e_new, A_new = linearize(c_new)
            if e_new @ e_new < e @ e:
                c, e, A, lam = c_new, e_new, A_new, lam / 5
            else:
                lam *= 10
        F = float(env.true_fidelity(c)[0])
        if F > best[0]:
            best = (F, c)
    return best


def first_crossing(x, F, level):
    """First x at which F reaches `level` (None if it never does)."""
    hit = np.flatnonzero(np.asarray(F) >= level)
    return None if len(hit) == 0 else x[hit[0]]


# --------------------------------------------------------------------------- #
# Hidden hardware errors: one (method, error, seed) run per worker process
# --------------------------------------------------------------------------- #
def hidden_error_trial(job: dict) -> dict:
    """Run one learner on hardware with an extra error that the ILC's FIT list omits.

    Lives here, not in the notebook, so that worker processes can import it.
    job keys
        method      : "ilc", "rl" or "map" (ILC with map_fit.MapFitter over job["priors"]).
        error       : (parameter name, value) set on top of real_params.
        seed, threads
        params, real_params, ctrl, checkpoints, target (D x 4 columns), modes (6N, r)
        ilc, rl     : settings for run_final_unitary_ilc / train_rl.
    Returns the exact fidelity after each iteration (F_hw), the pulses used, and the final
    fitted parameters (ILC) or coefficients (RL).
    """
    torch.set_num_threads(job["threads"])
    model = TwoQubitModel(job["params"])
    hw_model = with_parameters(job["real_params"], [job["error"][0]], [job["error"][1]])
    ctrl, method = job["ctrl"], job["method"]
    obs = list(embedded_paulis(model).values())
    states = [product_state(model, "0", "0"), product_state(model, "+", "+")]
    ilc = SVDILC(model, states, obs, job["checkpoints"])
    shots = job["ilc"]["shots"]

    if method == "rl":
        env = PulseBandit(BatchedHardware(hw_model, ctrl.n_slices, ctrl.dt), ctrl, job["modes"],
                          ilc.scales, job["target"], shots=shots, seed=job["seed"])
        policy, log = train_rl(env, seed=job["seed"], **job["rl"])
        c = policy.mean_coefficients(computational_states(hw_model))[0]
        return {"F_hw": log["F_hw"], "pulses": log["pulses"], "c": c}

    fitter = None
    if method == "map":
        from map_fit import MapFitter
        names = job["priors"].names

        def predict(theta, history):
            m = with_parameters(job["params"], names, theta)
            return np.concatenate([ilc.simulate_rollout(c, model=m, times=t)[0] for c, t, _ in history])

        fitter = MapFitter(job["priors"], predict, shots, verbose=False, **job["map"])
    _, log = run_final_unitary_ilc(ilc, ctrl, job["target"], job["params"], hw_model,
                                   job["fit_names"], fitter=fitter, seed=job["seed"], verbose=False,
                                   **job["ilc"])
    return {"F_hw": np.array(log["F_hw"]), "pulses": np.arange(len(log["F_hw"])),
            "theta": log["theta"][-1], "names": log["fit_names"], "chi2": np.array(log["chi2"])}
