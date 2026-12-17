"""
Model-free reinforcement-learning counterpart of the final-unitary SVD-ILC (ilc.py).

Follows the residual contextual-bandit calibration of Jaouadi & Ashhab, PRA 114, 022463
(2026), Sec. IV, with the device parameters of this project in place of the paper's:

    paper (two qutrits)                         here (two flux-tunable transmons)
    ------------------------------------------  ------------------------------------------
    uncertain parameters  (d_omega1, d_omega2)  crosstalk deviations (d_m12, d_m21)  [pH]
    noise model           N(0, sigma_omega^2)   N(0, sigma_m^2), each entry independently
    context               o = d_omega / sigma   o = (d_m12, d_m21) / sigma_m
    baseline pulse        GRAPE (QOCT) pulse    nominal pulse a0 (designed for M_nominal)
    target                CZ3                   U_TARGET, the nominal pulse's offline map
    correction (Eq. 9)    sum_k c_ik cos[pi k (j + 1/2) / N],  k = 1..K, per channel
    action                a in [-1, 1]^(2K)     a in [-1, 1]^(n_channels K), c_ik = scale_i a_ik
    reward                F_DRL - F_QOCT        F(a0 + da) - F(a0) on the same device
    fidelity (Eq. 7)      average gate fidelity average gate fidelity, leakage-aware
    agents                SAC, TD3, DDPG, PPO   SAC, PPO (2 x 256 ReLU, lr 3e-4)

One episode (Sec. IV.C):
    1. draw a device: d_m ~ N(0, sigma_m^2 I_2), M = M_nominal + d_m off the diagonal
    2. F_base = F(a0; M)                               baseline on that device
    3. o = (d_m + noise) / sigma_m                     context (noise = estimation error, Sec. VI.E)
    4. agent returns a in [-1, 1]^(n_ch K)             one forward pass
    5. pulse a0 + da(a) via Eq. (9); F_RL = F(a0 + da; M)
    6. r = F_RL - F_base, episode ends

The agent is model-free: it sees only the context and the scalar reward. It gets no
gradients, no Hamiltonian and no SVD modes. As in the paper, training runs on simulated
devices drawn from the noise model; deployment on a device is a single forward pass
given that device's (estimated) crosstalk.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch
from torch import nn

from ilc import (CHANNELS, SVDILC, ctrl_to_array, embedded_paulis, product_state,
                 run_final_unitary_ilc, with_parameters)
from two_qubit_model import PHI0_PH_MA, Controls, TwoQubitModel


# --------------------------------------------------------------------------- #
# Batched simulator with a crosstalk matrix per pulse
# --------------------------------------------------------------------------- #
class BatchedHardware:
    """U_T[:, comp] for a batch of pulses, each on its own crosstalk matrix M.

    Same slice Hamiltonians as TwoQubitModel.slice_hamiltonians. Each slice propagator is
    a 6th-order Taylor expansion of exp(-i H_k dt) and the slices are multiplied pairwise.
    Every other parameter (J, f_max, alpha, flux offsets, idle currents) is the model's.
    Agrees with SVDILC.simulate_rollout (check_simulator): about 2e-8 in double precision,
    3e-5 in single precision, which is about twice as fast and is used for training rewards.
    """

    def __init__(self, model: TwoQubitModel, n_slices: int, dt: float, chunk: int = 64,
                 single: bool = False):
        self.model, self.N, self.dt, self.chunk = model, n_slices, dt, chunk
        self.dtype = torch.complex64 if single else torch.complex128
        self.comp = model.computational_indices()
        t_mid = (np.arange(n_slices) + 0.5) * dt
        Ex = model.H_ex.full()
        phase = np.exp(1j * model.delta * t_mid)[:, None, None]
        drift = model.H_anharm.full()[None] + phase * Ex + phase.conj() * Ex.conj().T
        self.drift = torch.from_numpy(drift).to(self.dtype)           # (N, D, D)
        ops = [h.full() for h in (*model.H_z, *model.H_x, *model.H_y)]
        self.ops = torch.from_numpy(np.stack(ops)).reshape(6, -1).to(self.dtype)   # (6, D*D)

    def detuning(self, I: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Delta_i(t) [GHz] for currents I (B, 2, N) and crosstalk matrices M (B, 2, 2).

        The rotating frame stays the model's: f_idle is the model's idle frequency, so a
        crosstalk change that moves the idle point shows up as a static detuning.
        """
        m = self.model
        phi = np.einsum("bij,bjn->bin", M, I) / PHI0_PH_MA + m.phi_off[None, :, None]
        d = m.asym[None, :, None]
        g = np.cos(np.pi * phi) ** 2 + d ** 2 * np.sin(np.pi * phi) ** 2
        return m.f_max[None, :, None] * g ** 0.25 - m.f_idle[None, :, None]

    def final_columns(self, pulses: np.ndarray, M: np.ndarray | None = None) -> np.ndarray:
        """pulses (B, 6, N) in physical units -> U_T[:, comp], shape (B, D, 4).

        M : (B, 2, 2) crosstalk per pulse, or None for the model's own M.
        """
        pulses = np.asarray(pulses, dtype=float)
        if M is None:
            M = np.broadcast_to(self.model.p.M, (len(pulses), 2, 2))
        return np.concatenate([self._columns(pulses[i:i + self.chunk], M[i:i + self.chunk])
                               for i in range(0, len(pulses), self.chunk)])

    def _columns(self, a, M):
        B, _, N = a.shape
        coeff = a.copy()
        coeff[:, :2] = self.detuning(a[:, :2], np.asarray(M))
        D = self.drift.shape[-1]
        coeff = torch.from_numpy(coeff).transpose(1, 2).reshape(B * N, 6).to(self.ops.dtype)
        X = (coeff @ self.ops).reshape(B, N, D, D) + self.drift
        X = (-1j * self.dt * X).reshape(B * N, D, D)
        # Scaling and squaring keeps the Taylor step accurate for any pulse: exp(X) =
        # exp(X / 2^s)^(2^s) with ||X|| / 2^s <= 1/4. Nominal-size pulses need s = 0.
        norm = float(X.abs().sum(dim=-2).max())
        s = max(0, int(np.ceil(np.log2(norm / 0.25)))) if norm > 0.25 else 0
        X = X / 2 ** s
        Id = torch.eye(D, dtype=X.dtype)
        X2 = torch.bmm(X, X)
        X3 = torch.bmm(X2, X)
        U = Id + X + X2 / 2 + torch.bmm(X3, Id / 6 + X / 24 + X2 / 120 + X3 / 720)
        for _ in range(s):
            U = torch.bmm(U, U)
        U = U.reshape(B, N, D, D)
        while U.shape[1] > 1:                                         # later slice on the left
            n = U.shape[1]
            tail = U[:, n - 1:] if n % 2 else None
            U = torch.matmul(U[:, 1::2], U[:, 0:n - n % 2:2])
            if tail is not None:
                U = torch.cat([U, tail], dim=1)
        return U[:, 0][:, :, self.comp].numpy().astype(complex)


def average_gate_fidelity(Uc: np.ndarray, T: np.ndarray, comp) -> np.ndarray:
    """Paper Eq. (7) on the computational block, leakage-aware (TwoQubitModel.gate_fidelity).

    F = (Tr(A A^+) + |Tr A|^2) / (d (d + 1)),  A = T_c^+ U_c,  d = 4. For a unitary block
    Tr(A A^+) = d and this is the paper's |Tr(U_target^+ U)|^2 + d) / (d (d + 1)).
    """
    A = np.einsum("ji,bjk->bik", T[comp].conj(), Uc[:, comp])
    d = len(comp)
    return (np.sum(np.abs(A) ** 2, axis=(1, 2)) + np.abs(np.einsum("bii->b", A)) ** 2) / (d * (d + 1))


def final_map_fidelity(Uc: np.ndarray, T: np.ndarray, comp) -> np.ndarray:
    """The ILC's score (ilc.SVDILC.final_fidelity), batched. Used for logging only."""
    A, B = T[comp], Uc[:, comp]
    overlap = np.abs(np.einsum("ij,bij->b", A.conj(), B)) ** 2
    return overlap / (np.sum(np.abs(A) ** 2) * np.sum(np.abs(B) ** 2, axis=(1, 2)))


def check_simulator(hardware: BatchedHardware, ilc, ctrl: Controls) -> float:
    """Largest element-wise difference from SVDILC.simulate_rollout on `ctrl`."""
    _, U = ilc.simulate_rollout(ctrl, model=hardware.model)
    return float(np.abs(hardware.final_columns(ctrl_to_array(ctrl)[None])[0]
                        - U.full()[:, hardware.comp]).max())


def stabilizer_states() -> np.ndarray:
    """The 60 two-qubit stabilizer states as rows (60, 4); they form a state 2-design.

    The mean survival |<T psi|U psi>|^2 over a 2-design equals the average gate fidelity
    of Eq. (7), so sampling these states gives an unbiased measured estimate of F.
    """
    s2 = 1 / np.sqrt(2)
    H, S, I = np.array([[s2, s2], [s2, -s2]]), np.diag([1, 1j]), np.eye(2)
    gens = [np.kron(H, I), np.kron(I, H), np.kron(S, I), np.kron(I, S), np.diag([1, 1, 1, -1])]

    def key(v):
        v = v * np.exp(-1j * np.angle(v[np.flatnonzero(np.abs(v) > 1e-9)[0]]))
        return tuple(np.round(v, 8))

    start = np.array([1, 0, 0, 0], complex)
    found, queue = {key(start): start}, deque([start])
    while queue:
        v = queue.popleft()
        for G in gens:
            w = G @ v
            if key(w) not in found:
                found[key(w)] = w
                queue.append(w)
    return np.array(list(found.values()))


# --------------------------------------------------------------------------- #
# Environment: paper Sec. IV.B (cosine basis) and IV.C (contextual bandit)
# --------------------------------------------------------------------------- #
def cosine_basis(n_slices: int, n_cos: int) -> np.ndarray:
    """Paper Eq. (9): rows cos[pi k (j + 1/2) / N] for k = 1..K, j = 0..N-1; shape (K, N)."""
    j = np.arange(n_slices) + 0.5
    return np.cos(np.pi * np.arange(1, n_cos + 1)[:, None] * j[None] / n_slices)


class CrosstalkBandit:
    """One-step contextual bandit over devices that differ in flux crosstalk.

    hardware   : BatchedHardware on the device model; only its off-diagonal M is varied.
                 Used for the rewards (it may run in single precision).
    eval_hardware : BatchedHardware for every reported fidelity (default: `hardware`).
    ctrl0      : nominal (baseline) pulse, designed for m_nominal.
    target     : D x 4 computational columns of the target map.
    m_nominal  : (m12, m21) = (M[0,1], M[1,0]) the pulse was designed for [pH].
    sigma_m    : width of the crosstalk noise model and of the context normalization [pH].
    channels   : channels that receive a cosine correction (names from ilc.CHANNELS).
    n_cos      : K, cosine functions per channel.
    scale      : correction per unit action for each channel, so c_ik = scale_i a_ik.
    shots      : None gives the exact fidelity (as in the paper). An integer measures it:
                 n_probes random two-qubit stabilizer states, `shots` binomial samples each.
    """

    def __init__(self, hardware: BatchedHardware, ctrl0: Controls, target, m_nominal, sigma_m,
                 channels=tuple(CHANNELS), n_cos=20, scale=None, shots=None, n_probes=16, seed=0,
                 eval_hardware=None):
        self.hw, self.eval_hw, self.T = hardware, eval_hardware or hardware, np.asarray(target)
        self.a0, self.dt = ctrl_to_array(ctrl0), ctrl0.dt
        self.m_nominal, self.sigma = np.asarray(m_nominal, float), float(sigma_m)
        self.channels = [CHANNELS.index(c) for c in channels]
        self.basis = cosine_basis(ctrl0.n_slices, n_cos)
        self.scale = np.ones(len(channels)) if scale is None else np.broadcast_to(scale, (len(channels),))
        self.shots, self.n_probes = shots, n_probes
        self.probes = stabilizer_states()
        # The target map itself leaks slightly, so Eq. (7) gives F_target < 1 for U = target;
        # every fidelity "avg" is divided by it, so the target scores exactly 1.
        self.F_target = float(average_gate_fidelity(self.T[None], self.T, hardware.comp)[0])
        self.rng = np.random.default_rng(seed)
        self.n_episodes = self.n_pulses = self.n_shots = 0

    obs_dim = 2

    @property
    def act_dim(self) -> int:
        return len(self.channels) * len(self.basis)

    # ---- devices and contexts ------------------------------------------------
    def sample_devices(self, n: int) -> np.ndarray:
        """Step 1: n devices, rows (d_m12, d_m21) ~ N(0, sigma_m^2) [pH]."""
        return self.rng.normal(0.0, self.sigma, size=(n, 2))

    def deviation(self, m12, m21) -> np.ndarray:
        """Deviation row for a device with crosstalk (m12, m21)."""
        return np.array([[m12, m21]], float) - self.m_nominal

    def context(self, deviations, eta: float = 0.0, rng=None) -> np.ndarray:
        """Step 4: o = (d_m + eps) / sigma_m, eps ~ N(0, eta^2) the estimation error [pH]."""
        d = np.atleast_2d(deviations)
        if eta:
            d = d + (rng or self.rng).normal(0.0, eta, size=d.shape)
        return (d / self.sigma).astype(np.float32)

    def crosstalk(self, deviations) -> np.ndarray:
        """Crosstalk matrices (B, 2, 2): the model's M with m12, m21 = nominal + deviation."""
        d = np.atleast_2d(deviations)
        M = np.repeat(self.hw.model.p.M[None], len(d), axis=0)
        M[:, 0, 1], M[:, 1, 0] = self.m_nominal[0] + d[:, 0], self.m_nominal[1] + d[:, 1]
        return M

    # ---- pulses ----------------------------------------------------------------
    def corrections(self, actions) -> np.ndarray:
        """Eq. (9): actions (B, n_ch K) in [-1, 1] -> pulse corrections (B, 6, N)."""
        a = np.clip(np.atleast_2d(actions), -1, 1).reshape(-1, len(self.channels), len(self.basis))
        da = np.zeros((len(a), *self.a0.shape))
        da[:, self.channels] = np.einsum("bck,kn->bcn", a * self.scale[None, :, None], self.basis)
        return da

    def pulses(self, actions) -> np.ndarray:
        return self.a0 + self.corrections(actions)

    def controls(self, action) -> Controls:
        a = self.pulses(action)[0]
        return Controls(self.dt, a[0:2], a[2:4], a[4:6])

    # ---- fidelities ------------------------------------------------------------
    def columns(self, actions, deviations, hardware=None) -> np.ndarray:
        hw = hardware or self.eval_hw
        actions, d = np.atleast_2d(actions), np.atleast_2d(deviations)
        n = max(len(actions), len(d))
        actions, d = np.broadcast_to(actions, (n, actions.shape[1])), np.broadcast_to(d, (n, 2))
        return hw.final_columns(self.pulses(actions), self.crosstalk(d))

    def fidelity(self, actions, deviations, kind="avg", hardware=None) -> np.ndarray:
        """Exact fidelity of each pulse on each device; never seen by the agent.

        kind : "avg" (Eq. 7 over F_target, the reward's fidelity) or "map" (the ILC's score).
        hardware : evaluate on another BatchedHardware (e.g. with a hidden error).
        """
        Uc = self.columns(actions, deviations, hardware)
        if kind == "avg":
            return average_gate_fidelity(Uc, self.T, self.hw.comp) / self.F_target
        return final_map_fidelity(Uc, self.T, self.hw.comp)

    def _measured_fidelity(self, Uc) -> np.ndarray:
        """Mean measured survival over n_probes random stabilizer states (unbiased for F)."""
        psi = self.probes[self.rng.integers(len(self.probes), size=(len(Uc), self.n_probes))]
        out = np.einsum("bdi,bsi->bsd", Uc, psi)
        ideal = np.einsum("di,bsi->bsd", self.T, psi)
        p = np.clip(np.abs(np.einsum("bsd,bsd->bs", ideal.conj(), out)) ** 2, 0, 1)
        self.n_shots += p.size * self.shots
        return (self.rng.binomial(self.shots, p) / self.shots).mean(axis=1) / self.F_target

    def step(self, actions, deviations) -> np.ndarray:
        """Steps 2, 5, 6 for a batch of episodes: r = F(a0 + da) - F(a0) on each device."""
        actions, d = np.atleast_2d(actions), np.atleast_2d(deviations)
        B = len(d)
        Uc = self.hw.final_columns(np.concatenate([self.pulses(actions), np.repeat(self.a0[None], B, 0)]),
                                   np.concatenate([self.crosstalk(d)] * 2))
        F = (average_gate_fidelity(Uc, self.T, self.hw.comp) / self.F_target if self.shots is None
             else self._measured_fidelity(Uc))
        self.n_episodes += B
        self.n_pulses += 2 * B
        return F[:B] - F[B:]


# --------------------------------------------------------------------------- #
# Agents (paper Sec. V): identical MLPs, two hidden layers of 256 ReLU units
# --------------------------------------------------------------------------- #
def mlp(n_in: int, n_out: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


def start_at_zero(layer: nn.Linear, n_mean: int, log_std=None):
    """Output layer starts near zero, so the first actions are the nominal pulse.

    Small output weights are the usual initialization for policy heads (as in Stable-
    Baselines3's PPO). log_std, if given, sets the bias of the outputs after the first
    n_mean (the log std head) and so the initial exploration width.
    """
    nn.init.orthogonal_(layer.weight, gain=0.01)
    nn.init.zeros_(layer.bias)
    if log_std is not None:
        nn.init.constant_(layer.bias[n_mean:], log_std)


class SACAgent:
    """Soft actor-critic for a one-step bandit (Haarnoja et al. 2018).

    Tanh-squashed Gaussian actor, twin critics Q(o, a) and automatic entropy tuning.
    Every episode ends after one step, so the critic target is the reward itself: the
    discount factor and target networks of the paper's settings have nothing to act on.
    """

    def __init__(self, obs_dim, act_dim, lr=3e-4, hidden=256, batch_size=256, buffer_size=100_000,
                 init_alpha=0.01, target_entropy=None, grad_steps=1.0, log_std_init=-2.0,
                 learning_starts=0, seed=0):
        torch.manual_seed(seed)
        self.actor = mlp(obs_dim, 2 * act_dim, hidden)
        start_at_zero(self.actor[-1], act_dim, log_std_init)
        self.q = nn.ModuleList([mlp(obs_dim + act_dim, 1, hidden) for _ in range(2)])
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, requires_grad=True)
        self.target_entropy = -float(act_dim) if target_entropy is None else target_entropy
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=lr)
        self.batch_size, self.grad_steps, self.learning_starts = batch_size, grad_steps, learning_starts
        self.buf = {"o": np.zeros((buffer_size, obs_dim), np.float32),
                    "a": np.zeros((buffer_size, act_dim), np.float32), "r": np.zeros(buffer_size, np.float32)}
        self.size = self.ptr = 0
        self.rng = np.random.default_rng(seed)

    def _dist(self, o):
        mu, log_std = self.actor(o).chunk(2, dim=-1)
        return mu, torch.distributions.Normal(mu, log_std.clamp(-20, 2).exp())

    def _sample(self, o):
        mu, dist = self._dist(o)
        u = dist.rsample()
        a = torch.tanh(u)
        logp = (dist.log_prob(u) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
        return a, logp

    @torch.no_grad()
    def act(self, obs, deterministic=False) -> np.ndarray:
        o = torch.as_tensor(np.atleast_2d(obs), dtype=torch.float32)
        a = torch.tanh(self._dist(o)[0]) if deterministic else self._sample(o)[0]
        return a.numpy().astype(float)

    def observe(self, obs, actions, rewards):
        for o, a, r in zip(obs, actions, rewards):
            self.buf["o"][self.ptr], self.buf["a"][self.ptr], self.buf["r"][self.ptr] = o, a, r
            self.ptr = (self.ptr + 1) % len(self.buf["r"])
            self.size = min(self.size + 1, len(self.buf["r"]))
        info = {}
        if self.size < self.learning_starts:          # collect with the initial policy first
            return info
        for _ in range(max(1, round(self.grad_steps * len(rewards)))):
            info = self._update()
        return info

    def _update(self):
        idx = self.rng.integers(self.size, size=min(self.batch_size, self.size))
        o, a, r = (torch.from_numpy(self.buf[k][idx]) for k in ("o", "a", "r"))
        q_loss = sum((q(torch.cat([o, a], -1)).squeeze(-1) - r).pow(2).mean() for q in self.q)
        self.opt_q.zero_grad()
        q_loss.backward()
        self.opt_q.step()

        a_new, logp = self._sample(o)
        oa = torch.cat([o, a_new], -1)
        q_new = torch.min(self.q[0](oa), self.q[1](oa)).squeeze(-1)
        alpha = self.log_alpha.exp()
        actor_loss = (alpha.detach() * logp - q_new).mean()
        self.opt_actor.zero_grad()
        actor_loss.backward()
        self.opt_actor.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()
        return {"q_loss": q_loss.item(), "alpha": alpha.item()}


class PPOAgent:
    """Clipped PPO for a one-step bandit (Schulman et al. 2017).

    Gaussian actor with a state-independent log std (actions are clipped to [-1, 1] by the
    environment) and a separate value network. With one-step episodes the advantage is
    r - V(o); there is no bootstrapping, so gamma and GAE play no role.
    """

    def __init__(self, obs_dim, act_dim, lr=3e-4, hidden=256, n_steps=64, epochs=10, minibatch=32,
                 clip=0.2, log_std_init=-2.0, entropy_coef=0.0, max_grad_norm=0.5, seed=0):
        torch.manual_seed(seed)
        self.actor, self.critic = mlp(obs_dim, act_dim, hidden), mlp(obs_dim, 1, hidden)
        start_at_zero(self.actor[-1], act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))
        params = [*self.actor.parameters(), *self.critic.parameters(), self.log_std]
        self.params, self.opt = params, torch.optim.Adam(params, lr=lr)
        self.n_steps, self.epochs, self.minibatch, self.clip = n_steps, epochs, minibatch, clip
        self.entropy_coef, self.max_grad_norm = entropy_coef, max_grad_norm
        self.rollout = {"o": [], "a": [], "r": []}
        self.rng = np.random.default_rng(seed)

    def _dist(self, o):
        return torch.distributions.Normal(self.actor(o), self.log_std.exp())

    @torch.no_grad()
    def act(self, obs, deterministic=False) -> np.ndarray:
        o = torch.as_tensor(np.atleast_2d(obs), dtype=torch.float32)
        d = self._dist(o)
        return (d.mean if deterministic else d.sample()).numpy().astype(float)

    def observe(self, obs, actions, rewards):
        for k, v in zip("oar", (obs, actions, rewards)):
            self.rollout[k].append(np.asarray(v, np.float32))
        if sum(len(r) for r in self.rollout["r"]) >= self.n_steps:
            return self._update()
        return {}

    def _update(self):
        o, a, r = (torch.from_numpy(np.concatenate(self.rollout[k])) for k in "oar")
        self.rollout = {"o": [], "a": [], "r": []}
        with torch.no_grad():
            logp_old = self._dist(o).log_prob(a).sum(-1)
            adv = r - self.critic(o).squeeze(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(self.epochs):
            for idx in np.array_split(self.rng.permutation(len(r)), max(1, len(r) // self.minibatch)):
                dist = self._dist(o[idx])
                ratio = (dist.log_prob(a[idx]).sum(-1) - logp_old[idx]).exp()
                surr = torch.min(ratio * adv[idx], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                v_loss = (self.critic(o[idx]).squeeze(-1) - r[idx]).pow(2).mean()
                loss = -surr + 0.5 * v_loss - self.entropy_coef * dist.entropy().sum(-1).mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
                self.opt.step()
        return {"std": float(self.log_std.detach().exp().mean())}


AGENTS = {"sac": SACAgent, "ppo": PPOAgent}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_agent(env: CrosstalkBandit, algo="sac", n_episodes=20_000, batch=32, hw_deviation=None,
                val_deviations=None, eval_every=1_000, eta=0.0, seed=0, verbose=False, **agent_kw):
    """Train an agent on devices drawn from the noise model (paper Sec. V).

    Every batch: draw `batch` devices, give their contexts (with estimation noise eta),
    play the agent's actions, return r = F_RL - F_base and update.

    hw_deviation   : (1, 2) deviation of the "hardware" device, scored during training.
    val_deviations : (V, 2) fixed held-out devices, scored during training.
    Logged after every `eval_every` episodes, for the deterministic action and the true
    context (hardware truth the agent never sees): final-map and average fidelity on the
    hardware device, mean average fidelity on the held-out devices, the mean reward.
    """
    agent = AGENTS[algo](env.obs_dim, env.act_dim, seed=seed, **agent_kw)
    env.rng = np.random.default_rng(seed)
    log = {k: [] for k in ("episodes", "F_hw_map", "F_hw_avg", "F_val_avg", "reward", "time")}
    rewards, t0, ep0 = [], time.perf_counter(), env.n_episodes

    def record():
        if hw_deviation is not None:
            a = agent.act(env.context(hw_deviation), deterministic=True)
            Uc = env.columns(a, hw_deviation)
            log["F_hw_map"].append(float(final_map_fidelity(Uc, env.T, env.hw.comp)[0]))
            log["F_hw_avg"].append(float(average_gate_fidelity(Uc, env.T, env.hw.comp)[0] / env.F_target))
        if val_deviations is not None:
            a = agent.act(env.context(val_deviations), deterministic=True)
            log["F_val_avg"].append(float(env.fidelity(a, val_deviations).mean()))
        log["episodes"].append(env.n_episodes - ep0)
        log["reward"].append(float(np.mean(rewards)) if rewards else np.nan)
        log["time"].append(time.perf_counter() - t0)
        rewards.clear()
        if verbose:
            parts = [f"{log['episodes'][-1]:7d} episodes", f"reward {log['reward'][-1]:+.4f}"]
            if hw_deviation is not None:
                parts.append(f"hardware F_map {log['F_hw_map'][-1]:.4f}")
            if val_deviations is not None:
                parts.append(f"held-out F_avg {log['F_val_avg'][-1]:.4f}")
            print(" | ".join(parts) + f" | {log['time'][-1]:.0f} s")

    record()
    next_eval = eval_every
    while env.n_episodes - ep0 < n_episodes:
        d = env.sample_devices(batch)
        o = env.context(d, eta)
        a = agent.act(o)
        r = env.step(a, d)
        agent.observe(o, a, r)
        rewards.extend(r)
        if env.n_episodes - ep0 >= next_eval:
            record()
            next_eval += eval_every
    return agent, {k: np.array(v) for k, v in log.items()}


# --------------------------------------------------------------------------- #
# Reference: what the cosine basis can reach on one device (an oracle, not a learner)
# --------------------------------------------------------------------------- #
def basis_ceiling(env: CrosstalkBandit, hw_ilc: SVDILC, starts, n_steps=20):
    """Best final-map fidelity found in the span of the cosine basis, exact gradients.

    Levenberg-Marquardt on the true device model over unbounded coefficients (the action
    bound is ignored). It separates "the basis cannot express the correction" from "the
    agent did not find it". Local search: a lower bound on the true ceiling.

    hw_ilc : SVDILC built on the device model, for compute_unitary_jacobian.
    starts : starting action vectors (in units of the action, i.e. before `scale`).
    Returns (fidelity, action).
    """
    n_ch, K = len(env.channels), len(env.basis)
    V = np.zeros((6, env.a0.shape[1], n_ch * K))
    for i, ch in enumerate(env.channels):                 # columns in the ILC's scaled units
        V[ch, :, i * K:(i + 1) * K] = env.scale[i] * env.basis.T / hw_ilc.scales[ch]
    V = V.reshape(-1, n_ch * K)

    def controls(x):
        a = env.a0 + (V @ x).reshape(env.a0.shape) * hw_ilc.scales[:, None]
        return Controls(env.dt, a[0:2], a[2:4], a[4:6])

    def linearize(x):
        J, Uc = hw_ilc.compute_unitary_jacobian(controls(x))
        rot = np.exp(-1j * np.angle(np.vdot(env.T.ravel(), Uc.ravel())))
        e, A = (rot * Uc - env.T).ravel(), rot * J
        return np.r_[e.real, e.imag], np.vstack([A.real, A.imag]) @ V

    comp = hw_ilc.model.computational_indices()
    best = (-1.0, None)
    for x in starts:
        x, lam = np.array(x, float), 1e-2
        e, A = linearize(x)
        for _ in range(n_steps):
            x_new = x - np.linalg.solve(A.T @ A + lam * np.eye(len(x)), A.T @ e)
            e_new, A_new = linearize(x_new)
            if e_new @ e_new < e @ e:
                x, e, A, lam = x_new, e_new, A_new, lam / 5
            else:
                lam *= 10
        _, U = hw_ilc.simulate_rollout(controls(x))
        F = float(final_map_fidelity(U.full()[None][:, :, comp], env.T, comp)[0])
        if F > best[0]:
            best = (F, x)
    return best


def first_crossing(x, F, level):
    """First x at which F reaches `level` (None if it never does)."""
    hit = np.flatnonzero(np.asarray(F) >= level)
    return None if len(hit) == 0 else x[hit[0]]


# --------------------------------------------------------------------------- #
# Runs in worker processes (importable, so they live here and not in the notebook)
# --------------------------------------------------------------------------- #
def make_bandit(params, ctrl: Controls, target, m_nominal, sigma_m, seed=0, **env_kw) -> CrosstalkBandit:
    """Bandit on the offline model's structure: single-precision rewards, double-precision scores."""
    model = TwoQubitModel(params)
    hw = BatchedHardware(model, ctrl.n_slices, ctrl.dt, single=True)
    hw_eval = BatchedHardware(model, ctrl.n_slices, ctrl.dt)
    return CrosstalkBandit(hw, ctrl, target, m_nominal, sigma_m, eval_hardware=hw_eval, seed=seed, **env_kw)


def rl_trial(job: dict) -> dict:
    """Train one agent (job["algo"], job["seed"]) and return it with its log.

    job keys: threads, params, ctrl, target, m_nominal, sigma_m, env (CrosstalkBandit
    settings), train (train_agent settings, including hw_deviation and val_deviations),
    agent (agent settings).
    """
    torch.set_num_threads(job["threads"])
    env = make_bandit(job["params"], job["ctrl"], job["target"], job["m_nominal"], job["sigma_m"],
                      seed=job["seed"], **job["env"])
    agent, log = train_agent(env, job["algo"], seed=job["seed"], **job["train"], **job["agent"])
    if hasattr(agent, "buf"):
        agent.buf = None                              # drop the replay buffer before pickling
    return {"agent": agent, "log": log}


# --------------------------------------------------------------------------- #
# ILC runs in worker processes
# --------------------------------------------------------------------------- #
def ilc_trial(job: dict) -> dict:
    """Run the unchanged ILC (or MAP-fit ILC) on one hardware device.

    job keys
        method      : "ilc" or "map" (ILC with map_fit.MapFitter over job["priors"]).
        hw_params   : SystemParams of the hardware device.
        error       : optional (parameter name, value) set on top of hw_params.
        seed, threads, params, ctrl, checkpoints, target (D x 4 columns), fit_names
        ilc         : settings for run_final_unitary_ilc;  map: settings for MapFitter.
    Returns the exact final-map fidelity after each iteration (F_hw), the final pulse, the
    fitted parameters and the misfit.
    """
    torch.set_num_threads(job["threads"])
    model = TwoQubitModel(job["params"])
    err = job.get("error")
    hw_model = (with_parameters(job["hw_params"], [err[0]], [err[1]]) if err
                else TwoQubitModel(job["hw_params"]))
    obs = list(embedded_paulis(model).values())
    states = [product_state(model, "0", "0"), product_state(model, "+", "+")]
    ilc = SVDILC(model, states, obs, job["checkpoints"])
    fitter = None
    if job["method"] == "map":
        from map_fit import MapFitter
        names = job["priors"].names

        def predict(theta, history):
            m = with_parameters(job["params"], names, theta)
            return np.concatenate([ilc.simulate_rollout(c, model=m, times=t)[0] for c, t, _ in history])

        fitter = MapFitter(job["priors"], predict, job["ilc"]["shots"], verbose=False, **job["map"])
    pulse, log = run_final_unitary_ilc(ilc, job["ctrl"], job["target"], job["params"], hw_model,
                                       job["fit_names"], fitter=fitter, seed=job["seed"], verbose=False,
                                       **job["ilc"])
    return {"F_hw": np.array(log["F_hw"]), "pulse": ctrl_to_array(pulse), "theta": np.array(log["theta"]),
            "names": log["fit_names"], "chi2": np.array(log["chi2"])}
