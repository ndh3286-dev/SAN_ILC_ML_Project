# Final-unitary control: SVD-ILC vs. reinforcement learning

Two learners correct the same control pulse for the same unknown flux crosstalk on a simulated two-transmon device. This file explains how each one works and compares them.

**Result:** the ILC is better on the device it is asked to fix. It reaches a final-map fidelity of 0.998 after 2 hardware pulses. The RL, a model-free contextual bandit set up as in Jaouadi & Ashhab, trains on 10^5 simulated devices. With PPO it then corrects the hardware in one pulse to 0.929 (median of 3 seeds), if it is told the crosstalk. SAC, the paper's best agent, reaches only 0.48 with the paper's settings.

The RL policy works for a whole distribution of devices at once. It does well near the nominal device (0.996 within 1σ) and poorly far from it (0.40 beyond 2σ). An error outside its training distribution (wrong `J`, flux offset) is not corrected; the ILC handles every such case better.

## Files

| File | Role |
|---|---|
| `two_qubit_model.py` | Hamiltonian, controls, simulator |
| `ilc.py` | SVD-ILC; the final-unitary loop is `run_final_unitary_ilc` |
| `rl_control.py` | RL: batched simulator, cosine basis, contextual bandit, SAC and PPO agents, worker functions |
| `Qutip_Sim_Final_Unitary_ILC.ipynb` | Original ILC study |
| `Qutip_Sim_Final_Unitary_RL.ipynb` | RL version and the comparison reported here |
| `data/rl_vs_ilc.npz` | Saved results behind the RL notebook's figures and tables |
| `data/hidden_error_ilc.npz` | Cached ILC and MAP-fit ILC results for the hidden-error section |

**Environment.** Run the notebooks in the project `.venv` (kernel "Python 3.10 (SAN_ILC .venv)"), which has everything in `requirements.txt`, including `qutip>=5` and CPU `torch`. The Windows Store Python cannot install torch because its package path exceeds the Windows path-length limit.

**Runtime.** A full run of the RL notebook takes about 2 h 20 min with 5 parallel processes, nearly all of it RL training (4 agents of 10^5 episodes each). The hidden-error ILC runs are loaded from `data/hidden_error_ilc.npz`; set `RERUN_HIDDEN_ILC = True` to recompute them, which adds well over an hour.

Units are ns, GHz, mA and pH throughout.

## The problem

- **Nominal pulse:** a π pulse on qubit 1, then a flux pulse that swaps the excitation to qubit 2. It has 2438 slices on 6 channels (`I1, I2, ux1, ux2, uy1, uy2`).
- **Mismatch:** the pulse was designed for a crosstalk of `M[0,1] = M[1,0] =` 0.05 pH, but the "hardware" has 0.55 pH. Fidelity drops to 0.037.
- **Goal:** change the pulse so that the hardware's final unitary matches the nominal one, `U_TARGET`, for every computational input.
- **Score:** final-map fidelity, $|\mathrm{Tr}(A^\dagger B)|^2 / (\mathrm{Tr}(A^\dagger A)\,\mathrm{Tr}(B^\dagger B))$ on the computational block. It is computed exactly, for logging only. Neither learner sees it.

## How the ILC works

Each iteration of `run_final_unitary_ilc`:

1. **Measures** one pulse at 4 times, on 2 input states, for 6 Pauli observables (1000 shots each).
2. **Fits** two crosstalk parameters, `M[0,1]` and `M[1,0]`, to all the data so far.
3. **Plans** a new pulse on the fitted model with Gauss-Newton steps in the top 8 SVD modes of $J_U = \partial U_T/\partial a$, recomputing $J_U$ and its modes at each step.

The hardware only has to reveal two numbers. Exact gradients from the model do the rest. The first fit is ambiguous: after one pulse it gives `M[1,0]` = −0.45 instead of 0.55, and the second pulse resolves it.

## How the RL works

The RL follows the residual contextual-bandit calibration of Jaouadi & Ashhab, [PRA 114, 022463 (2026)](https://journals.aps.org/pra/pdf/10.1103/717q-ypkg), Sec. IV, with the crosstalk in place of the paper's qutrit frequency offsets. `train_agent` runs one-step episodes (Sec. IV.C):

1. **Device:** draw $(\delta m_{12}, \delta m_{21}) \sim \mathcal N(0, \sigma_m^2)$ with $\sigma_m$ = 0.5 pH, so $m_{12} = 0.05 + \delta m_{12}$ and $m_{21} = 0.05 + \delta m_{21}$. The hardware is a 1σ device.
2. **Baseline:** $F_{\rm base}$, the fidelity of the nominal pulse on that device.
3. **Context:** $o = (\delta m_{12}, \delta m_{21})/\sigma_m$. The hardware's context is (1, 1).
4. **Action:** $a \in [-1, 1]^{120}$, i.e. $K = 20$ cosine coefficients for each of the 6 channels.
5. **Pulse:** Eq. (9) of the paper, $\Delta a_i(j) = \sum_{k=1}^{K} s_i a_{ik} \cos[\pi k (j+1/2)/N]$, with $s_i$ = 0.05 mA on the currents and 0.02 GHz on the drives.
6. **Reward:** $r = F_{\rm RL} - F_{\rm base}$, where $F$ is the paper's average gate fidelity (Eq. 7) on the computational block, leakage-aware and divided by its value at the target (0.983, because the target map leaks slightly). The episode ends.

The agent is model-free. It sees only the context and the reward, never the Hamiltonian, a gradient or the SVD modes. As in the paper, training runs on simulated devices. Afterwards, correcting a device takes one forward pass and one pulse, but it needs that device's crosstalk as the context.

**Agents.** As in the paper, both use two hidden layers of 256 ReLU units and a learning rate of 3e-4. The discount factor and target networks have no effect on one-step episodes. Other settings:
- **PPO:** 64 episodes per update, 10 epochs, clip 0.2, state-independent log std starting at −4.
- **SAC:** twin critics, automatic entropy tuning with target entropy −360, 2048 warm-up episodes, 0.25 gradient steps per episode.

Training uses 10^5 episodes per run with rewards from a single-precision simulator. That simulator differs from the double-precision one by 2e-5 and is about twice as fast. Every reported fidelity uses double precision.

### Differences from the paper

| | Paper | Here |
|---|---|---|
| Uncertain parameters, context | $\delta\omega_1, \delta\omega_2$ | $\delta m_{12}, \delta m_{21}$ |
| Baseline pulse | GRAPE | nominal pulse |
| Channels × K | 2 × 20 = 40 | 6 × 20 = 120 |
| Nominal pulse on the test device | 0.92 | 0.037 |
| Agents | SAC, TD3, DDPG, PPO | SAC, PPO |

These choices were forced by the problem:

- **All six channels.** The cosine basis has no constant term, since k starts at 1. The crosstalk correction follows the flux pulse and has a nonzero mean, so on the flux channels alone the basis caps the hardware fidelity at 0.976. On all six channels the cap is 0.99995. Both numbers come from a search with exact hardware gradients (`basis_ceiling`). It is an oracle, not a learner: these caps bound what any agent could reach with the basis and are not RL results.
- **Action scale and initial exploration.** The paper gives no scale. Here the box must reach about 0.03–0.07 mA for 1–2σ devices, but the gate already breaks for random coefficients of about 0.003 mA. So the agents start at the nominal pulse, with output layers near zero, and with small exploration. With a larger scale or wider exploration, both agents collapsed.
- **Simulator.** The simulator uses scaling and squaring, so that large trial pulses stay unitary. Without it, SAC exploited Taylor-step errors and reported fidelities above 1.

## Results

### The hardware device

The notebook shows each learner's final pulse and the populations from |00⟩ during the gate (same plots as the ILC notebook) right after this comparison. The RL pulses ripple on all six channels, a side effect of the cosine basis; the ILC pulse stays close to the nominal one.

PPO: 3 seeds. SAC: 1 seed. ILC: 5 seeds. "Pulses" counts pulses played on the hardware. All RL rows are one forward pass of the trained policy.

| | Hardware pulses | Final fidelity, median [range] |
|---|---|---|
| Nominal pulse | 0 | 0.037 |
| SVD-ILC | 2 | 0.998 [0.998–0.998] |
| SVD-ILC | 6 | 0.998 [0.998–0.998] |
| PPO, true context | 1 | 0.929 [0.913–0.937] |
| PPO, context = ILC fit after 1 pulse | 2 | 0.066 [0.047–0.115] |
| PPO, context = ILC fit after 2 pulses | 3 | 0.929 [0.910–0.938] |
| SAC, true context | 1 | 0.478 |

- **The ILC is more accurate and needs no prior knowledge.** It needs no training and estimates the crosstalk itself.
- **The RL needs the crosstalk as an input.** With the true value, PPO corrects the hardware in one pulse to 0.93. If the context comes from the ILC's own measurements, one pulse is not enough because of the sign ambiguity above. After two pulses it matches the true context.
- **Training cost:** 10^5 simulated devices per agent, with 2 simulated pulses each. On the hardware device, PPO reached 0.5 after about 17–25 thousand episodes, 0.8 after 28–43 thousand and 0.9 after 50–58 thousand. It then levelled off near 0.93 from about 75 thousand. Training took about 1 h 55 min per agent with 4 in parallel.
- **The basis is not the limit.** The 0.99995 is an oracle ceiling, not an RL result: it is the best fidelity that any set of 120 cosine coefficients inside the action box can give on the hardware, found with exact hardware gradients. The agents reach 0.93 (PPO) and 0.48 (SAC), so their remaining error comes from the learning.
- **SAC failed with the paper's settings.** Its actor runs to the edge of the action box, where the critic has no data. Held-out fidelity first fell from 0.64 to about 0.17 and had recovered to 0.77 by the end. PPO's clipped updates avoid this. The paper found the reverse ranking (SAC best, PPO worst).
- **Nominal device** (context (0, 0)): PPO leaves the nominal pulse essentially unchanged (normalized average fidelity 0.998–1.001; values above 1 mean slightly less leakage than the target). SAC lowers it to 0.94.

### Ensemble of devices (paper Sec. VI.D)

These are 100 new devices from the noise model, scored by normalized average fidelity, mean ± std.

| | All 100 devices | First 10 devices |
|---|---|---|
| Nominal pulse | 0.591 ± 0.284 | 0.802 ± 0.242 |
| PPO (3 seeds) | 0.818–0.829 ± ~0.25 | 0.896–0.905 ± ~0.22 |
| SAC (1 seed) | 0.705 ± 0.293 | 0.846 ± 0.224 |
| SVD-ILC, 3 pulses per device (1 seed) | | 0.997 ± 0.012 |

- **PPO's quality depends on distance from nominal.** For the best seed, mean fidelity is 0.996 for devices within 1σ of nominal (31 devices), 0.860 at 1–2σ (53) and 0.402 beyond 2σ (16). The nominal pulse gives 0.872, 0.505 and 0.331.
- **The ILC handles each device separately.** It reached at least 0.967 on all 10 devices it was run on.

### Imperfect context (paper Sec. VI.E)

Here the policy sees $(\delta m + \epsilon)/\sigma_m$ with $\epsilon \sim \mathcal N(0, \eta^2)$; the table gives the ensemble mean for the best seed.

| η/σ_m | 0 | 0.01 | 0.03 | 0.1 | 0.3 | 1 |
|---|---|---|---|---|---|---|
| PPO | 0.829 | 0.830 | 0.828 | 0.816 | 0.699 | 0.526 |
| SAC | 0.705 | 0.704 | 0.699 | 0.680 | 0.631 | 0.501 |

An estimate within 0.1σ (0.05 pH) costs little. With η = σ_m, PPO falls below the nominal pulse (0.591).

### An error neither learner is told about

The hardware gets a second error on top of the 0.55 pH crosstalk. The ILC still fits only the two crosstalk parameters. The RL policies get the true crosstalk (1, 1) as context, and their training never contained such an error; they are evaluated once, with no retraining. Entries are the final fidelity, median of 3 seeds with the range in brackets. SAC has 1 seed.

| Hidden error | SVD-ILC | PPO | SAC | MAP-fit ILC (1 seed) |
|---|---|---|---|---|
| `J` −20% | **0.941** (0.940–0.941) | 0.836 (0.820–0.842) | 0.457 | |
| `J` −10% | **0.980** (0.979–0.980) | 0.890 (0.873–0.896) | 0.471 | |
| `J` +10% | **0.992** (0.992–0.993) | 0.951 (0.937–0.962) | 0.480 | |
| `J` +20% | **0.960** (0.960–0.962) | 0.956 (0.945–0.970) | 0.475 | |
| Qubit 1 offset −0.01 Φ₀ | **0.814** (0.813–0.853) | 0.179 (0.117–0.202) | 0.011 | |
| Qubit 1 offset +0.01 Φ₀ | 0.905 (0.648–0.917) | 0.256 (0.220–0.340) | 0.079 | **0.986** |
| Qubit 2 offset −0.02 Φ₀ | **0.444** (0.443–0.445) | 0.057 (0.046–0.108) | 0.018 | |
| Qubit 2 offset +0.02 Φ₀ | 0.397 (0.395–0.402) | 0.033 (0.017–0.061) | 0.020 | **0.967** |

- **Wrong `J`:** the ILC still finds the right crosstalk (about 0.55), so it only loses what the wrong `J` costs. PPO's correction for the crosstalk still mostly applies.
- **Flux offset:** the ILC explains the offset as crosstalk and fits wrong values, such as 1.58 and −0.58. It then plans on a wrong model and ends near 0.4 for qubit 2. The RL policy cannot adapt at all: it applies its crosstalk correction and the offset remains.
- **The ILC can tell that something is wrong.** In these runs its misfit (chi2 per measurement, about 1 for a correct model) ended between 7 and 147. The RL gets no such signal.
- **The MAP-fit ILC is the best remedy tried.** It fits 11 parameters with priors. It did not recover the true offsets (for qubit 2 it fitted 0.008 instead of 0.02), so a good pulse here does not mean a correct model.
- **This reverses the earlier RL version.** That version trained directly on the hardware, so it adapted to any error and beat the standard ILC on the flux offsets. The paper's formulation trains offline on a modelled noise distribution and has no feedback from the device at deployment.

## Limits of the comparison

- **The two learners need different knowledge.** The ILC is told which parameters can be wrong. The RL is told their values (the context), and its training assumes the noise distribution. The main comparison favours the RL here, since it gets the true crosstalk.
- **Costs are not directly comparable.** The ILC pays in hardware pulses on the device: 2 pulses, 96 thousand shots. The RL pays in simulated training, 10^5 devices, then needs 1 pulse per device plus a crosstalk estimate. Its training cost is shared by every device from the same distribution.
- **RL was tuned lightly.** Scale, initial exploration and SAC's warm-up and entropy target came from about eight short trials with 1 seed each, judged by the hardware and held-out fidelity. PPO with lr 1e-3 collapsed. TD3 and DDPG were not tried.
- **Few seeds:** 3 for PPO, 1 for SAC, and 1 for the ILC on the ensemble (10 devices). The hidden-error runs use 3 seeds, and only 1 for the MAP fit, which was tried on two of the eight errors.
- **The rewards use exact fidelities, as in the paper.** `CrosstalkBandit(shots=...)` can instead estimate them from measured survival on random two-qubit stabilizer states (a 2-design, so the estimate is unbiased), but that was not run.
- **Everything is simulated**, without decoherence or drift.
